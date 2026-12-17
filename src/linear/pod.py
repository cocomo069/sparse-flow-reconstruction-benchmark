"""POD basis computation and caching.

Method of snapshots: for a training snapshot matrix ``X`` of shape ``(n, m)`` (``n`` the
flattened state dimension, ``m`` the number of training snapshots), build the ``m x m``
Gram matrix ``X^T X`` and eigendecompose it instead of forming the SVD of ``X`` directly.
Cheap when ``m << n``, which is the regime here.

The mask is handled by restricting every inner product to the dataset's valid rows
(:pyattr:`~src.datasets.FlowDataset.valid_rows`) *before* the Gram matrix is built, so an
invalid pixel never contributes to the correlation structure. ``psi`` is expanded back to
the full ``n``-length rows afterwards with exact zeros at the masked rows, so it stays a
drop-in flattened basis for every other module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.datasets import FlowDataset, flatten, get_split
from src.paths import POD_CACHE

log = logging.getLogger(__name__)


@dataclass
class POD:
    """A cached POD basis.

    Attributes
    ----------
    psi
        ``(n, r_max)`` float64, orthonormal columns, exact zero rows at masked entries.
    sigma
        ``(r_max,)`` singular values of the train fluctuation matrix ``(n, m)``, descending.
    n_train
        Number of training snapshots the basis was built from (``m``).
    r_max
        Number of retained modes (may be less than requested if the data is rank
        deficient, e.g. the synthetic fixture).
    energy_frac
        ``(r_max,)`` cumulative fraction of the *full* training-set fluctuation energy
        captured by the first ``1..r_max`` modes.
    """

    psi: np.ndarray
    sigma: np.ndarray
    n_train: int
    r_max: int
    energy_frac: np.ndarray


def compute_pod(ds: FlowDataset, r_max: int = 512, n_train: int | None = None) -> POD:
    """Method-of-snapshots POD in float64 on flattened valid entries.

    Parameters
    ----------
    ds
        The dataset to build the basis from.
    r_max
        Maximum number of modes requested. The actual number retained
        (:pyattr:`POD.r_max`) is clipped to ``min(r_max, m, n_valid, numerical_rank)``.
    n_train
        Truncates the training block to its first ``n_train`` snapshots.
        ``None`` uses the whole training split.
    """
    snaps = get_split(ds, "train", n_train=n_train)  # (m, 2, Ny, Nx) float32
    m = int(snaps.shape[0])
    X = flatten(snaps).astype(np.float64).T  # (n, m)
    valid_rows = ds.valid_rows
    Xv = X[valid_rows, :]  # (n_valid, m), invalid pixels excluded, not merely zeroed

    gram = Xv.T @ Xv  # (m, m) float64
    eigvals, eigvecs = np.linalg.eigh(gram)  # ascending
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0.0, None)
    eigvecs = eigvecs[:, order]

    total_energy = float(eigvals.sum())
    lead = float(eigvals[0]) if eigvals.size else 0.0
    tol = lead * 1e-12 * max(m, 1)
    numerical_rank = int(np.count_nonzero(eigvals > tol)) if lead > 0 else 0
    r_max_eff = int(min(r_max, m, valid_rows.size, numerical_rank))
    r_max_eff = max(r_max_eff, 0)

    sigma = np.sqrt(eigvals[:r_max_eff])
    V = eigvecs[:, :r_max_eff]  # (m, r_max_eff)

    if r_max_eff > 0:
        Uv = Xv @ (V * (1.0 / sigma)[None, :])  # (n_valid, r_max_eff), orthonormal cols
    else:
        Uv = np.zeros((valid_rows.size, 0), dtype=np.float64)

    psi = np.zeros((X.shape[0], r_max_eff), dtype=np.float64)
    psi[valid_rows, :] = Uv

    energy_frac = (
        np.cumsum(eigvals[:r_max_eff]) / total_energy
        if total_energy > 0
        else np.zeros(r_max_eff)
    )

    log.info(
        "%s: POD basis r_max=%d (requested %d), n_train=%d, energy@r_max=%.6f",
        ds.name,
        r_max_eff,
        r_max,
        m,
        float(energy_frac[-1]) if r_max_eff else 0.0,
    )
    return POD(psi=psi, sigma=sigma, n_train=m, r_max=r_max_eff, energy_frac=energy_frac)


def _cache_path(ds: FlowDataset, r_max: int, n_train: int | None) -> Path:
    n_train_tag = n_train if n_train is not None else ds.splits["train"].size
    return POD_CACHE / f"{ds.name}_r{r_max}_n{n_train_tag}.npz"


def get_pod(ds: FlowDataset, r_max: int = 512, n_train: int | None = None) -> POD:
    """:func:`compute_pod`, cached at ``models/pod/<name>_r<r_max>_n<n_train>.npz``."""
    cache_path = _cache_path(ds, r_max, n_train)
    if cache_path.exists():
        with np.load(cache_path) as data:
            log.debug("loaded cached POD basis from %s", cache_path)
            return POD(
                psi=data["psi"],
                sigma=data["sigma"],
                n_train=int(data["n_train"]),
                r_max=int(data["r_max"]),
                energy_frac=data["energy_frac"],
            )
    pod = compute_pod(ds, r_max=r_max, n_train=n_train)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Name already ends in ".npz": np.savez appends ".npz" itself when it doesn't, which
    # would otherwise silently write "<...>.npz.tmp.npz" and break the rename below.
    tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez(
        tmp_path,
        psi=pod.psi,
        sigma=pod.sigma,
        n_train=np.int64(pod.n_train),
        r_max=np.int64(pod.r_max),
        energy_frac=pod.energy_frac,
    )
    tmp_path.replace(cache_path)
    return pod


def project(pod: POD, x_flat: np.ndarray, r: int) -> np.ndarray:
    """Project flattened state(s) onto the first ``r`` POD modes.

    Parameters
    ----------
    pod
        A basis from :func:`compute_pod` / :func:`get_pod`.
    x_flat
        ``(..., n)`` flattened state(s), any float dtype.
    r
        Number of modes to project onto; clipped to ``pod.r_max``.

    Returns
    -------
    ``(..., r_eff)`` float64 coefficients, ``a = Psi[:, :r_eff]^T x``.
    """
    r_eff = int(min(r, pod.r_max))
    x_flat = np.asarray(x_flat, dtype=np.float64)
    return x_flat @ pod.psi[:, :r_eff]


def _main(argv: Any = None) -> int:  # pragma: no cover - thin CLI wrapper
    import argparse

    from src.datasets import load_dataset

    parser = argparse.ArgumentParser(description="Compute and cache a POD basis.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--r-max", type=int, default=512)
    parser.add_argument("--n-train", type=int, default=None)
    args = parser.parse_args(argv)
    ds = load_dataset(args.dataset)
    pod = get_pod(ds, r_max=args.r_max, n_train=args.n_train)
    log.info(
        "%s: r_max=%d n_train=%d energy@r_max=%.6f",
        ds.name,
        pod.r_max,
        pod.n_train,
        float(pod.energy_frac[-1]) if pod.r_max else 0.0,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(_main())
