"""Ensemble evaluation of the guided sampler.

The whole reason this module exists separately from ``src/evaluate.py`` is one conceptual
point that matters most in this project: a
posterior sampler is not an MSE minimiser, so judging a single diffusion draw by relative
L2 against the truth applies a criterion from the wrong category of estimator. Two numbers
are therefore always produced together and never collapsed into one:

``rel_l2``
    error of the **ensemble mean**, which estimates the posterior mean. This is the
    apples-to-apples comparison against gappy POD, the Bayesian estimator and the shallow
    decoder, all of which are trying to hit exactly that target.

``rel_l2_sample``
    the mean over the M members of each member's own error, reported with its spread. This
    is the honest per-draw number, and it is *expected* to be worse; that gap is a result,
    not a defect.

Both are computed on the fluctuation field in physical units over valid pixels, both
components stacked, which is why ``to_physical`` is applied before any
norm is taken.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from src.paths import RESULTS

if TYPE_CHECKING:  # pragma: no cover
    from src.config import RunConfig
    from src.datasets import FlowDataset
    from src.sensors import SensorSet

log = logging.getLogger(__name__)

N_ENSEMBLE_DEFAULT: int = 8
"""M = 8 posterior samples per snapshot."""


# --------------------------------------------------------------------------------------
# metrics plumbing
# --------------------------------------------------------------------------------------


def _rel_l2(xhat: np.ndarray, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``src.metrics.rel_l2`` when it is present, else the identical local formula."""
    try:
        from src.metrics import rel_l2 as _impl

        return _impl(xhat, x, mask)
    except ImportError:  # pragma: no cover - only if the module is missing
        m = np.asarray(mask, dtype=bool)
        diff2 = np.sum(((xhat - x) ** 2) * m, axis=(-2, -1)).sum(axis=-1)
        x2 = np.sum((np.asarray(x) ** 2) * m, axis=(-2, -1)).sum(axis=-1)
        return np.sqrt(diff2) / np.sqrt(np.maximum(x2, 1e-30))


def _aggregate(v: np.ndarray, prefix: str) -> dict[str, float]:
    """``mean``, ``std`` and a 95 % CI of the mean."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = max(v.size, 1)
    std = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return {
        f"{prefix}_mean": float(v.mean()) if v.size else float("nan"),
        f"{prefix}_std": std,
        f"{prefix}_ci95": 1.96 * std / float(np.sqrt(n)),
    }


# --------------------------------------------------------------------------------------
# the two accuracy columns
# --------------------------------------------------------------------------------------


def ensemble_accuracy(
    samples_n: np.ndarray,
    truth_n: np.ndarray,
    ds: "FlowDataset",
) -> dict[str, Any]:
    """Both accuracy numbers, plus their per-snapshot arrays.

    Parameters
    ----------
    samples_n
        ``(M, N, 2, Ny, Nx)`` posterior samples in **normalised** units.
    truth_n
        ``(N, 2, Ny, Nx)`` ground truth in normalised units.
    ds
        The dataset, used for ``scale`` and ``mask`` when converting to physical units.

    Returns
    -------
    dict
        ``rel_l2`` ``(N,)`` of the ensemble mean, ``rel_l2_sample`` ``(N,)`` averaged over
        members, ``rel_l2_sample_all`` ``(M, N)``, ``rel_l2_sample_std`` ``(N,)``, the
        ensemble ``mean`` and ``std`` fields, and the aggregated scalars.
    """
    from src.datasets import to_physical

    samples_n = np.asarray(samples_n, dtype=np.float32)
    truth_n = np.asarray(truth_n, dtype=np.float32)
    if samples_n.ndim != 5:
        raise ValueError(f"samples must be (M, N, 2, Ny, Nx), got {samples_n.shape}")
    if samples_n.shape[1:] != truth_n.shape:
        raise ValueError(
            f"samples {samples_n.shape} and truth {truth_n.shape} disagree on (N, 2, Ny, Nx)"
        )
    m = samples_n.shape[0]

    mean_n = samples_n.mean(axis=0)
    std_n = samples_n.std(axis=0, ddof=1) if m > 1 else np.zeros_like(mean_n)

    truth_p = to_physical(ds, truth_n)
    mean_p = to_physical(ds, mean_n)
    samples_p = to_physical(ds, samples_n)
    mask = np.asarray(ds.mask, dtype=bool)

    rel = np.asarray(_rel_l2(mean_p, truth_p, mask), dtype=np.float64).reshape(-1)
    rel_all = np.asarray(
        _rel_l2(samples_p, truth_p[None, ...], mask), dtype=np.float64
    ).reshape(m, -1)
    rel_sample = rel_all.mean(axis=0)

    out: dict[str, Any] = {
        "rel_l2": rel,
        "rel_l2_sample": rel_sample,
        "rel_l2_sample_all": rel_all,
        "rel_l2_sample_std": rel_all.std(axis=0, ddof=1) if m > 1 else np.zeros_like(rel_sample),
        "mean": mean_n,
        "std": std_n,
        "ens_size": m,
    }
    out.update(_aggregate(rel, "rel_l2"))
    out.update(_aggregate(rel_sample, "rel_l2_sample"))
    out["ensemble_gain"] = float(
        out["rel_l2_sample_mean"] - out["rel_l2_mean"]
    )  # positive means averaging helps, the expected sign for a real posterior
    return out


def ensemble_uncertainty(
    samples_n: np.ndarray,
    truth_n: np.ndarray,
    ds: "FlowDataset",
    levels: Sequence[float] = (0.5, 0.8, 0.95),
) -> dict[str, Any]:
    """CRPS, PICP and the miscalibration area, in physical units.

    Uses ``src.metrics`` when available. Coverage comes from the Gaussian fit
    ``N(mean, std)`` of the members, because M = 8 cannot resolve a 95 % interval
    empirically; the same convention is used for every family so all three are treated
    identically.
    """
    from src.datasets import to_physical

    mask = np.asarray(ds.mask, dtype=bool)
    truth_p = to_physical(ds, np.asarray(truth_n, dtype=np.float32))
    samples_p = to_physical(ds, np.asarray(samples_n, dtype=np.float32))
    mu = samples_p.mean(axis=0)
    sigma = samples_p.std(axis=0, ddof=1) if samples_p.shape[0] > 1 else np.zeros_like(mu)

    out: dict[str, Any] = {}
    try:
        from src.metrics import (
            crps_ensemble,
            miscalibration_area,
            picp,
            reliability_curve,
        )
    except ImportError:  # pragma: no cover - only if the module is missing
        log.warning("src.metrics unavailable; skipping the uncertainty columns")
        return out

    crps = np.asarray(crps_ensemble(samples_p, truth_p, mask), dtype=np.float64).reshape(-1)
    cov = np.asarray(picp(mu, sigma, truth_p, mask, levels=tuple(levels)), dtype=np.float64)
    nominal, empirical = reliability_curve(mu, sigma, truth_p, mask)
    out["crps"] = crps
    out["picp"] = cov
    out.update(_aggregate(crps, "crps"))
    for i, lv in enumerate(levels):
        out[f"picp{int(round(lv * 100))}"] = float(cov[:, i].mean())
    out["miscal_area"] = float(miscalibration_area(nominal, empirical))
    out["reliability_nominal"] = np.asarray(nominal, dtype=np.float64)
    out["reliability_empirical"] = np.asarray(empirical, dtype=np.float64)
    return out


def divergence_columns(
    samples_n: np.ndarray, truth_n: np.ndarray, ds: "FlowDataset"
) -> dict[str, Any]:
    """Normalised divergence of the ensemble mean, of a single member, and of the truth.

    The truth's own value travels with every reported number:
    on the PIV data the experimental truth is itself far from divergence-free.
    """
    try:
        from src.physics import normalised_divergence
    except ImportError:  # pragma: no cover - only if the module is missing
        return {}
    from src.datasets import to_physical

    mask = np.asarray(ds.mask, dtype=bool)
    per = (bool(ds.periodic[0]), bool(ds.periodic[1]))
    mean_p = to_physical(ds, np.asarray(samples_n, dtype=np.float32).mean(axis=0))
    member_p = to_physical(ds, np.asarray(samples_n[0], dtype=np.float32))
    truth_p = to_physical(ds, np.asarray(truth_n, dtype=np.float32))
    div_mean = np.asarray(normalised_divergence(mean_p, ds.dx, ds.dy, per, mask))
    div_member = np.asarray(normalised_divergence(member_p, ds.dx, ds.dy, per, mask))
    div_truth = np.asarray(normalised_divergence(truth_p, ds.dx, ds.dy, per, mask))
    return {
        "div_norm": div_mean,
        "div_norm_sample": div_member,
        "div_truth": div_truth,
        "div_norm_mean": float(div_mean.mean()),
        "div_norm_sample_mean": float(div_member.mean()),
        "div_truth_mean": float(div_truth.mean()),
    }


# --------------------------------------------------------------------------------------
# the driver
# --------------------------------------------------------------------------------------


def draw_ensemble(
    sampler: Any,
    y: np.ndarray,
    keep: np.ndarray,
    sensor_sets: "SensorSet | list[SensorSet]",
    shape: tuple[int, int, int],
    n_samples: int = N_ENSEMBLE_DEFAULT,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Sample every snapshot in turn. Returns ``((M, N, 2, Ny, Nx), seconds_per_snapshot)``."""
    y = np.asarray(y, dtype=np.float32)
    n = y.shape[0]
    keep = np.asarray(keep, dtype=bool)
    if keep.ndim == 1:
        keep = np.broadcast_to(keep, y.shape)
    sets = sensor_sets if isinstance(sensor_sets, list) else [sensor_sets] * n

    out = np.empty((n_samples, n, *shape), dtype=np.float32)
    t0 = time.perf_counter()
    for i in range(n):
        out[:, i] = sampler.sample(
            y[i], keep[i], sets[i], n_samples=n_samples, seed=seed + i
        ).numpy()
    elapsed = time.perf_counter() - t0
    return out, elapsed / max(n, 1)


def evaluate_diffusion(
    ds: "FlowDataset",
    cfg: "RunConfig",
    device: str = "cpu",
    split: str | None = None,
    n_eval: int | None = None,
    n_samples: int = N_ENSEMBLE_DEFAULT,
    sensor_set: "SensorSet | None" = None,
) -> dict[str, Any]:
    """End-to-end evaluation of one diffusion cell, returning the CSV-ready scalars.

    Builds the sensor set and the noisy readings through ``src.sensors`` (so the noise
    model, dropout and RNG are the project's, not this module's), draws the ensemble, and
    returns both accuracy columns plus the uncertainty and divergence columns.
    """
    from src.datasets import get_split
    from src.diffusion.guided_sampler import DiffusionReconstructor
    from src.sensors import dropout_mask, make_sensor_set, measure

    split = split or cfg.eval_split
    idx = ds.splits[split]
    if n_eval is not None:
        idx = idx[: int(n_eval)]
    elif cfg.n_eval is not None:
        idx = idx[: int(cfg.n_eval)]
    truth_n = ds.fluct[idx]

    recon = DiffusionReconstructor()
    ss = sensor_set
    if ss is None:
        pod = None
        if cfg.placement in ("qr", "wall"):
            from src.linear.pod import get_pod

            pod = get_pod(ds, r_max=max(cfg.p, 32), n_train=cfg.n_train)
        ss = make_sensor_set(cfg.placement, ds, cfg.p, cfg.placement_seed, pod=pod)

    recon.fit(ds, cfg, ss, device)
    y = measure(ds, truth_n, ss, cfg.noise_pct, cfg.noise_model, cfg.noise_seed, idx)
    keep = (
        dropout_mask(cfg.p, cfg.dropout_pct / 100.0, cfg.dropout_seed, idx)
        if cfg.dropout_pct > 0
        else np.ones_like(y, dtype=bool)
    )

    variant = DiffusionReconstructor.normalise_variant(cfg.method, cfg.variant)
    samples, s_per_snap = draw_ensemble(
        recon.sampler,
        y,
        keep,
        ss,
        ds.shape,
        n_samples=n_samples,
        seed=int(variant["sample_seed"]),
    )

    row: dict[str, Any] = {
        "dataset": ds.name,
        "method": cfg.method,
        "p": cfg.p,
        "placement": cfg.placement,
        "noise_pct": cfg.noise_pct,
        "n_test": int(idx.size),
        "infer_s_per_snap": s_per_snap,
        "infer_device": str(device),
        "n_params": recon.n_params,
        **recon.extra,
    }
    row.update(ensemble_accuracy(samples, truth_n, ds))
    row.update(ensemble_uncertainty(samples, truth_n, ds))
    row.update(divergence_columns(samples, truth_n, ds))
    row["samples"] = samples
    row["idx"] = idx
    return row


def scalar_row(row: dict[str, Any]) -> dict[str, Any]:
    """Drop the per-snapshot arrays, leaving the flat scalars a CSV row wants."""
    return {k: v for k, v in row.items() if not isinstance(v, np.ndarray)}


def _main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI
    parser = argparse.ArgumentParser(description="Evaluate one guided-diffusion cell")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", default="diff_dps")
    parser.add_argument("--p", type=int, default=32)
    parser.add_argument("--placement", default="qr")
    parser.add_argument("--noise-pct", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--zeta", type=float, default=1.0)
    parser.add_argument("--n-samples", type=int, default=N_ENSEMBLE_DEFAULT)
    parser.add_argument("--n-eval", type=int, default=8)
    parser.add_argument("--split", default="test_diff")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    import torch  # noqa: F401  (device string validation happens downstream)

    from src.config import RunConfig
    from src.datasets import load_dataset

    ds = load_dataset(args.dataset)
    cfg = RunConfig(
        dataset=args.dataset,
        method=args.method,
        variant={
            "train_variant": "default",
            "steps": args.steps,
            "zeta": args.zeta,
            "n_samples": args.n_samples,
        },
        p=args.p,
        placement=args.placement,
        noise_pct=args.noise_pct,
        eval_split=args.split,
    )
    row = evaluate_diffusion(
        ds, cfg, device=args.device, n_eval=args.n_eval, n_samples=args.n_samples
    )
    flat = scalar_row(row)
    log.info(
        "rel_l2 (ensemble mean) = %.4f, rel_l2_sample = %.4f over %d snapshots",
        flat["rel_l2_mean"],
        flat["rel_l2_sample_mean"],
        flat["n_test"],
    )
    out = Path(args.out) if args.out else RESULTS / f"diffusion_eval_{args.dataset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(flat, indent=2, default=float), encoding="utf-8")
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
