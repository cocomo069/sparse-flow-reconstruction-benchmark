"""Scoring one prediction into the two CSV rows of a run.

Every cell of the benchmark produces **two** rows, ``leray = 0`` and ``leray = 1``, from a
single call to a method's ``predict``. Projection is free (it is an FFT), and the pair is
what the divergence figure is made of: how much of a method's divergence is an artefact of
the reconstruction and how much survives an exact projection.

Conventions this module obeys, all from
--------------------------------------------------------
* Error metrics are computed on the **fluctuation field in physical units**, over valid
  pixels, both components stacked. ``to_physical`` is applied before anything is scored.
* The Leray projection is applied **in physical units**. It has to be: the projector is
  divergence-free in physical space, and ``u`` and ``v`` carry different normalisation
  scales, so projecting the normalised field would not produce a divergence-free physical
  field.
* The POD coefficient error is the documented exception: it is computed in normalised
  units, because that is the space the cached POD basis lives in.
* ``div_truth`` receives the same treatment as the prediction in each row, so the
  ``leray = 1`` row compares a projected reconstruction against a projected truth, and the
  ``leray = 0`` row reports the truth's raw divergence (0.52 to 0.56 on the PIV data,
  which is the floor line of Figure 6).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src import metrics as M
from src import physics
from src.datasets import to_physical
from src.linear.pod import get_pod

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.base import Prediction
    from src.config import RunConfig
    from src.datasets import FlowDataset
    from src.linear.pod import POD

log = logging.getLogger(__name__)

POD_METRIC_MODES: int = 10
"""the coefficient error always uses the first 10 modes."""

POD_METRIC_RMAX: int = 32
"""Rank requested from the cached POD used *only* by the coefficient metric."""

PICP_LEVELS: tuple[float, float, float] = (0.5, 0.8, 0.95)

GALLERY_MAX_SAMPLES: int = 4
"""the gallery keeps at most four ensemble members."""

LERAY_EDGE_TREATMENT: str = "mirror"
"""Default edge treatment; ``physics.leray_project`` also accepts ``'window'``."""


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def metric_pod(ds: "FlowDataset") -> "POD":
    """The dataset's cached POD used by the coefficient metric, independent of the method.

    Deliberately built with ``n_train=None`` so that an Axis-T run (which trains its own
    method on a truncated block) is still judged against the same basis as every other run
    on that dataset.
    """
    return get_pod(ds, r_max=POD_METRIC_RMAX, n_train=None)


def _project(uv_phys: np.ndarray, ds: "FlowDataset") -> np.ndarray:
    """Leray-project a ``(..., 2, Ny, Nx)`` physical field, preserving the leading shape."""
    arr = np.asarray(uv_phys)
    lead = arr.shape[:-3]
    flat = arr.reshape((-1, *arr.shape[-3:]))
    out = physics.leray_project(
        flat,
        ds.dx,
        ds.dy,
        ds.periodic,
        mask=ds.mask,
        edge_treatment=LERAY_EDGE_TREATMENT,
    )
    return np.asarray(out).reshape((*lead, *arr.shape[-3:]))


def _pad_modes(values: np.ndarray, n_modes: int) -> np.ndarray:
    """Pad a ``(N, k)`` per-mode array with NaN out to ``n_modes`` columns.

    The synthetic fixture has exact rank 6, so its cached POD offers fewer than 10 modes.
    Reporting NaN for the missing ones is honest; silently reporting a 6-wide list under a
    column documented as 10 wide would not be.
    """
    values = np.atleast_2d(np.asarray(values, dtype=np.float64))
    if values.shape[1] >= n_modes:
        return values[:, :n_modes]
    pad = np.full((values.shape[0], n_modes - values.shape[1]), np.nan)
    return np.concatenate([values, pad], axis=1)


def _agg(prefix: str, values: np.ndarray) -> dict[str, float]:
    a = M.aggregate(np.asarray(values, dtype=np.float64))
    return {
        f"{prefix}_mean": a["mean"],
        f"{prefix}_std": a["std"],
        f"{prefix}_ci95": a["ci95"],
    }


def _nan_mean(values: np.ndarray | None) -> float:
    if values is None:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.any(np.isfinite(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _column_means(values: np.ndarray) -> list[float | None]:
    """Per-column mean of a ``(N, k)`` array, with an all-NaN column reported as None.

    ``np.nanmean`` of an all-NaN column is a NaN plus a RuntimeWarning; the padded columns
    of a low-rank dataset (the synthetic fixture is exactly rank 6) are all-NaN by
    construction, so they are handled explicitly rather than warned about every run.
    """
    arr = np.atleast_2d(np.asarray(values, dtype=np.float64))
    out: list[float | None] = []
    for j in range(arr.shape[1]):
        col = arr[:, j]
        finite = np.isfinite(col)
        out.append(float(col[finite].mean()) if finite.any() else None)
    return out


# --------------------------------------------------------------------------------------
# The scoring pass
# --------------------------------------------------------------------------------------

#: Truth-side quantities per (dataset, snapshot set). Every cell of a sweep scores against the
#: same truth, and on 2026-10-03 recomputing its Leray projection, divergence, spectra and wall
#: residual was about half of an operator-evaluation cell's time. Same computation, done once
#: per process, so the numbers are bit-identical. Kept to 2 entries: one entry holds two float64
#: copies of a test split plus their metrics (several hundred MB on the cylinder), and with 6
#: entries three pool workers grew to about 16 GB between them and took the machine to 96 %
#: memory commit on 2026-10-04. A sweep works through one dataset at a time, so 2 is enough.
_TRUTH_CACHE: dict[tuple, dict[str, Any]] = {}
_TRUTH_CACHE_MAX: int = 2


def _truth_metrics(truth_phys: np.ndarray, ds: "FlowDataset") -> dict[str, Any]:
    _, E = physics.radial_spectrum(truth_phys, ds.dx, ds.dy, ds.periodic)
    return {
        "E": E,
        "div": physics.normalised_divergence(truth_phys, ds.dx, ds.dy, ds.periodic, ds.mask),
        "wall": (physics.wall_residual(truth_phys, ds.wall_row, ds.u_ref)
                 if ds.wall_row is not None else None),
    }


def _truth_bundle(truth_n: np.ndarray, ds: "FlowDataset", snapshot_idx: np.ndarray) -> dict[str, Any]:
    """Physical truth, its Leray projection and both treatments' truth metrics, memoised.

    The key carries the snapshot indices and a checksum of the truth array itself, so a
    different split, subset or truth can never be served a stale entry.
    """
    idx = np.ascontiguousarray(np.asarray(snapshot_idx, dtype=np.int64))
    key = (
        str(ds.name),
        tuple(truth_n.shape),
        hashlib.sha1(idx.tobytes()).hexdigest(),
        hashlib.sha1(np.ascontiguousarray(truth_n).tobytes()).hexdigest(),
    )
    hit = _TRUTH_CACHE.get(key)
    if hit is not None:
        return hit
    truth_phys = to_physical(ds, truth_n)
    truth_df_phys = _project(truth_phys, ds)
    bundle = {
        "truth_phys": truth_phys,
        "truth_df_phys": truth_df_phys,
        "metrics": {0: _truth_metrics(truth_phys, ds), 1: _truth_metrics(truth_df_phys, ds)},
    }
    if len(_TRUTH_CACHE) >= _TRUTH_CACHE_MAX:
        _TRUTH_CACHE.pop(next(iter(_TRUTH_CACHE)))
    _TRUTH_CACHE[key] = bundle
    return bundle


def _score_one(
    mean_phys: np.ndarray,
    samples_phys: np.ndarray | None,
    std_phys: np.ndarray | None,
    truth_phys: np.ndarray,
    truth_df_phys: np.ndarray,
    mean_norm: np.ndarray,
    truth_norm: np.ndarray,
    ds: "FlowDataset",
    pod: "POD",
    truth_metrics: dict[str, Any] | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Score one treatment (raw or projected). Returns (scalars, per-snapshot arrays)."""
    mask = ds.mask
    per: dict[str, np.ndarray] = {}

    per["rel_l2"] = M.rel_l2(mean_phys, truth_phys, mask)
    comp = M.rel_l2_per_component(mean_phys, truth_phys, mask)
    per["rel_l2_u"] = comp[..., 0]
    per["rel_l2_v"] = comp[..., 1]
    per["rel_l2_vs_dftruth"] = M.rel_l2(mean_phys, truth_df_phys, mask)

    if samples_phys is not None and samples_phys.shape[0] > 0:
        per["rel_l2_sample"] = M.rel_l2(samples_phys, truth_phys[None, ...], mask).mean(axis=0)
    else:
        per["rel_l2_sample"] = per["rel_l2"].copy()

    per["pod_coef_err"] = _pad_modes(
        M.pod_coef_error(mean_norm, truth_norm, pod, n_modes=POD_METRIC_MODES),
        POD_METRIC_MODES,
    )
    if truth_metrics is None:
        truth_metrics = _truth_metrics(truth_phys, ds)
    per["spec_err"] = M.spectrum_error_vs(mean_phys, truth_metrics["E"], ds.dx, ds.dy, ds.periodic)
    per["div_norm"] = physics.normalised_divergence(
        mean_phys, ds.dx, ds.dy, ds.periodic, mask
    )
    per["div_truth"] = truth_metrics["div"]

    if ds.wall_row is not None:
        per["wall_res"] = physics.wall_residual(mean_phys, ds.wall_row, ds.u_ref)
        per["wall_res_truth"] = truth_metrics["wall"]

    # -- uncertainty ---------------------------------------------------------------------
    mu: np.ndarray | None = None
    sigma: np.ndarray | None = None
    if samples_phys is not None and samples_phys.shape[0] > 1:
        per["crps"] = M.crps_ensemble(samples_phys, truth_phys, mask)
        mu, sigma = M.ensemble_to_gaussian(samples_phys)
    elif std_phys is not None:
        per["crps"] = M.crps_gaussian(mean_phys, std_phys, truth_phys, mask)
        mu, sigma = mean_phys, np.broadcast_to(std_phys, mean_phys.shape)
    else:
        # a deterministic method gets CRPS = MAE, which is exactly what
        # the energy-form ensemble CRPS reduces to for a one-member ensemble.
        per["crps"] = M.crps_ensemble(mean_phys[None, ...], truth_phys, mask)

    scalars: dict[str, float] = {}
    scalars.update(_agg("rel_l2", per["rel_l2"]))
    scalars["rel_l2_sample_mean"] = _nan_mean(per["rel_l2_sample"])
    scalars["rel_l2_vs_dftruth_mean"] = _nan_mean(per["rel_l2_vs_dftruth"])
    scalars["rel_l2_u_mean"] = _nan_mean(per["rel_l2_u"])
    scalars["rel_l2_v_mean"] = _nan_mean(per["rel_l2_v"])
    scalars["pod_coef_err_mean"] = _nan_mean(per["pod_coef_err"])
    scalars["pod_coef_err_modes"] = json.dumps(_column_means(per["pod_coef_err"]))
    scalars["spec_err_mean"] = _nan_mean(per["spec_err"])
    scalars["div_norm_mean"] = _nan_mean(per["div_norm"])
    scalars["div_truth_mean"] = _nan_mean(per["div_truth"])
    scalars["wall_res_mean"] = _nan_mean(per.get("wall_res"))
    scalars["wall_res_truth_mean"] = _nan_mean(per.get("wall_res_truth"))
    scalars["crps_mean"] = _nan_mean(per["crps"])

    if mu is not None and sigma is not None:
        cov = M.picp(mu, sigma, truth_phys, mask, levels=PICP_LEVELS)
        per["picp"] = cov
        scalars["picp50"] = float(np.mean(cov[..., 0]))
        scalars["picp80"] = float(np.mean(cov[..., 1]))
        scalars["picp95"] = float(np.mean(cov[..., 2]))
        nominal, empirical = M.reliability_curve(mu, sigma, truth_phys, mask)
        per["reliability_nominal"] = nominal
        per["reliability_empirical"] = empirical
        scalars["miscal_area"] = M.miscalibration_area(nominal, empirical)
    else:
        scalars["picp50"] = float("nan")
        scalars["picp80"] = float("nan")
        scalars["picp95"] = float("nan")
        scalars["miscal_area"] = float("nan")

    return scalars, per


def evaluate_prediction(
    pred: "Prediction",
    truth_n: np.ndarray,
    ds: "FlowDataset",
    pod: "POD",
    cfg: "RunConfig",
    snapshot_idx: np.ndarray,
    run_dir: Path | None = None,
    save_samples: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score one prediction into ``(row_raw, row_leray)``.

    Parameters
    ----------
    pred
        What the method returned, in **normalised** units.
    truth_n
        ``(N, 2, Ny, Nx)`` ground truth in normalised units, same order as ``pred.mean``.
    pod
        The dataset's cached POD used by the coefficient metric (see :func:`metric_pod`).
    snapshot_idx
        The global snapshot indices of the evaluated split, written into the per-snapshot
        artefact so that ``collect_results.py --subset test_diff`` can intersect runs.
    run_dir
        When given, ``per_snapshot.npz`` and ``gallery.npz`` are written there
.
    save_samples
        Additionally store every ensemble member as float16 (diffusion runs on
        ``test_diff``, about 8 MB per Kolmogorov cell).

    Returns
    -------
    Two flat dicts of metric columns, one per value of the ``leray`` key. Neither contains
    identity or provenance columns: ``run_sweep.run_one`` adds those.
    """
    truth_n = np.asarray(truth_n, dtype=np.float32)
    mean_n = np.asarray(pred.mean, dtype=np.float32)
    if mean_n.shape != truth_n.shape:
        raise ValueError(
            f"prediction mean {mean_n.shape} does not match truth {truth_n.shape}"
        )
    samples_n = None if pred.samples is None else np.asarray(pred.samples, dtype=np.float32)
    std_n = None if pred.std is None else np.asarray(pred.std, dtype=np.float32)

    bundle = _truth_bundle(truth_n, ds, snapshot_idx)
    truth_phys = bundle["truth_phys"]
    truth_df_phys = bundle["truth_df_phys"]
    scale = ds.scale.reshape((2, 1, 1)).astype(np.float64)

    treatments: dict[int, dict[str, np.ndarray]] = {}

    # -- leray = 0, raw ------------------------------------------------------------------
    treatments[0] = {
        "mean_phys": to_physical(ds, mean_n),
        "mean_norm": mean_n,
        "truth_phys": truth_phys,
        "truth_norm": truth_n,
        "samples_phys": None if samples_n is None else to_physical(ds, samples_n),
        "std_phys": None if std_n is None else np.abs(std_n) * scale.astype(np.float32),
    }

    # -- leray = 1, projected ------------------------------------------------------------
    mean_phys_l = _project(treatments[0]["mean_phys"], ds)
    if treatments[0]["samples_phys"] is not None:
        samples_phys_l = _project(treatments[0]["samples_phys"], ds)
        # The projected ensemble defines its own mean and spread; recomputing them keeps
        # the calibration columns of the projected row internally consistent.
        if samples_phys_l.shape[0] > 1:
            mean_phys_l = samples_phys_l.mean(axis=0)
            std_phys_l = samples_phys_l.std(axis=0, ddof=1)
        else:
            std_phys_l = treatments[0]["std_phys"]
    else:
        samples_phys_l = None
        # An analytic posterior std (bayes) is not a field realisation, so it is carried
        # through unprojected rather than pretending a projector acts on a std map.
        std_phys_l = treatments[0]["std_phys"]

    treatments[1] = {
        "mean_phys": mean_phys_l,
        "mean_norm": (mean_phys_l.astype(np.float64) / scale).astype(np.float32),
        "truth_phys": truth_df_phys,
        "truth_norm": (truth_df_phys.astype(np.float64) / scale).astype(np.float32),
        "samples_phys": samples_phys_l,
        "std_phys": std_phys_l,
    }

    rows: dict[int, dict[str, Any]] = {}
    per_all: dict[int, dict[str, np.ndarray]] = {}
    for leray, t in treatments.items():
        scalars, per = _score_one(
            mean_phys=t["mean_phys"],
            samples_phys=t["samples_phys"],
            std_phys=t["std_phys"],
            truth_phys=t["truth_phys"],
            truth_df_phys=truth_df_phys,
            mean_norm=t["mean_norm"],
            truth_norm=t["truth_norm"],
            ds=ds,
            pod=pod,
            truth_metrics=bundle["metrics"][leray],
        )
        rows[leray] = scalars
        per_all[leray] = per

    if run_dir is not None:
        save_run_artifacts(
            run_dir=Path(run_dir),
            snapshot_idx=np.asarray(snapshot_idx, dtype=np.int64),
            per_all=per_all,
            treatments=treatments,
            ds=ds,
            save_samples=save_samples,
        )

    return rows[0], rows[1]


# --------------------------------------------------------------------------------------
# Artefacts
# --------------------------------------------------------------------------------------


def save_run_artifacts(
    run_dir: Path,
    snapshot_idx: np.ndarray,
    per_all: dict[int, dict[str, np.ndarray]],
    treatments: dict[int, dict[str, np.ndarray]],
    ds: "FlowDataset",
    save_samples: bool = False,
) -> None:
    """Write ``per_snapshot.npz``, ``gallery.npz`` and (optionally) ``samples.npz``.

    Writes go to a temporary sibling first and are then replaced, so a sweep killed
    mid-write never leaves a half-written ``.npz`` that a later collection would choke on.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, np.ndarray] = {"idx": np.asarray(snapshot_idx, dtype=np.int64)}
    for leray, per in per_all.items():
        for name, arr in per.items():
            payload[f"{name}_leray{leray}"] = np.asarray(arr, dtype=np.float64)
    _atomic_savez(run_dir / "per_snapshot.npz", payload)

    gallery_ids = np.asarray(ds.splits.get("gallery", np.empty(0, dtype=np.int64)))
    idx = np.asarray(snapshot_idx, dtype=np.int64)
    positions = np.array([int(np.flatnonzero(idx == g)[0]) for g in gallery_ids if np.any(idx == g)],
                         dtype=np.int64)
    gal: dict[str, np.ndarray] = {"gallery_idx": idx[positions] if positions.size else np.empty(0, np.int64)}
    if positions.size:
        for leray, t in treatments.items():
            gal[f"mean_leray{leray}"] = t["mean_phys"][positions].astype(np.float16)
            if t["std_phys"] is not None:
                std = np.asarray(t["std_phys"])
                take = positions if std.shape[0] == idx.size else np.zeros_like(positions)
                gal[f"std_leray{leray}"] = std[take].astype(np.float16)
            if t["samples_phys"] is not None:
                gal[f"samples_leray{leray}"] = (
                    t["samples_phys"][:GALLERY_MAX_SAMPLES][:, positions].astype(np.float16)
                )
        gal["truth"] = treatments[0]["truth_phys"][positions].astype(np.float16)
    _atomic_savez(run_dir / "gallery.npz", gal)

    if save_samples and treatments[0]["samples_phys"] is not None:
        _atomic_savez(
            run_dir / "samples.npz",
            {
                "idx": idx,
                "samples_leray0": treatments[0]["samples_phys"].astype(np.float16),
                "samples_leray1": np.asarray(treatments[1]["samples_phys"]).astype(np.float16),
            },
        )


def _atomic_savez(path: Path, arrays: dict[str, np.ndarray]) -> None:
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


__all__ = [
    "POD_METRIC_MODES",
    "POD_METRIC_RMAX",
    "evaluate_prediction",
    "metric_pod",
    "save_run_artifacts",
]
