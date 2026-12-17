"""Shared, read-only data access for the figure and table scripts.

Every number a figure or table draws comes from one of three places, never from a
fresh computation invented inside a plotting script:

1. ``results/results.csv`` (rebuilt on the fly from ``results/rows/*.json`` by
   ``src.collect_results``, so it is always current without a separate build step);
2. the per-run artefacts under ``results/runs/<run_id>/`` (``per_snapshot.npz``,
   ``gallery.npz``), read by ``run_id``;
3. the validation JSONs (``piv_physics_validation.json``, ``kolmogorov_validation.json``,
   ``tsb_pod_verification.json``).

Everything here degrades gracefully: a missing file, an empty table, or a dataset that
has not been processed yet returns ``None`` / an empty frame rather than raising, so a
figure script can decide for itself what to skip and print a clear ``[SKIP]`` message
(``style.note_skip``) instead of crashing the whole run.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import paths
from src.collect_results import collect

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# results.csv (rebuilt from the JSON rows every time, so it is never stale)
# --------------------------------------------------------------------------------------


def load_results(subset: str | None = None) -> pd.DataFrame:
    """The master results table, rebuilt from ``results/rows/*.json``.

    Returns an empty frame (with the right columns) rather than raising if no run has
    finished yet. ``subset='test_diff'`` re-aggregates every run on the snapshot indices
    common to all runs of its dataset, table T2).
    """
    try:
        df = collect(paths.ROWS, out_csv=None, subset=subset)
    except Exception as exc:  # noqa: BLE001 - a figure script must never die here
        log.warning("could not build results table (subset=%s): %s", subset, exc)
        return pd.DataFrame()
    return df


def filter_rows(
    df: pd.DataFrame,
    dataset: str | None = None,
    method: str | None = None,
    leray: int | None = None,
    **equals: Any,
) -> pd.DataFrame:
    """Convenience boolean filter; unknown / empty frame in gives empty frame out."""
    if df is None or df.empty:
        return df if df is not None else pd.DataFrame()
    out = df
    if dataset is not None:
        out = out[out["dataset"] == dataset]
    if method is not None:
        out = out[out["method"] == method]
    if leray is not None:
        out = out[out["leray"] == leray]
    for key, value in equals.items():
        if key in out.columns:
            out = out[out[key] == value]
    return out


# --------------------------------------------------------------------------------------
# Per-run artefacts
# --------------------------------------------------------------------------------------


def load_per_snapshot(run_id: str) -> dict[str, np.ndarray] | None:
    npz = paths.RUNS / run_id / "per_snapshot.npz"
    if not npz.exists():
        return None
    with np.load(npz) as data:
        return {k: data[k] for k in data.files}


def load_gallery(run_id: str) -> dict[str, np.ndarray] | None:
    npz = paths.RUNS / run_id / "gallery.npz"
    if not npz.exists():
        return None
    with np.load(npz) as data:
        return {k: data[k] for k in data.files}


def load_samples(run_id: str) -> dict[str, np.ndarray] | None:
    npz = paths.RUNS / run_id / "samples.npz"
    if not npz.exists():
        return None
    with np.load(npz) as data:
        return {k: data[k] for k in data.files}


# --------------------------------------------------------------------------------------
# Validation JSONs
# --------------------------------------------------------------------------------------


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("could not parse %s: %s", path, exc)
        return None


def piv_physics_validation() -> dict[str, Any] | None:
    return load_json(paths.RESULTS / "piv_physics_validation.json")


def kolmogorov_validation() -> dict[str, Any] | None:
    return load_json(paths.RESULTS / "kolmogorov_validation.json")


def tsb_pod_verification() -> dict[str, Any] | None:
    return load_json(paths.RESULTS / "tsb_pod_verification.json")


def truth_divergence_reference(dataset: str) -> float | None:
    """The single most authoritative "truth's own divergence" number for ``dataset``.

    Preferred source is the dataset's own contract verification block
    (``ds.meta['verification']['truth_is_not_divergence_free']['div_truth_norm_mean']``),
    written once by preprocessing and checked by ``tests/test_datasets.py``, which is the
    number docs/results.md quotes (0.549 for piv_tsb). Falls back to ``None`` rather
    than a number computed some other way, so a caller can decide whether to fall back to
    an average over its own evaluated cells (e.g. ``div_truth_mean`` in results.csv, which
    is computed on the test split only and can differ slightly from the full-record number
    quoted in the verification block).
    """
    try:
        from src.datasets import load_dataset
    except Exception:  # noqa: BLE001
        return None
    try:
        ds = load_dataset(dataset)
    except Exception:  # noqa: BLE001
        return None
    block = ds.meta.get("verification", {}).get("truth_is_not_divergence_free")
    if not block or "div_truth_norm_mean" not in block:
        return None
    return float(block["div_truth_norm_mean"])


#: r (POD rank) values probed for the projection-error floor, matching
#: validate_piv_physics.py exactly so a fallback computation and a cached JSON agree.
_FLOOR_RANKS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def projection_error_floor(dataset: str = "piv_tsb") -> dict[int, float] | None:
    """``{p: sqrt(1 - E_r)}`` linear projection-error floor, keyed by int p,
    identifying POD rank r with sensor count p as every degradation curve in this project
    does (docs/results.md).

    Prefers a cached ``*_physics_validation.json`` (``piv_tsb`` -> ``piv_physics_validation
    .json``) if one exists. Otherwise computes the same quantity directly from the
    dataset's own POD energy spectrum via :func:`src.linear.pod.get_pod`, exactly the
    formula ``validate_piv_physics.py`` uses (``sqrt(1 - cumulative energy at rank r)`` on
    the training block), so a figure never has to skip this line just because nobody has
    run the validation script for that dataset yet. ``get_pod`` caches its result under
    ``models/pod/``, so repeated calls (once per figure process) are cheap after the
    first. Returns ``None`` only when neither source is available (dataset not processed).
    """
    if dataset == "piv_tsb":
        data = piv_physics_validation()
    else:
        data = load_json(paths.RESULTS / f"{dataset}_physics_validation.json")
    if data and "projection_error_floor" in data:
        floor = data["projection_error_floor"]
        return {int(p): float(v["min_rel_l2"]) for p, v in floor.items()}

    try:
        from src.datasets import load_dataset
        from src.linear.pod import get_pod
        ds = load_dataset(dataset)
        pod = get_pod(ds, r_max=max(_FLOOR_RANKS))
    except Exception as exc:  # noqa: BLE001 - dataset not on disk, or any load failure
        log.warning("projection_error_floor(%s): POD unavailable (%s)", dataset, exc)
        return None

    floor: dict[int, float] = {}
    for r in _FLOOR_RANKS:
        if r <= pod.r_max:
            e = float(pod.energy_frac[r - 1])
            floor[r] = float(np.sqrt(max(1.0 - e, 0.0)))
    return floor or None


def find_run_id(
    df: pd.DataFrame,
    dataset: str,
    method: str,
    p: int,
    placement: str = "qr",
    noise_pct: float = 0,
    leray: int = 0,
    **equals: Any,
) -> str | None:
    """The ``run_id`` of the (first) cell matching these exact conditions, or None.

    Used by figures that need the actual reconstructed field (gallery.npz), not just an
    aggregate scalar from results.csv. If more than one row matches (should not happen for
    a fully-specified cell, but a sweep re-run under a different noise_seed could still
    collide on every other axis), the first by run_id is returned and a warning is logged
    rather than silently averaging fields together.
    """
    sub = filter_rows(
        df, dataset=dataset, method=method, leray=leray,
        p=p, placement=placement, noise_pct=noise_pct, **equals,
    )
    if sub.empty:
        return None
    if len(sub) > 1 and sub["run_id"].nunique() > 1:
        log.warning(
            "find_run_id(%s, %s, p=%s): %d matching rows with %d distinct run_ids, "
            "taking the first", dataset, method, p, len(sub), sub["run_id"].nunique(),
        )
    return str(sub.iloc[0]["run_id"])


def leray_aggregate_by_method(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """One row per method: divergence and relative L2, raw vs. Leray-projected, averaged
    over every sensor count, placement and noise level run so far for that (dataset,
    method) pair. This is the exact aggregation docs/results.md uses, so numbers
    computed here match the prose there; shared by Figure 6 and Table T4 so the figure and
    the table can never quietly disagree with each other.
    """
    from src.registry import METHOD_ORDER

    dsub = df[df["dataset"] == dataset]
    rows = []
    for key in METHOD_ORDER:
        msub = dsub[dsub["method"] == key]
        if msub.empty:
            continue
        raw = msub[msub["leray"] == 0]
        proj = msub[msub["leray"] == 1]
        if raw.empty or proj.empty:
            continue
        rows.append({
            "method": key,
            "div_raw": raw["div_norm_mean"].mean(),
            "div_proj": proj["div_norm_mean"].mean(),
            "div_truth_raw": raw["div_truth_mean"].mean(),
            "div_truth_proj": proj["div_truth_mean"].mean(),
            "rel_raw": raw["rel_l2_mean"].mean(),
            "rel_proj": proj["rel_l2_mean"].mean(),
            "spec_err_raw": raw["spec_err_mean"].mean() if "spec_err_mean" in raw else float("nan"),
            "spec_err_proj": proj["spec_err_mean"].mean() if "spec_err_mean" in proj else float("nan"),
            "wall_res_raw": raw["wall_res_mean"].mean() if "wall_res_mean" in raw else float("nan"),
            "wall_res_proj": proj["wall_res_mean"].mean() if "wall_res_mean" in proj else float("nan"),
            "n_raw": len(raw),
            "n_proj": len(proj),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Datasets actually on disk right now
# --------------------------------------------------------------------------------------

ALL_DATASETS: tuple[str, ...] = ("piv_tsb", "cyl_re100", "cyl_re200", "kolm_re40")


def available_datasets() -> list[str]:
    return [name for name in ALL_DATASETS if paths.processed_h5(name).exists()]
