"""Rebuild ``results/results.csv`` from the immutable per-run JSON rows.

``results.csv`` is a **derived artefact**. Nothing appends to it, ever: on Windows two
processes appending to the same CSV interleave partial lines and corrupt the file.
The source of truth is one immutable JSON per
``(config_hash, leray)`` under ``results/rows/``, and this module folds those into a
table whose columns are exactly the schema.

Running it twice on an unchanged ``rows/`` directory produces a byte-identical CSV: rows
are sorted by a total key and floats are written through a fixed formatter.

Two things this module never does. It never deletes anything: rows are immutable, and a row
it cannot parse is skipped with a warning rather than removed. And it never recurses: it
reads ``<rows_dir>/*.json`` and nothing below it, which is what keeps a smoke sweep's own
tree (``results/smoke/rows``, declared by ``S0_smoke.yaml``'s ``results_dir`` key) out of
the production ``results.csv``. Smoke cells are tiny models on the synthetic fixture and are
diagnostics, not results.

Usage::

    python -m src.collect_results
    python -m src.collect_results --subset test_diff --out results/results_test_diff.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src import paths

log = logging.getLogger(__name__)

CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "leray",
    "timestamp",
    "code_version",
    "dataset",
    "method",
    "variant_json",
    "p",
    "placement",
    "placement_seed",
    "noise_pct",
    "noise_model",
    "noise_seed",
    "dropout_pct",
    "dropout_seed",
    "moving",
    "train_seed",
    "n_train",
    "history",
    "eval_split",
    "n_test",
    "rank_r",
    "lambda_ridge",
    "kappa_theta",
    "n_params",
    "train_gpu_s",
    "train_wall_s",
    "train_device",
    "train_hash",
    "infer_s_per_snap",
    "infer_device",
    "rel_l2_mean",
    "rel_l2_std",
    "rel_l2_ci95",
    "rel_l2_sample_mean",
    "rel_l2_vs_dftruth_mean",
    "rel_l2_u_mean",
    "rel_l2_v_mean",
    "pod_coef_err_mean",
    "pod_coef_err_modes",
    "spec_err_mean",
    "div_norm_mean",
    "div_truth_mean",
    "wall_res_mean",
    "wall_res_truth_mean",
    "crps_mean",
    "picp50",
    "picp80",
    "picp95",
    "miscal_area",
    "ens_size",
    "sample_steps",
    "guidance",
    "zeta",
    "zeta_phys",
    "eta",
    "notes",
)
"""The column schema, in order. Nothing else is written."""

_INT_COLUMNS: frozenset[str] = frozenset(
    {"leray", "p", "placement_seed", "noise_seed", "dropout_seed", "moving", "train_seed",
     "n_train", "history", "n_test", "n_params", "ens_size", "sample_steps"}
)
_STR_COLUMNS: frozenset[str] = frozenset(
    {"run_id", "timestamp", "code_version", "dataset", "method", "variant_json", "placement",
     "noise_model", "eval_split", "train_device", "train_hash", "infer_device",
     "pod_coef_err_modes", "guidance", "notes"}
)

SORT_KEY: tuple[str, ...] = ("dataset", "method", "p", "placement", "placement_seed",
                             "noise_pct", "noise_seed", "run_id", "leray")

#: Per-snapshot arrays that ``--subset`` can re-average, mapped to their CSV column.
_SUBSET_MEANS: dict[str, str] = {
    "rel_l2_sample": "rel_l2_sample_mean",
    "rel_l2_vs_dftruth": "rel_l2_vs_dftruth_mean",
    "rel_l2_u": "rel_l2_u_mean",
    "rel_l2_v": "rel_l2_v_mean",
    "pod_coef_err": "pod_coef_err_mean",
    "spec_err": "spec_err_mean",
    "div_norm": "div_norm_mean",
    "div_truth": "div_truth_mean",
    "wall_res": "wall_res_mean",
    "wall_res_truth": "wall_res_truth_mean",
    "crps": "crps_mean",
}


# --------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------


def read_rows(rows_dir: Path | str) -> list[dict[str, Any]]:
    """Every result JSON directly inside ``rows_dir``, skipping unreadable files.

    Deliberately not recursive: a sweep with its own ``results_dir`` (S0) keeps its rows in
    a sibling tree and must not appear in the production table.
    """
    rows_dir = Path(rows_dir)
    if not rows_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(rows_dir.glob("*.json")):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("skipping unreadable row %s: %s", path.name, exc)
    return out


def _coerce(record: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for col in CSV_COLUMNS:
        value = record.get(col)
        if col in _STR_COLUMNS:
            row[col] = "" if value is None else str(value)
        elif col in _INT_COLUMNS:
            try:
                row[col] = int(value)
            except (TypeError, ValueError):
                row[col] = -1
        else:
            try:
                row[col] = float(value)
            except (TypeError, ValueError):
                row[col] = float("nan")
    return row


# --------------------------------------------------------------------------------------
# The test_diff subset, table T2)
# --------------------------------------------------------------------------------------


def _subset_positions(run_id: str, wanted: np.ndarray, runs_dir: Path) -> np.ndarray | None:
    npz = runs_dir / run_id / "per_snapshot.npz"
    if not npz.exists():
        return None
    try:
        with np.load(npz) as data:
            idx = np.asarray(data["idx"], dtype=np.int64)
    except (OSError, KeyError, ValueError):
        return None
    pos = np.flatnonzero(np.isin(idx, wanted))
    # Full coverage only: a run that saw part of the matched set is not comparable to one
    # that saw all of it, so it is dropped rather than averaged over the part it has.
    return pos if pos.size == np.unique(wanted).size else None


def _reaggregate(row: dict[str, Any], wanted: np.ndarray, runs_dir: Path) -> dict[str, Any] | None:
    """Recompute a row's aggregates over ``wanted`` snapshot indices, or None if impossible."""
    run_id = str(row["run_id"])
    leray = int(row["leray"])
    npz_path = runs_dir / run_id / "per_snapshot.npz"
    pos = _subset_positions(run_id, wanted, runs_dir)
    if pos is None:
        return None
    out = dict(row)
    with np.load(npz_path) as data:
        base = np.asarray(data[f"rel_l2_leray{leray}"], dtype=np.float64)[pos]
        n = max(base.size, 1)
        out["rel_l2_mean"] = float(np.mean(base))
        out["rel_l2_std"] = float(np.std(base, ddof=1)) if base.size > 1 else 0.0
        out["rel_l2_ci95"] = float(1.96 * out["rel_l2_std"] / np.sqrt(n))
        out["n_test"] = int(base.size)
        for name, col in _SUBSET_MEANS.items():
            key = f"{name}_leray{leray}"
            if key not in data:
                continue
            arr = np.asarray(data[key], dtype=np.float64)[pos]
            out[col] = float(np.nanmean(arr)) if arr.size else float("nan")
        picp_key = f"picp_leray{leray}"
        if picp_key in data:
            cov = np.asarray(data[picp_key], dtype=np.float64)[pos]
            if cov.ndim == 2 and cov.shape[1] >= 3:
                out["picp50"] = float(np.mean(cov[:, 0]))
                out["picp80"] = float(np.mean(cov[:, 1]))
                out["picp95"] = float(np.mean(cov[:, 2]))
    return out


#: Snapshots in the matched comparison: the diffusion headline evaluation set, the first
#: ``n_eval_per_dataset`` snapshots of ``test_diff`` (configs/methods/diffusion.yaml).
HEADLINE_N: dict[str, int] = {"kolm_re40": 32, "piv_tsb": 32, "cyl_re100": 16}


def _common_index(rows: list[dict[str, Any]], dataset: str, subset: str, runs_dir: Path) -> np.ndarray:
    """The fixed matched snapshot set for ``dataset``: the first ``HEADLINE_N`` of ``subset``.

    This used to be the intersection over every run of the dataset. That came out empty as soon
    as validation-split runs existed (zeta selection, sensitivity checks), and shrank to 16 when
    a 16-snapshot ablation existed. A fixed set is also easier to state in a caption: every row
    of the matched table is scored on exactly these snapshots, and a run that does not cover all
    of them is left out rather than averaged over the part it has (``_reaggregate``).
    """
    from src.datasets import load_dataset

    try:
        ds = load_dataset(dataset)
        wanted = np.asarray(ds.splits[subset], dtype=np.int64)
    except Exception as exc:  # noqa: BLE001
        log.warning("cannot read split %s of %s: %s", subset, dataset, exc)
        return np.empty(0, dtype=np.int64)
    n = HEADLINE_N.get(dataset)
    return wanted[:n] if n is not None else np.empty(0, dtype=np.int64)


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------


def collect(
    rows_dir: Path | str = paths.ROWS,
    out_csv: Path | str | None = None,
    subset: str | None = None,
    runs_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Build the results table and (optionally) write it.

    Parameters
    ----------
    rows_dir
        Directory of immutable per-run JSON rows.
    out_csv
        Where to write. ``None`` builds the frame without touching disk.
    runs_dir
        Where the per-run artefacts live. Defaults to ``<rows_dir>/../runs``, which is
        right for both the production tree and a sweep with its own ``results_dir``.
    subset
        ``'test_diff'`` recomputes every aggregate on the snapshot indices shared by all
        runs of a dataset, so the master table compares diffusion against the cheap
        methods on identical snapshots, table T2). Runs with no
        per-snapshot artefact are dropped, with a warning, rather than silently mixed in.
    """
    records = [_coerce(r) for r in read_rows(rows_dir)]
    runs = Path(runs_dir) if runs_dir is not None else Path(rows_dir).parent / "runs"

    if subset:
        kept: list[dict[str, Any]] = []
        for dataset in sorted({r["dataset"] for r in records}):
            wanted = _common_index(records, dataset, subset, runs)
            if wanted.size == 0:
                log.warning("subset %s: no common snapshots for %s, dropping it", subset, dataset)
                continue
            log.info("subset %s: %s has %d common snapshots", subset, dataset, wanted.size)
            for row in records:
                if row["dataset"] != dataset:
                    continue
                new = _reaggregate(row, wanted, runs)
                if new is None:
                    log.debug("subset %s: run %s does not cover the matched set, left out",
                              subset, row["run_id"])
                    continue
                kept.append(new)
        records = kept

    df = pd.DataFrame.from_records(records, columns=list(CSV_COLUMNS))
    if not df.empty:
        df = df.sort_values(list(SORT_KEY), kind="mergesort").reset_index(drop=True)

    if out_csv is not None:
        write_csv(df, Path(out_csv))
    return df


def write_csv(df: pd.DataFrame, out_csv: Path) -> Path:
    """Write ``df`` atomically with a deterministic byte layout."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    # The temporary name carries the pid: two sweeps finishing at the same time both
    # regenerate results.csv, and a shared temporary file would let one truncate the
    # other's half-written table before the rename.
    tmp = out_csv.with_name(f"{out_csv.name}.tmp{os.getpid()}")
    df.to_csv(tmp, index=False, lineterminator="\n", float_format="%.10g", na_rep="")
    tmp.replace(out_csv)
    log.info("wrote %s (%d rows, %d columns)", out_csv, len(df), len(df.columns))
    return out_csv


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.collect_results",
        description="Rebuild results.csv from results/rows/*.json.",
    )
    parser.add_argument("--rows", type=Path, default=paths.ROWS)
    parser.add_argument("--out", type=Path, default=paths.RESULTS / "results.csv")
    parser.add_argument("--runs", type=Path, default=None,
                        help="per-run artefact directory (default: <rows>/../runs)")
    parser.add_argument("--subset", default=None,
                        help="recompute aggregates on a common split, e.g. test_diff")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )
    df = collect(args.rows, args.out, subset=args.subset, runs_dir=args.runs)
    if df.empty:
        log.warning("no result rows found under %s", args.rows)
        return 0
    log.info(
        "%d rows, %d cells, methods: %s",
        len(df), df["run_id"].nunique(), ", ".join(sorted(df["method"].unique())),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
