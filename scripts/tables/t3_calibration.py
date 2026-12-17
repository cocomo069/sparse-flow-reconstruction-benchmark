"""Table T3: calibration of the three methods that carry a predictive distribution.

Methods: diffusion with soft DPS, the deep ensemble of shallow decoders, the analytic
Bayesian linear posterior. Sensor counts p = 8, 32, 128 where a run exists. Columns: CRPS,
coverage of the central Gaussian-fit interval at nominal 50, 80 and 95%, and the
miscalibration area (area between the reliability curve and the diagonal).

CRPS and the three coverages are re-averaged from each run's per-snapshot record over the
**same snapshots for every method of a dataset**, the diffusion evaluation snapshots, so the rows of one dataset are directly comparable. The miscalibration area
cannot be re-averaged (it is computed from a curve pooled over all pixels of a run) and is
the stored value, pooled over each method's own evaluation snapshots; the notes say so.
A cell with no run is printed as n/a and listed on the console, never filled in.

Cell selection is the baseline cell: QR placement (seed 0), 1% Gaussian noise (seed 0), no
dropout, static sensors, full training set, training seed 0, raw output; diffusion at 50
reverse steps, 8 members, default sample seed and the guidance scale selected on validation.

Run with ``python -m scripts.tables.t3_calibration`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

from scripts.figures import fig_common as C
from scripts.figures import style
from scripts.tables.table_io import write_table

NAME = "T3_calibration"
METHODS = ("diff_dps", "sd_ens", "bayes")
P_SHOW = (8, 32, 128)
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")


def _f(v, nd=3) -> str:
    if v is None or v != v:
        return "n/a"
    return f"{v:.{nd}f}"


def _crps(v) -> str:
    if v is None or v != v:
        return "n/a"
    return f"{v:.4f}" if v >= 0.01 else f"{v:.2e}"


def main() -> int:
    df = C.load_df()
    if df.empty:
        print("[SKIP] T3_calibration: results table is empty")
        return 0

    rows: list[list[str]] = []
    n_cells = n_missing = 0
    for dataset in DATASETS:
        ref = C.reference_set(df, dataset)
        for m in METHODS:
            for p in P_SHOW:
                n_cells += 1
                row = C.method_row(df, dataset, m, p, verbose=False)
                if row is None:
                    n_missing += 1
                    print(f"[SKIP] T3: {dataset} {C.short_label(m)} p={p} (no run at this cell)")
                    continue
                crps = C.matched_mean(row, "crps", ref)
                cov = C.matched_picp(row, ref)
                if crps is None or cov is None:
                    n_missing += 1
                    print(f"[SKIP] T3: {dataset} {C.short_label(m)} p={p} (per-snapshot record missing or "
                          "does not cover the matched snapshots)")
                    continue
                n_snap = len(ref) if ref is not None else int(row["n_test"])
                rows.append([
                    C.table_label(dataset),
                    C.short_label(m), str(p), _crps(crps),
                    _f(cov[0]), _f(cov[1]), _f(cov[2]), _f(float(row["miscal_area"])), str(n_snap),
                ])
                print(f"  {dataset:<10s} {C.short_label(m):<16s} p={p:<3d} run {row['run_id']}  CRPS {crps:.5g}  "
                      f"PICP50/80/95 {cov[0]:.3f}/{cov[1]:.3f}/{cov[2]:.3f}  area {float(row['miscal_area']):.4f}  "
                      f"snapshots {n_snap} (row's own n_test {int(row['n_test'])}, stored CRPS {float(row['crps_mean']):.5g}, "
                      f"stored PICP95 {float(row['picp95']):.3f})")

    if not rows:
        print("[SKIP] T3_calibration: no cell had data")
        return 0

    headers = ["Dataset", "Method", "p", "CRPS", "PICP 50%", "PICP 80%", "PICP 95%", "Miscal. area", "Snapshots"]
    caption = (
        "Table T3. Calibration of the predictive distributions at three sensor budgets, QR placement, 1% "
        "Gaussian sensor noise, raw output. CRPS is in the velocity units of each dataset (lower is better). "
        "PICP is the fraction of truth pixels inside the central Gaussian-fit interval of nominal probability "
        "50, 80 and 95% (nominal value is perfect calibration; below it means over-confident). Miscal. area is "
        "the area between the reliability curve and the diagonal (0 is perfect). n/a marks a cell that has not "
        "been run yet."
    )
    notes = (
        "CRPS and PICP are averaged over the same snapshots for every method of a dataset: the diffusion "
        "evaluation snapshots (32 on the PIV bubble and Kolmogorov flow, 16 on the Re = 100 cylinder wake; the "
        "Re = 200 wake has no diffusion run, so its Bayesian rows use the full test split of 540 snapshots). The "
        "Snapshots column gives the count. Miscal. area is the stored value, computed from a reliability curve "
        "pooled over each method's own evaluation snapshots (diffusion: the same prefix; Bayesian linear and "
        "deep ensemble: the full test split), so it is not matched to the other columns. Intervals are Gaussian "
        "fits: mean plus or minus a Gaussian quantile times the standard deviation of the members (diffusion: 8 "
        "samples, deep ensemble: 10 members) or the analytic posterior standard deviation (Bayesian linear). "
        "The ensemble CRPS uses the energy form with a pair term normalised by twice the squared ensemble size, which is slightly optimistic for a "
        "finite ensemble; the Bayesian CRPS is the exact Gaussian closed form, so CRPS differences of a few "
        "percent between an ensemble and the posterior should not be read as a ranking. CRPS is not comparable "
        "between datasets (different velocity units). Diffusion rows use soft DPS at 50 reverse steps with the "
        "guidance scale chosen on the validation split, and the default sample seed; the deep ensemble exists "
        "only for the cells listed. Deterministic methods are not in this table: they have no predictive "
        "distribution and their CRPS reduces to the mean absolute error."
    )
    written = write_table(NAME, headers, rows, caption, notes, col_align="llrrrrrrr")
    for pth in written:
        print(f"[OK]   wrote {pth}")
    print(f"T3: {len(rows)} populated rows of {n_cells} cells ({n_missing} missing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
