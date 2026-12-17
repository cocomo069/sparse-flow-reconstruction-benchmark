"""Table T2: master results at three sensor budgets.

Relative L2 error of the velocity fluctuation field at p = 8, 32, 128 for every method that
has a baseline-cell run (QR placement, placement seed 0, 1% Gaussian noise, noise seed 0,
static sensors, no dropout, full training set, training seed 0, raw output), with every
method **re-scored on the same snapshots**: the matched-snapshot table
``results/results_test_diff.csv`` (the first 32 ``test_diff`` snapshots on the PIV bubble
and the Kolmogorov flow, the first 16 on the cylinder at Re = 100). Re = 200 has no diffusion
run and is absent from that table, so its rows come from the full-test-split results frame
(each method's own full test mean) and the table says so.

Rewritten: the earlier version averaged every row at a noiseless, QR cell (all variants, all
seeds, diffusion not selected) and never used the matched snapshots. Rows are now picked with
the shared selection layer (``fig_common``: pinned variants, the validation-selected diffusion
row), and every matched cell is cross-checked against the same quantity recomputed from the
per-snapshot record (``fig_common.matched_rel``); the script stops if any cell differs by
more than 5e-4.

Run with ``python -m scripts.tables.t2_master_results`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

from scripts.figures import fig_common as C
from scripts.figures import style
from scripts.tables.table_io import write_table
from src.registry import spec

NAME = "T2_master_results"
P_BUDGETS: tuple[int, ...] = (8, 32, 128)
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
METHODS = ("mean", "voronoi", "gpod", "bayes", "sd", "sd_ens", "deeponet", "fno", "fno_spec", "diff_dps")
TOL = 5e-4


def _fmt(v) -> str:
    if v is None or v != v:
        return "n/a"
    v = float(v)
    return f"{v:.4f}" if v < 0.01 else f"{v:.3f}"


def main() -> int:
    df = C.load_df()
    mdf = C.matched_df()
    if df.empty or mdf.empty:
        print("[SKIP] T2: results table is empty")
        return 0

    rows: list[list[str]] = []
    worst = 0.0
    n_checked = 0
    printed: dict[str, dict[str, list[str]]] = {}
    for dataset in DATASETS:
        in_matched = dataset in set(mdf["dataset"].unique())
        src_df = mdf if in_matched else df
        printed[dataset] = {}
        for m in METHODS:
            cells = []
            for p in P_BUDGETS:
                row = C.method_row(src_df, dataset, m, p, verbose=False)
                if row is None:
                    cells.append(None)
                    continue
                v = float(row["rel_l2_mean"])
                # cross-check against the per-snapshot record of the same (full-frame) run
                full_row = C.method_row(df, dataset, m, p, verbose=False)
                v2 = C.matched_rel(df, full_row, dataset)
                if v2 is None:
                    raise AssertionError(f"{dataset}/{m}/p={p}: per-snapshot record missing, cannot cross-check")
                worst = max(worst, abs(v - v2))
                n_checked += 1
                if abs(v - v2) > TOL:
                    raise AssertionError(f"{dataset}/{m}/p={p}: matched table {v:.5f} vs per-snapshot {v2:.5f}")
                cells.append(v)
            if all(c is None for c in cells):
                continue
            sp = spec(m)
            rows.append([C.table_label(dataset), sp.label, sp.family, *[_fmt(c) for c in cells]])
            printed[dataset][m] = [_fmt(c) for c in cells]
    print(f"[CHECK] {n_checked} cells: matched table against per-snapshot recomputation, worst difference {worst:.2e}")

    print("\nMatched rel L2 at p = 32 (columns: p = 8, 32, 128):")
    for dataset in DATASETS:
        print(f"  {dataset}")
        for m, cells in printed[dataset].items():
            print(f"    {m:<10s} {cells}")

    # sampler seed spread at p = 32 for the note
    seed_txt = []
    for dataset in DATASETS:
        if dataset not in set(mdf["dataset"].unique()):
            continue
        vals = []
        for ss in (None, 1, 2):
            r = C.diffusion_row(mdf, dataset, 32, sample_seed=ss, verbose=False)
            if r is not None:
                vals.append(float(r["rel_l2_mean"]))
        if len(vals) == 3:
            seed_txt.append(f"{C.plain_label(dataset)} {vals[0]:.3f} (seed 0), {vals[1]:.3f} (seed 1), {vals[2]:.3f} (seed 2)")
    print("  diffusion sampler-seed spread at p = 32:", "; ".join(seed_txt))

    n_snap = {d: int(mdf.loc[mdf["dataset"] == d, "n_test"].iloc[0]) for d in DATASETS if d in set(mdf["dataset"].unique())}
    n_re200 = int(df.loc[(df["dataset"] == "cyl_re200") & (df["method"] == "bayes") & (df["eval_split"] == "test"), "n_test"].iloc[0])
    zeta = C.selected_zeta()
    headers = ["Dataset", "Method", "Family", *[f"p = {p}" for p in P_BUDGETS]]
    caption = (
        "Table T2. Master results: relative L2 error of the velocity fluctuation field at three sensor budgets "
        f"({C.BASELINE_TEXT}; no dropout, full training set). Every method is re-scored on the same snapshots: the first "
        f"{n_snap.get('piv_tsb', 32)} test snapshots used for diffusion on the PIV bubble and the Kolmogorov flow and the first "
        f"{n_snap.get('cyl_re100', 16)} on the cylinder wake at Re = 100. The wake at Re = 200 has no diffusion run, so its rows are each "
        f"method's mean over the full test split of {n_re200} snapshots. n/a marks a cell that has not been run, never a zero or an "
        "interpolated value. Diffusion is the soft-DPS sampler with 50 reverse steps, 8 posterior samples, sampler seed 0 and the "
        "guidance scale chosen on the validation split; its entry is the error of the ensemble mean. Each entry is a single "
        "training run, so no spread is shown."
    )
    notes = (
        "Guidance scale used for diffusion: "
        + ", ".join(f"{C.plain_label(d)} {zeta[d]:g}" for d in DATASETS if d in zeta)
        + ". Sampler-seed spread of the diffusion error at p = 32 (ensemble mean, three independent samplers): "
        + "; ".join(seed_txt) + ". The mean-field control has error 1 by construction. "
        "The shallow decoder, the deep ensemble and the specialist FNO were run at a subset of the three budgets. "
        f"Every cell was checked against an independent recomputation from the per-snapshot record (largest difference {worst:.1e})."
    )
    written = write_table(NAME, headers, rows, caption, notes, col_align="llllll")
    for p in written:
        print(f"[OK]   wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
