"""Table T4: physics-consistency metrics.

Two parts, both sourced only from the dataset validation records and the results rows, never
invented:

1. Dataset-level physics verification: the checks that establish a dataset's fluctuation
   field is what it claims to be (divergence-free or not, chaotic or not, energy-balanced,
   well resolved), read from ``piv_physics_validation.json``, ``kolmogorov_validation.json``
   and ``tsb_pod_verification.json``. Verdicts are computed from the recorded values and
   thresholds; nothing is hard-coded as a pass or a fail.
2. Per-method reconstruction physics at the baseline cell (p = 32, QR placement, 1% Gaussian
   noise, static sensors, full training set): divergence norm, spectrum error and relative L2,
   raw output against Leray-projected output, re-averaged over the matched snapshot set
   (``fig_common.leray_table``), the same function Figure 6 uses, so the table and the figure
   cannot disagree.

Rewritten: the earlier version averaged every cell run for a (dataset, method), carried a
stale-record warning about the Kolmogorov chaos check (the record was regenerated after the
Reynolds-number correction and passes), and quoted internal file and section names.

Run with ``python -m scripts.tables.t4_physics_consistency`` from the repository root.
"""


from __future__ import annotations

import src.paths as paths  # noqa: F401

from scripts.figures import fig_common as C
from scripts.figures import style
from scripts.figures.data_io import (
    kolmogorov_validation,
    piv_physics_validation,
    tsb_pod_verification,
    truth_divergence_reference,
)
from scripts.tables.table_io import write_table
from src.registry import spec

NAME = "T4_physics_consistency"


def _verdict(passed: bool | None) -> str:
    if passed is None:
        return "n/a"
    return "pass" if passed else "FAIL"


def _dataset_checks() -> list[list[str]]:
    rows: list[list[str]] = []

    # --- piv_tsb ---------------------------------------------------------------------
    truth_div = truth_divergence_reference("piv_tsb")
    rows.append([
        "PIV separation bubble", "truth is not divergence-free (expected)",
        f"{truth_div:.3f}" if truth_div is not None else "n/a",
        "n/a (informational: planar PIV of a three-dimensional flow)", "as expected",
    ])
    pod_check = tsb_pod_verification()
    if pod_check:
        rows.append([
            "PIV separation bubble", "POD cross-check vs. independent pipeline",
            f"{pod_check.get('crosscheck_max_rel_diff', float('nan')):.2e} max rel. eigenvalue diff",
            "< 1e-6", "pass" if pod_check.get("crosscheck_max_rel_diff", 1.0) < 1e-6 else "FAIL",
        ])
    piv_phys = piv_physics_validation()
    if piv_phys:
        verdict = piv_phys.get("verdict", {})
        rows.append([
            "PIV separation bubble", "breathing mode recovered (about 1.2 Hz literature)",
            f"modes {piv_phys.get('breathing_modes_found', [])}", "at least one mode in 0.5-3.0 Hz",
            _verdict(verdict.get("breathing_recovered")),
        ])
        rows.append([
            "PIV separation bubble", "shear-layer shedding recovered (39-58 Hz literature)",
            f"modes {piv_phys.get('shedding_modes_found', [])}, mean {piv_phys.get('shedding_mean_hz', float('nan')):.1f} Hz",
            "at least one mode in 30-70 Hz", _verdict(verdict.get("shedding_recovered")),
        ])

    # --- kolm_re40 ---------------------------------------------------------------------
    kolm = kolmogorov_validation()
    if kolm:
        lam = kolm.get("laminar_fixed_point", {})
        rows.append([
            C.table_label("kolm_re40"), "laminar analytic solution (nonlinear term off)",
            f"{lam.get('max_abs_diff', float('nan')):.2e} max abs error", f"< {lam.get('threshold', float('nan')):.0e}",
            _verdict(lam.get("pass")),
        ])
        div = kolm.get("divergence", {})
        rows.append([
            C.table_label("kolm_re40"), "divergence, solver grid",
            f"{div.get('mean', float('nan')):.2e} mean over {div.get('n_snapshots', '?')} snapshots",
            f"< {div.get('threshold', float('nan')):.0e}", _verdict(div.get("pass")),
        ])
        eb = kolm.get("energy_balance", {})
        rows.append([
            C.table_label("kolm_re40"), "forcing/dissipation energy balance",
            f"{eb.get('rel_imbalance', float('nan')):.4f} relative imbalance", f"< {eb.get('threshold', float('nan')):.0e}",
            _verdict(eb.get("pass")),
        ])
        sr = kolm.get("spectral_resolution", {})
        rows.append([
            C.table_label("kolm_re40"), "spectral resolution at dealiasing cutoff",
            f"{sr.get('drop_decades', float('nan')):.1f} decades of energy drop", "4 to 5 decades required",
            "pass" if sr.get("drop_decades", 0) >= 4 else "FAIL",
        ])
        chaos = kolm.get("chaos", {})
        rows.append([
            C.table_label("kolm_re40"), "chaos: growth of a 1e-8 perturbation",
            f"{chaos.get('final_rel_dist', float('nan')):.3f} final relative separation",
            f"> {chaos.get('threshold', float('nan')):.2g}",
            _verdict(chaos.get("pass")),
        ])

    return rows


DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")


def _method_physics_rows(df, dataset: str):
    tab = C.leray_table(df, dataset, 32)
    rows = []
    for _, r in tab.iterrows():
        rows.append([
            C.table_label(dataset), C.short_label(r["method"]),
            f"{r['div_raw']:.3g} -> {r['div_proj']:.3g}",
            f"{r['spec_raw']:.3g} -> {r['spec_proj']:.3g}",
            f"{r['rel_raw']:.4f} -> {r['rel_proj']:.4f}" if r["rel_raw"] < 0.01 else f"{r['rel_raw']:.3f} -> {r['rel_proj']:.3f}",
        ])
    return rows, tab


def main() -> int:
    dataset_rows = _dataset_checks()
    if not dataset_rows:
        print("[SKIP] T4_physics_consistency: no validation record found")
        return 0

    headers_a = ["Dataset", "Check", "Measured", "Reference / threshold", "Verdict"]
    caption_a = "Table T4a. Dataset-level physics verification, read from the recorded validation results of each dataset."
    fails = [r for r in dataset_rows if r[-1] == "FAIL"]
    notes_a = (
        "Verdicts are computed from the recorded value and threshold of each check. "
        + (f"{len(fails)} check(s) fail: " + "; ".join(f"{r[0]}, {r[1]}" for r in fails) + "." if fails else "Every check with a threshold passes.")
        + " The PIV truth is expected to carry divergence (planar PIV cannot see the out-of-plane strain), so that row is informational."
    )
    written = write_table(NAME + "a_dataset_checks", headers_a, dataset_rows, caption_a, notes_a, col_align="llllc")
    for p in written:
        print(f"[OK]   wrote {p}")

    df = C.load_df()
    method_rows: list[list[str]] = []
    worse: dict[str, list[str]] = {}
    truth: dict[str, float] = {}
    proj_max: dict[str, float] = {}
    for dataset in DATASETS:
        rows, tab = _method_physics_rows(df, dataset)
        if tab.empty:
            continue
        method_rows.extend(rows)
        t = tab[tab["method"] != "mean"]
        worse[dataset] = [C.short_label(m) for m, a, b in zip(t["method"], t["rel_raw"], t["rel_proj"]) if b > a * (1 + 1e-4)]
        truth[dataset] = float(tab.loc[tab["method"] == "mean", "div_truth_raw"].iloc[0])
        proj_max[dataset] = float(tab["div_proj"].max())
        print(f"  {dataset}: truth divergence {truth[dataset]:.4g}; methods whose error rose under projection: {worse[dataset]}")

    if method_rows:
        headers_b = ["Dataset", "Method", "Divergence (raw -> Leray)", "Spectrum error (raw -> Leray)", "Relative L2 (raw -> Leray)"]
        caption_b = (
            "Table T4b. Per-method reconstruction physics at p = 32 sensors (QR-pivot placement, 1% Gaussian sensor noise, static "
            "sensors, full training set), raw output against output after Leray projection onto divergence-free fields. Every entry "
            "is one run of the baseline cell re-averaged over the snapshots used for diffusion (the first 32 test snapshots on the PIV "
            "bubble and the Kolmogorov flow, the first 16 on the cylinder wake at Re = 100, each method's full test split at Re = 200); "
            "the numbers are identical to Figure 6. Divergence is normalised; spectrum error is the stored spectrum-error metric."
        )
        notes_b = (
            "Divergence of the truth on the same snapshots: "
            + ", ".join(f"{C.plain_label(d)} {truth[d]:.3g}" for d in truth)
            + ". Methods whose relative L2 error rose under projection: "
            + "; ".join(f"{C.plain_label(d)}: {', '.join(worse[d]) if worse[d] else 'none'}" for d in worse)
            + ". Projection is an orthogonal projection onto the divergence-free subspace, so it can only help an estimate whose truth is "
            "divergence-free; on the PIV bubble the truth is not, and the error of most methods rises."
        )
        written_b = write_table(NAME + "b_method_physics", headers_b, method_rows, caption_b, notes_b, col_align="lllll")
        for p in written_b:
            print(f"[OK]   wrote {p}")
    else:
        print("[SKIP] T4_physics_consistency (per-method part): no Leray on/off pair in the results")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
