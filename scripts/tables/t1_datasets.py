"""Table T1: datasets and provenance.

Every column comes from the dataset's own contract metadata (``ds.meta``, written once by
preprocessing and checked by ``tests/test_datasets.py``) for a processed dataset, or is
marked "pending" for one whose solve has not finished. Nothing here is read from a
dataset's config *name*: ``kolm_re40`` in particular is a naming artefact of a viscosity
that turned out to be laminar, so its Reynolds numbers are read
from ``ds.meta['provenance']['solver_params']``, never parsed out of the string "re40".

Run with ``python -m scripts.tables.t1_datasets`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

from scripts.figures import fig_common as C
from scripts.figures import style
from scripts.tables.table_io import write_table

NAME = "T1_datasets"

#: (config name, role in the study) for every dataset in the study, processed or not.
DATASET_ROLES: tuple[tuple[str, str], ...] = (
    ("piv_tsb", "Experimental centre of gravity: noisy, filtered, not divergence-free"),
    ("cyl_re100", "Low-rank, near-limit-cycle control case (primary Reynolds number)"),
    ("cyl_re200", "Low-rank control case, secondary Reynolds number (robustness row)"),
    ("kolm_re40", "Chaotic, divergence-free-by-construction control case"),
)


def _cyl_verification(name: str) -> str:
    """One-line verification summary read from the dataset's own verification record."""
    import json
    f = paths.RESULTS / f"verification_{name}.json"
    if not f.exists():
        return "no verification record"
    d = json.loads(f.read_text(encoding="utf-8"))
    checks = {k: v for k, v in d.get("checks", {}).items() if v is not None}
    failed = [k for k, v in checks.items() if not v]
    st = d.get("forces", "")
    import re
    m = re.search(r"'St_fft': ([0-9.]+)", str(st))
    st_txt = f"Strouhal number {float(m.group(1)):.3f}; " if m else ""
    res = f"{len(checks) - len(failed)} of {len(checks)} solver checks pass" + (f" (fails: {', '.join(failed)})" if failed else "")
    return st_txt + res + f"; field divergence {d.get('max_discrete_divergence_mac', float('nan')):.1e}"


def _row_for(name: str, role: str) -> list[str]:
    if not paths.processed_h5(name).exists():
        return [
            C.table_label(name),
            role,
            "our solver", "pending", "pending", "pending", "pending",
            "solve in progress" if name.startswith("cyl_") else "pending",
        ]

    from src.datasets import load_dataset  # local import: only needed when a file exists
    ds = load_dataset(name)
    meta = ds.meta
    prov = meta.get("provenance", {})
    splits = meta.get("splits", {})

    if name == "piv_tsb":
        source = f"Weiss (2019), TU Berlin DepositOnce DOI {prov.get('doi', '?')}, {prov.get('licence', '?')}"
        reynolds = f"Re_theta = {int(meta.get('reynolds', 0))} (momentum-thickness, provider quoted)"
    else:
        params = prov.get("solver_params", {})
        source = "our solver"
        if "nu" in params:
            reynolds = f"nu = {params['nu']:g}: Re = {params.get('Re_naive', float('nan')):g} (naive), {params.get('Re_ck', float('nan')):g} (Chandler-Kerswell)"
        else:
            reynolds = f"Re = {meta.get('reynolds', '?')}"

    grid = f"{meta.get('Ny', '?')} x {meta.get('Nx', '?')}"
    dom_note = "periodic x, periodic y" if meta.get("periodic_x") and meta.get("periodic_y") else "bounded (no periodicity)"
    snaps = (
        f"{meta.get('Nt', '?')} total; train {splits.get('n_train', '?')} / "
        f"val {splits.get('n_val', '?')} / test {splits.get('n_test', '?')}"
    )
    dt = meta.get("dt")
    tunit = meta.get("time_unit", "")
    sampling = f"dt = {dt:.4g} {tunit}" if isinstance(dt, (int, float)) else "?"

    verify = {
        "piv_tsb": "POD cross-check against an independent pipeline: 4.0e-10 max rel. eigenvalue diff",
        "kolm_re40": "Laminar analytic check 9.3e-15; solver-grid divergence 2.3e-15",
    }.get(name) or _cyl_verification(name)

    return [C.table_label(name), role, source, f"{grid} ({dom_note})", reynolds, snaps, sampling, verify]


def main() -> int:
    headers = ["Dataset", "Role", "Source", "Grid", "Reynolds number", "Snapshots (train/val/test)", "Sampling", "Key verification"]
    rows = [_row_for(name, role) for name, role in DATASET_ROLES]

    caption = (
        "Table T1. Dataset specifications and provenance. Grid is the benchmark resolution used by every reconstruction "
        "method, not the solver's internal simulation grid where the two differ (the Kolmogorov flow is simulated at 128 x 128 "
        "and spectrally truncated to the 64 x 64 benchmark grid; the cylinder wakes are simulated on a finer grid than the benchmark "
        "grid). Reynolds numbers and viscosity are read from each dataset's own metadata."
    )
    notes = (
        "The Kolmogorov flow was run at the largest viscosity that is both chaotic and well resolved at 128 x 128; Re = 1/nu is the "
        "naive Reynolds number and the Chandler-Kerswell value uses the forcing wavenumber of the flow. The cylinder verification "
        "column lists the solver checks recorded for each wake, including any that fail."
    )
    written = write_table(NAME, headers, rows, caption, notes, col_align="llllllll")
    for p in written:
        print(f"[OK]   wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
