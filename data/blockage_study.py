"""Domain-width (blockage) study for the cylinder wake at Re = 100.

Measures whether the +5 % Strouhal offset seen in the production cylinder solves
(dx = 1/32, domain half-width 8D, blockage D/(2*8D) = 6.25 %) is explained by
confinement, by actually widening the domain and re-measuring St, rather than
asserting the sign-and-magnitude argument in docs/results.md.

Reuses the production machinery rather than re-implementing anything:

* ``solvers.ns2d_projection.NS2DChannel`` -- the solver itself, untouched.
* ``generate_cylinder.build_solver`` -- builds the exact production solver
  (same body, same inflow kick, same outflow, same u_conv) for an arbitrary
  ``domain`` tuple, so only ``ymin``/``ymax`` change between cases here.
* ``generate_cylinder.retry_io`` / ``generate_cylinder._atomic_savez`` -- the
  same Windows-file-lock-tolerant checkpoint write used by the production
  solves (a four-hour run in this project has already died on a bare
  ``os.replace``; every checkpoint here goes through the same retrying path).
* ``verify_cylinder.force_stats`` -- the same FFT + peak-timing Strouhal
  extraction, the same Cd/Cl amplitude definitions, used by every other
  reported number in this project, so the blockage numbers are comparable to
  the production ones.

Resolution note
----------------
All cases run at dx = 1/16 (half the production dx = 1/32), uniformly, so the
study is affordable on 2 worker threads while the machine is busy with other
work. This means the anchor point computed here (blockage 6.25 %) is NOT the
production St = 0.1745; it is a separate, coarser-grid measurement of the same
configuration (St is grid-dependent, see ``verify_cylinder``'s own
grid-independence check). The study is therefore a controlled measurement of
the TREND of St and Cd with blockage at fixed resolution, not a recomputation
of the production absolute numbers. This is stated plainly in the notes and in
every output.

The 6.25 % point is reused from an already-completed run
(``data/raw/cyl_re100_coarse``, produced by ``generate_cylinder.py`` at the
identical dx, dt, eta and streamwise domain) instead of being re-simulated,
because that run already exists and matches this study's fixed resolution
exactly. The wider cases are freshly solved by this script.

Usage
-----
    python blockage_study.py --stage run
    python blockage_study.py --stage run --cases H16,H32   # only the wide cases
    python blockage_study.py --stage analyze                # refresh the JSON only

Interrupting and re-running with the same arguments resumes every case from its
last checkpoint (``data/raw/blockage_study_re100/<case>/ckpt.npz``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# the repository root (parent of this data/ folder), so `import src.paths` resolves regardless
# of the working directory this script is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# data itself, matching generate_cylinder.py and verify_cylinder.py, so
# `solvers.*`, `generate_cylinder` and `verify_cylinder` import the same way.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import src.paths as paths  # noqa: E402  (HDF5 locking side effect, sys.path setup)
from generate_cylinder import build_solver, retry_io, _atomic_savez  # noqa: E402
from verify_cylinder import force_stats  # noqa: E402

logger = logging.getLogger("blockage_study")

ROOT = paths.ROOT
RAW = paths.RAW
RESULTS = paths.RESULTS

RUN_DIR = RAW / "blockage_study_re100"
OUT_JSON = RESULTS / "blockage_study_re100.json"

# Existing completed run this study reuses as its 6.25 % (production-width)
# point: same dx, dt, eta, domain and body as every case run here.
ANCHOR_CKPT = RAW / "cyl_re100_coarse" / "ckpt.npz"
ANCHOR_META = RAW / "cyl_re100_coarse" / "solve_meta.json"

# name -> half_height (domain is [xmin, xmax] x [-half_height, half_height]);
# blockage = D / (2 * half_height), D = 1.
CASES: List[tuple] = [
    ("H8", 8.0),     # blockage 6.250 %, matches the production domain half-width
    ("H16", 16.0),   # blockage 3.125 %
    ("H32", 32.0),   # blockage 1.5625 %
]
CASE_HALF_HEIGHT = dict(CASES)

# Literature Strouhal window at Re = 100 (verify_cylinder.REFERENCE / docs/results.md).
LIT_ST_RE100 = (0.164, 0.167)
PRODUCTION_ST_RE100 = 0.1745  # dx = 1/32, blockage 6.25 %, from docs/results.md / the
                              # (still-running at the time this study was written)
                              # verification_cyl_re100.json


# --------------------------------------------------------------------------
def build_case_solver(half_height: float, args):
    domain = (args.xmin, args.xmax, -half_height, half_height)
    return build_solver(args.re, args.dx, args.dt, args.eta, args.workers, domain=domain)


def run_case(name: str, half_height: float, args) -> dict:
    """Advance one blockage case to ``args.t_end``, checkpointing as it goes."""
    outdir = RUN_DIR / name
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = outdir / "ckpt.npz"

    s = build_case_solver(half_height, args)
    n_total = int(round(args.t_end / args.dt))
    forces = np.zeros((n_total, 3), dtype=np.float64)

    if ckpt_path.exists() and not args.restart:
        with np.load(ckpt_path, allow_pickle=False) as d:
            state = {k: np.array(d[k]) for k in d.files}
        s.load_state_dict(state)
        nf = int(state["n_forces"])
        forces[:nf] = state["forces"][:nf]
        logger.info("[%s] resumed at step %d (t=%.3f) of %d, grid %d x %d",
                    name, s.nstep, s.t, n_total, s.nx, s.ny)
    else:
        s.set_uniform_flow()
        logger.info("[%s] fresh start, grid %d x %d (blockage %.4f%%), dx %.5g dt %.5g, "
                    "%d steps total", name, s.nx, s.ny, 100.0 / (2.0 * half_height),
                    args.dx, args.dt, n_total)

    if s.nstep >= n_total:
        logger.info("[%s] already complete (%d steps)", name, s.nstep)
        return {"forces": forces[:s.nstep], "nx": s.nx, "ny": s.ny}

    t_wall0 = time.time()
    step0 = s.nstep
    while s.nstep < n_total:
        cd, cl = s.step()
        forces[s.nstep - 1] = (s.t, cd, cl)

        if s.nstep % 50 == 0:
            c = s.cfl()
            spd = s.max_speed()
            if c > 0.9 or spd > 10.0:
                _checkpoint(ckpt_path, s, forces)
                raise RuntimeError(
                    f"[{name}] blow-up at step {s.nstep}: CFL {c:.3f}, max speed {spd:.3f}")

        if s.nstep % args.log_every == 0:
            el = time.time() - t_wall0
            done = s.nstep - step0
            rate = done / max(el, 1e-9)
            eta_s = (n_total - s.nstep) / max(rate, 1e-9)
            logger.info(
                "[%s] step %7d/%d  t %8.2f  %5.1f%%  %.1f min elapsed, %.1f min left"
                "  Cd %.4f Cl %+.4f  CFL %.3f",
                name, s.nstep, n_total, s.t, 100.0 * s.nstep / n_total,
                el / 60.0, eta_s / 60.0, cd, cl, s.cfl())

        if s.nstep % args.ckpt_every == 0:
            _checkpoint(ckpt_path, s, forces)

    _checkpoint(ckpt_path, s, forces)
    logger.info("[%s] finished: %d steps run, %.1f min wall", name, s.nstep - step0,
                (time.time() - t_wall0) / 60.0)
    return {"forces": forces[:s.nstep], "nx": s.nx, "ny": s.ny}


def _checkpoint(ckpt_path: Path, s, forces: np.ndarray) -> None:
    # Same atomic-write-with-retry path as the production solves: an antivirus
    # or indexer holding the freshly written file open surfaces as
    # PermissionError (WinError 5) on os.replace, and a multi-hour run must not
    # die over it.
    _atomic_savez(ckpt_path, n_forces=np.array(s.nstep), forces=forces, **s.state_dict())


def load_anchor() -> dict:
    with np.load(ANCHOR_CKPT, allow_pickle=False) as d:
        nf = int(d["n_forces"])
        forces = np.array(d["forces"][:nf])
    meta = json.loads(ANCHOR_META.read_text())
    return {"forces": forces, "nx": meta["nx"], "ny": meta["ny"],
            "reused_from": str(ANCHOR_CKPT.relative_to(ROOT))}


# --------------------------------------------------------------------------
def analyze_case(name: str, half_height: float, data: dict, args) -> dict:
    forces = data["forces"]
    t, cd, cl = forces[:, 0], forces[:, 1], forces[:, 2]
    window = t <= args.t_end
    stats = force_stats(t[window], cd[window], cl[window], args.t_discard, int(args.re))
    blockage = 1.0 / (2.0 * half_height)
    out = {
        "name": name,
        "half_height": half_height,
        "blockage": blockage,
        "blockage_percent": 100.0 * blockage,
        "grid_ny_nx": [data["ny"], data["nx"]],
        "St": stats["St"],
        "St_fft": stats["St_fft"],
        "St_peak_timing": stats["St_peak_timing"],
        "Cd_mean": stats["Cd_mean"],
        "Cd_amplitude": stats["Cd_amplitude"],
        "Cl_amplitude": stats["Cl_amplitude"],
        "n_shedding_periods": stats["n_shedding_periods"],
        "periodicity_amplitude_spread": stats["periodicity_amplitude_spread"],
        "record_t_start": stats["record_t_start"],
        "record_t_end": stats["record_t_end"],
        "record_length_time_units": stats["record_length_time_units"],
    }
    if "reused_from" in data:
        out["reused_from"] = data["reused_from"]
    return out


def linear_fit(x: np.ndarray, y: np.ndarray) -> dict:
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"slope": float(slope), "intercept_at_zero_blockage": float(intercept),
            "r_squared": r2, "n_points": int(x.size),
            "note": ("R^2 of a two-point line is trivially 1.0 and is not a "
                      "goodness-of-fit statistic until a third point is available")
                     if x.size == 2 else None}


def build_report(cases: List[dict], args) -> dict:
    cases_sorted = sorted(cases, key=lambda c: -c["blockage"])  # widest blockage first
    report: dict = {
        "reynolds": int(args.re),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "resolution_note": (
            "All cases run at dx = 1/16 (half the production dx = 1/32), dt = 0.016, "
            "eta = 1e-3, uniformly across the study, because widening the domain at the "
            "production dx was not affordable on 2 worker threads with the machine busy "
            "(a Re=100 production solve, a GPU diffusion training run, and a CPU sweep "
            "all running concurrently). This study is a controlled measurement of the "
            "TREND of St and Cd with blockage at fixed (coarser) resolution, not a "
            "recomputation of the production absolute numbers: the production St = "
            f"{PRODUCTION_ST_RE100} at dx = 1/32 is confounded with a resolution shift "
            "relative to every point measured here and is quoted only for context."
        ),
        "solver_params": {
            "dx": args.dx, "dt": args.dt, "eta": args.eta,
            "xmin": args.xmin, "xmax": args.xmax,
            "body_radius": 0.5, "body_center": [0.0, 0.0],
            "outflow": "convective", "u_conv": 1.0,
            "inflow_kick": "0.05 sin(pi t / 5) for t < 5, matches generate_cylinder.build_solver",
            "t_discard_transient": args.t_discard,
            "t_end": args.t_end,
            "record_length_time_units": args.t_end - args.t_discard,
            "workers": args.workers,
        },
        "literature_St_re100": list(LIT_ST_RE100),
        "production_St_re100_dx_1_32": PRODUCTION_ST_RE100,
        "cases": cases_sorted,
    }

    if len(cases_sorted) >= 2:
        b = np.array([c["blockage"] for c in cases_sorted])
        st = np.array([c["St"] for c in cases_sorted])
        cd = np.array([c["Cd_mean"] for c in cases_sorted])
        fit_st = linear_fit(b, st)
        fit_cd = linear_fit(b, cd)

        st0 = fit_st["intercept_at_zero_blockage"]
        st_anchor = cases_sorted[0]["St"]  # widest blockage in this study, 6.25 %
        lit_mid = 0.5 * (LIT_ST_RE100[0] + LIT_ST_RE100[1])

        move_measured = st_anchor - st0                       # St units, this study
        move_needed_vs_lit = st_anchor - lit_mid               # St units, to reach literature
        frac_explained = (float(move_measured / move_needed_vs_lit)
                           if move_needed_vs_lit != 0 else float("nan"))
        in_lit_band = LIT_ST_RE100[0] <= st0 <= LIT_ST_RE100[1]

        report["fit"] = {
            "St_vs_blockage": fit_st,
            "Cd_vs_blockage": fit_cd,
            "St_extrapolated_zero_blockage": st0,
            "St_at_widest_case_this_study": st_anchor,
            "blockage_at_widest_case_this_study": cases_sorted[0]["blockage"],
            "St_shift_widest_to_zero_blockage": move_measured,
            "St_shift_widest_to_zero_blockage_percent": 100.0 * move_measured / st_anchor,
            "literature_St_midpoint": lit_mid,
            "extrapolated_St_lands_in_literature_band": bool(in_lit_band),
            "fraction_of_widest_to_literature_gap_explained_by_blockage": frac_explained,
        }

        if in_lit_band:
            conclusion = (
                "Blockage explains the offset: extrapolating the measured St(blockage) "
                f"trend to zero blockage gives St = {st0:.4f}, inside the literature band "
                f"{LIT_ST_RE100}. The reduction from the widest case here "
                f"(St = {st_anchor:.4f} at {cases_sorted[0]['blockage_percent']:.3f}% "
                f"blockage) to zero blockage is {100.0*move_measured/st_anchor:.2f}%."
            )
        elif abs(frac_explained) > 1e-9 and 0.0 < frac_explained < 1.0:
            conclusion = (
                "Blockage explains only PART of the offset. Extrapolating the measured "
                f"St(blockage) trend (fit over {fit_st['n_points']} point(s) at fixed dx = "
                f"1/16) to zero blockage gives St = {st0:.4f}, a shift of only "
                f"{100.0*move_measured/st_anchor:.2f}% from the widest case measured here, "
                f"against a {100.0*move_needed_vs_lit/st_anchor:.2f}% gap to the literature "
                f"midpoint {lit_mid:.4f}. That is roughly {100.0*frac_explained:.0f}% of the "
                "gap accounted for by confinement at this resolution; the remainder is NOT "
                "explained by domain width and needs a separate explanation (grid "
                "resolution is the leading candidate, since every point in this study is "
                "computed at dx = 1/16, coarser than the production dx = 1/32, and "
                "verify_cylinder's own grid-independence check treats a 3% St shift "
                "between those two resolutions as passing)."
            )
        else:
            conclusion = (
                "Blockage does NOT explain the offset: the extrapolated zero-blockage "
                f"St = {st0:.4f} moves {'away from' if frac_explained < 0 else 'negligibly '
                'towards'} the literature band {LIT_ST_RE100} rather than into it. The "
                "high Strouhal number is not, on this evidence, primarily a confinement "
                "effect, and the cause must lie elsewhere (grid resolution is the leading "
                "candidate to check next, given verify_cylinder's grid-independence "
                "criterion only requires a St shift under 3% between dx = 1/16 and dx = "
                "1/32)."
            )
        report["conclusion"] = conclusion

        cd_anchor = cases_sorted[0]["Cd_mean"]
        cd0 = fit_cd["intercept_at_zero_blockage"]
        report["drag_consistency_check"] = {
            "Cd_at_widest_case_this_study": cd_anchor,
            "Cd_extrapolated_zero_blockage": cd0,
            "Cd_shift_widest_to_zero_blockage_percent": (
                100.0 * (cd_anchor - cd0) / cd_anchor if cd_anchor else float("nan")),
            "note": ("Confinement is expected to raise both St and Cd; a nonzero same-sign "
                     "Cd trend with blockage is a consistency check on the whole picture, "
                     "a Cd trend with the wrong sign or negligible magnitude while St moves "
                     "strongly would be suspicious.")
        }
    else:
        report["fit"] = None
        report["conclusion"] = (
            f"Only {len(cases_sorted)} case(s) complete; at least 2 are needed for a trend."
        )

    n_expected = len(CASES)
    report["status"] = ("complete" if len(cases_sorted) == n_expected
                         else f"partial: {len(cases_sorted)} of {n_expected} cases complete")
    return report


def write_report(cases: List[dict], args) -> dict:
    report = build_report(cases, args)
    RESULTS.mkdir(parents=True, exist_ok=True)
    retry_io(lambda: OUT_JSON.write_text(json.dumps(report, indent=2)),
             f"write {OUT_JSON.name}")
    return report


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--re", type=float, default=100.0)
    ap.add_argument("--dx", type=float, default=1.0 / 16.0)
    ap.add_argument("--dt", type=float, default=0.016)
    ap.add_argument("--eta", type=float, default=1e-3)
    ap.add_argument("--xmin", type=float, default=-8.0)
    ap.add_argument("--xmax", type=float, default=24.0)
    ap.add_argument("--t-discard", type=float, default=140.0,
                    help="transient discarded before Strouhal/Cd/Cl analysis")
    ap.add_argument("--t-end", type=float, default=340.0,
                    help="total physical time simulated (record length = t_end - t_discard)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--restart", action="store_true", help="ignore any checkpoint")
    ap.add_argument("--cases", type=str, default="H8,H16,H32",
                    help="comma-separated subset of case names to run/analyze")
    ap.add_argument("--no-anchor-reuse", action="store_true",
                    help="re-simulate H8 instead of reusing cyl_re100_coarse")
    ap.add_argument("--stage", choices=["run", "analyze"], default="run")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")

    wanted = set(args.cases.split(","))
    cases: List[dict] = []
    for name, half_height in CASES:
        if name not in wanted:
            continue
        if name == "H8" and not args.no_anchor_reuse and ANCHOR_CKPT.exists():
            logger.info("[%s] reusing completed run %s (blockage 6.25%%, same dx/dt/eta/"
                        "streamwise domain/body as this study)", name,
                        ANCHOR_CKPT.relative_to(ROOT))
            data = load_anchor()
        elif args.stage == "analyze":
            outdir = RUN_DIR / name
            ckpt_path = outdir / "ckpt.npz"
            if not ckpt_path.exists():
                logger.warning("[%s] no checkpoint yet, skipping in analyze-only stage", name)
                continue
            with np.load(ckpt_path, allow_pickle=False) as d:
                nf = int(d["n_forces"])
                forces = np.array(d["forces"][:nf])
            n_total = int(round(args.t_end / args.dt))
            if nf < n_total:
                logger.warning("[%s] checkpoint has %d/%d steps, not finished yet; "
                               "analyzing on partial data", name, nf, n_total)
            s_shape_ny = int(round(2.0 * half_height / args.dx))
            s_shape_nx = int(round((args.xmax - args.xmin) / args.dx))
            data = {"forces": forces, "nx": s_shape_nx, "ny": s_shape_ny}
        else:
            data = run_case(name, half_height, args)

        stats = analyze_case(name, half_height, data, args)
        cases.append(stats)
        report = write_report(cases, args)
        logger.info("[%s] St=%.4f (fft %.4f) Cd=%.4f Cl_amp=%.4f periods=%d spread=%.2e",
                    name, stats["St"], stats["St_fft"], stats["Cd_mean"],
                    stats["Cl_amplitude"], stats["n_shedding_periods"],
                    stats["periodicity_amplitude_spread"])

    report = write_report(cases, args)
    logger.info("wrote %s ; status = %s", OUT_JSON, report["status"])
    if report.get("conclusion"):
        logger.info("conclusion: %s", report["conclusion"])


if __name__ == "__main__":
    main()
