"""
Kolmogorov flow (Dataset C, kolm_re40) generation driver.

Pipeline
--------
1. Spin up kolmogorov_spectral.KolmogorovSolver (RK4 pseudo-spectral, 128x128,
   2/3 dealiasing) from a fixed-seed (seed 0) laminar-plus-noise initial
   condition until the kinetic-energy time series is judged statistically
   stationary (checked against the actual measured series, not assumed).
   That transient is discarded.
2. Record 4000 snapshots at a fixed interval (roughly 1/20 to 1/40 of the
   measured eddy turnover time), spectrally truncating each one from the
   128x128 simulation grid to the 64x64 benchmark grid through the
   streamfunction (exact divergence-free projection).
3. Run the verification suite (divergence, laminar fixed point, energy
   balance, spectral resolution, chaos, truncation) and write the measured
   numbers into a JSON report.
4. Save the raw dataset (u, v in (t, y, x) order, plus x, y, dt_snapshot, nu,
   Re, forcing_n) to data/raw/kolmogorov_re40_raw.npz.
5. If data/preprocess_common.py::write_dataset exists, call it to
   also emit the contract HDF5. If it does not exist yet this stage is
   skipped with a clear message: the simulation does not wait on it.

Usage
-----
    python generate_kolmogorov.py --validate
        Cheap pilot: short spin-up scan, all 6 verification checks on a
        short/low-cost configuration, no production data written. Run this
        first and read the printed numbers before launching production.

    python generate_kolmogorov.py --production
        Full run: spin-up (auto-detected), 4000 snapshots, checkpointed.
        Safe to Ctrl-C; rerun with the same command (or --resume, which is
        the default behaviour when a checkpoint is found) to continue.

    python generate_kolmogorov.py --production --contract
        After production data exists, (re)attempt the write_dataset stage
        only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "solvers"))
from kolmogorov_spectral import (  # noqa: E402
    KolmogorovSolver,
    truncate_velocity_via_streamfunction,
    energy_spectrum_from_velocity,
)

ROOT = HERE.parent  # data -> repository root
RAW_DIR = ROOT / "data" / "raw"
CKPT_DIR = RAW_DIR / "kolm_ckpt"
DOCS_DIR = ROOT / "docs"
RESULTS_DIR = ROOT / "results"
PROCESSED_DIR = ROOT / "data" / "processed"

# ---- fixed physical / numerical parameters -------------------
N_SIM = 128
M_BENCH = 64
N_FORCING = 4
DT = 0.004
N_SNAPSHOTS = 4000
IC_SEED = 0
CKPT_EVERY_SNAPS = 200
MAX_SPINUP_SCAN_TIME = 600.0  # generous upper bound while scanning for stationarity

# nu is the actual PDE parameter (see kolmogorov_spectral.py module docstring for why:
# the naive Re=1/nu and the Chandler-Kerswell Re=n**-1.5/nu conventions differ by n**1.5=8
# at n=4, and a first version of this script used the wrong one and produced a laminar,
# non-chaotic run). NU_PRODUCTION is the value chosen by the empirical viscosity sweep in
# run_viscosity_sweep() / --sweep-nu (see docs/solver_kolmogorov_notes.md for the table):
# nu = 0.025 (Re_ck=5) was conclusively laminar (chaos test decayed to 1e-10); nu = 0.01
# (Re_naive=100, Re_ck=25) is unambiguously chaotic (chaos test separated to 0.55) and still
# comfortably resolved (10.3 decades of spectral drop at the cutoff); nu = 0.005 diverged to
# NaN at dt = 0.004 (numerically unstable at this timestep once the flow intensifies), so it
# was never a viable alternative. nu = 0.01 is used for production.
NU_PRODUCTION = 0.01  # Re_naive = 100, Re_ck = 12.5

# Eddy turnover time at nu = 0.01, measured from the sweep: tau_eddy = (2*pi/n)/u_rms with
# u_rms = sqrt(2*E_mean) = sqrt(2*1.9144) = 1.957 -> tau_eddy = 0.803. dt_snapshot = 0.028
# (7 solver steps) gives dt_snapshot/tau_eddy = 0.0349, inside the target 1/40 to 1/20
# (0.025 to 0.05) band; the initial flat "dt_snapshot = 0.2" was set for the (wrong) Re=40
# case and is far too coarse at the viscosity actually used (0.2/0.803 = 1/4).
DT_SNAPSHOT = 0.028
STEPS_PER_SNAPSHOT = int(round(DT_SNAPSHOT / DT))
assert abs(STEPS_PER_SNAPSHOT * DT - DT_SNAPSHOT) < 1e-12


def _log(msg):
    print(msg, flush=True)


def _safe_replace(src, dst, retries=8, base_delay=0.25):
    """os.replace with retry-with-backoff.

    On Windows, antivirus (or a search indexer) can transiently hold a just-written
    file open, which turns a routine checkpoint rename into a PermissionError
    ([WinError 5]) that would otherwise kill a multi-hour run. Retries with
    exponential backoff (0.25s, 0.5s, 1s, ... capped) before giving up.
    """
    last_exc = None
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except (PermissionError, OSError) as exc:
            last_exc = exc
            delay = min(base_delay * (2 ** attempt), 8.0)
            _log("[checkpoint][warning] os.replace(%s, %s) failed (%r), retrying in %.2fs "
                 "(attempt %d/%d) ..." % (src, dst, exc, delay, attempt + 1, retries))
            time.sleep(delay)
    raise last_exc


def make_solver(nu=NU_PRODUCTION, nonlinear=True):
    return KolmogorovSolver(N=N_SIM, nu=nu, n_forcing=N_FORCING, dt=DT, nonlinear=nonlinear)


# --------------------------------------------------------------------------
# Spin-up / stationarity detection
# --------------------------------------------------------------------------
def find_spinup_cutoff(t_arr, E_arr, block_time=20.0, tol=0.08):
    """Return the sample index marking the start of the stationary regime.

    Splits the series into blocks of `block_time` time units, and scans
    backward from the last block to find the earliest block whose mean is
    within `tol` relative of the mean of every block after it (i.e. the
    longest contiguous run of mutually-consistent block means ending at the
    present). Returns None if there is not yet enough history (fewer than 2
    full blocks).
    """
    dt_snap = float(t_arr[1] - t_arr[0])
    block_n = max(1, int(round(block_time / dt_snap)))
    nblocks = len(E_arr) // block_n
    if nblocks < 2:
        return None
    block_means = np.array([E_arr[i * block_n:(i + 1) * block_n].mean() for i in range(nblocks)])
    ref = block_means[-1]
    ok = np.abs(block_means - ref) < tol * abs(ref)
    idx = nblocks - 1
    while idx - 1 >= 0 and ok[idx - 1]:
        idx -= 1
    # require the run to be at least 2 blocks long to call it "flattened"
    if nblocks - idx < 2:
        return None
    return idx * block_n


def scan_for_stationarity(solver, max_time=MAX_SPINUP_SCAN_TIME, block_time=20.0, tol=0.08,
                           on_progress=None):
    """Advance `solver` recording KE every DT_SNAPSHOT, stop as soon as
    find_spinup_cutoff reports a cutoff, or at max_time. Returns
    (t_arr, E_arr, cutoff_index_or_None).
    """
    t_hist, e_hist = [], []
    n_steps_total = int(round(max_time / DT))
    n_snaps = n_steps_total // STEPS_PER_SNAPSHOT
    cutoff = None
    for i in range(n_snaps):
        solver.advance(STEPS_PER_SNAPSHOT)
        t_hist.append(solver.t)
        e_hist.append(solver.kinetic_energy())
        if on_progress is not None and (i + 1) % 25 == 0:
            on_progress(i + 1, n_snaps, solver)
        if (i + 1) % 10 == 0 and (i + 1) * STEPS_PER_SNAPSHOT >= int(round(3 * block_time / DT)):
            c = find_spinup_cutoff(np.asarray(t_hist), np.asarray(e_hist), block_time, tol)
            if c is not None:
                cutoff = c
                break
    return np.asarray(t_hist), np.asarray(e_hist), cutoff


def eddy_turnover_time(u_rms, n_forcing=N_FORCING):
    """Large-eddy turnover time based on the forcing wavelength 2*pi/n."""
    if u_rms <= 0:
        return float("inf")
    return (2.0 * np.pi / n_forcing) / u_rms


# --------------------------------------------------------------------------
# Verification checks
# --------------------------------------------------------------------------
def check_laminar_fixed_point(t_final=10.0, nu_lam=0.1):
    """nu_lam=0.1 (Re_naive=10) is comfortably linearly stable; this check is a pure
    numerics check (forcing/viscosity/time-stepping mutual consistency), independent
    of which Re convention the production run ends up using."""
    s = make_solver(nu=nu_lam, nonlinear=True)
    s.set_laminar()
    om0 = s.vorticity().copy()
    nsteps = int(round(t_final / DT))
    s.advance(nsteps)
    om1 = s.vorticity()
    max_abs = float(np.max(np.abs(om1 - om0)))
    return {"nu_lam": nu_lam, "re_naive_lam": 1.0 / nu_lam, "t_final": t_final,
            "max_abs_diff": max_abs, "threshold": 1e-8, "pass": bool(max_abs < 1e-8)}


def check_divergence(solver, n_snapshots=20, steps_between=STEPS_PER_SNAPSHOT):
    ratios = []
    for _ in range(n_snapshots):
        solver.advance(steps_between)
        u, v = solver.velocity()
        ratios.append(solver.divergence_ratio(u, v))
    ratios = np.asarray(ratios)
    return {"n_snapshots": n_snapshots, "max": float(ratios.max()), "mean": float(ratios.mean()),
            "threshold": 1e-13, "pass": bool(ratios.max() < 1e-13)}


def check_energy_balance(solver, n_snapshots=200, steps_between=STEPS_PER_SNAPSHOT):
    inputs, diss, energies, times = [], [], [], []
    for _ in range(n_snapshots):
        solver.advance(steps_between)
        inputs.append(solver.energy_input())
        diss.append(solver.dissipation())
        energies.append(solver.kinetic_energy())
        times.append(solver.t)
    inputs = np.asarray(inputs)
    diss = np.asarray(diss)
    energies = np.asarray(energies)
    times = np.asarray(times)
    mean_input = float(inputs.mean())
    mean_diss = float(diss.mean())
    total_t = times[-1] - times[0]
    dEdt_mean = float((energies[-1] - energies[0]) / total_t) if total_t > 0 else 0.0
    residual = dEdt_mean - (mean_input - mean_diss)
    rel_imbalance = abs(residual) / abs(mean_input) if mean_input != 0 else float("inf")
    return {
        "n_snapshots": n_snapshots, "mean_input": mean_input, "mean_dissipation": mean_diss,
        "dEdt_mean": dEdt_mean, "residual": float(residual), "rel_imbalance": float(rel_imbalance),
        "threshold": 0.01, "pass": bool(rel_imbalance < 0.01),
    }


def check_chaos(base_w_hat, nu=NU_PRODUCTION, t_final=100.0, perturb_eps=1e-8):
    s1 = make_solver(nu=nu, nonlinear=True)
    s1.set_state_hat(base_w_hat, t=0.0)
    s2 = make_solver(nu=nu, nonlinear=True)
    w2 = base_w_hat.copy()
    w2[1, 1] = w2[1, 1] + perturb_eps
    s2.set_state_hat(w2, t=0.0)
    d0 = float(np.linalg.norm(s1.w_hat - s2.w_hat))
    nsteps = int(round(t_final / DT))
    s1.advance(nsteps)
    s2.advance(nsteps)
    dist = float(np.linalg.norm(s1.w_hat - s2.w_hat))
    norm1 = float(np.linalg.norm(s1.w_hat))
    rel = dist / norm1 if norm1 > 0 else float("inf")
    return {"t_final": t_final, "perturb_eps": perturb_eps, "initial_abs_dist": d0,
            "final_abs_dist": dist, "final_rel_dist": rel, "threshold": 0.1,
            "pass": bool(rel > 0.1)}


def check_spectral_resolution(solver, n_avg=20, steps_between=STEPS_PER_SNAPSHOT):
    specs = []
    for _ in range(n_avg):
        solver.advance(steps_between)
        k, E = solver.energy_spectrum()
        specs.append(E)
    E_mean = np.mean(np.asarray(specs), axis=0)
    k = np.arange(len(E_mean))
    peak = float(E_mean.max())
    peak_k = int(k[np.argmax(E_mean)])
    kcut = solver.kcut
    kcut_idx = int(round(kcut))
    kcut_idx = min(kcut_idx, len(E_mean) - 1)
    e_at_cut = float(E_mean[kcut_idx])
    drop_decades = float(np.log10(peak / e_at_cut)) if e_at_cut > 0 else float("inf")
    return {
        "n_avg": n_avg, "peak_E": peak, "peak_k": peak_k, "kcut": float(kcut),
        "E_at_kcut": e_at_cut, "drop_decades": drop_decades, "threshold_decades": 4.0,
        "pass": bool(drop_decades >= 4.0),
        "k": k.tolist(), "E_mean": E_mean.tolist(),
    }


def check_truncation(solver, n_snapshots=20, steps_between=STEPS_PER_SNAPSHOT, M=M_BENCH):
    div_ratios = []
    energy_frac_kept = []
    for _ in range(n_snapshots):
        solver.advance(steps_between)
        omega128 = solver.vorticity()
        uM, vM, _ = truncate_velocity_via_streamfunction(omega128, M)
        # divergence ratio at the coarse grid (spectral, coarse-grid wavenumbers)
        coarse = KolmogorovSolver(N=M, nu=solver.nu, n_forcing=solver.n, dt=solver.dt)
        div_ratios.append(coarse.divergence_ratio(uM, vM))
        u128, v128 = solver.velocity()
        e128 = 0.5 * float(np.mean(u128 ** 2 + v128 ** 2))
        eM = 0.5 * float(np.mean(uM ** 2 + vM ** 2))
        energy_frac_kept.append(eM / e128 if e128 > 0 else 1.0)
    div_ratios = np.asarray(div_ratios)
    energy_frac_kept = np.asarray(energy_frac_kept)
    discarded = 1.0 - energy_frac_kept
    return {
        "n_snapshots": n_snapshots, "M": M, "div_max": float(div_ratios.max()),
        "div_mean": float(div_ratios.mean()), "div_std": float(div_ratios.std()),
        "div_threshold": 1e-12, "div_pass": bool(div_ratios.max() < 1e-12),
        "energy_discarded_frac_mean": float(discarded.mean()),
        "energy_discarded_frac_max": float(discarded.max()),
        "keep_truncated_grid": bool(discarded.mean() < 0.01),
    }


def run_verification_suite(nu=NU_PRODUCTION, bench_grid=M_BENCH, quick=False):
    """Run all 6 checks at kinematic viscosity `nu`. `quick=True` uses smaller
    sample counts for --validate."""
    report = {"nu": nu, "re_naive": 1.0 / nu, "re_ck": (N_FORCING ** -1.5) / nu}
    _log("[verify] laminar fixed point (nu_lam=0.1, a stable case, independent of the "
         "production nu) ...")
    report["laminar_fixed_point"] = check_laminar_fixed_point()
    _log("  -> %s" % report["laminar_fixed_point"])

    n_div = 5 if quick else 20
    n_bal = 50 if quick else 200
    n_spec = 10 if quick else 20
    n_trunc = 5 if quick else 20

    s = make_solver(nu=nu, nonlinear=True)
    s.set_laminar_plus_noise(seed=IC_SEED)
    _log("[verify] spinning solver forward to a plausible stationary point for the remaining checks ...")
    t_hist, e_hist, cutoff = scan_for_stationarity(s, max_time=200.0 if quick else MAX_SPINUP_SCAN_TIME)
    _log("  spin-up scan: last t=%.2f, KE=%.4f, cutoff_idx=%s" % (t_hist[-1], e_hist[-1], cutoff))

    _log("[verify] divergence (spectral, 128x128) on %d snapshots ..." % n_div)
    report["divergence"] = check_divergence(s, n_snapshots=n_div)
    _log("  -> max=%.3e mean=%.3e" % (report["divergence"]["max"], report["divergence"]["mean"]))

    _log("[verify] energy balance over %d snapshots ..." % n_bal)
    report["energy_balance"] = check_energy_balance(s, n_snapshots=n_bal)
    _log("  -> input=%.5f dissipation=%.5f rel_imbalance=%.4f" % (
        report["energy_balance"]["mean_input"], report["energy_balance"]["mean_dissipation"],
        report["energy_balance"]["rel_imbalance"]))

    _log("[verify] spectral resolution (E(k) averaged over %d snapshots) ..." % n_spec)
    report["spectral_resolution"] = check_spectral_resolution(s, n_avg=n_spec)
    sr = report["spectral_resolution"]
    _log("  -> peak at k=%d, E(kcut=%.0f)=%.3e, drop=%.2f decades" % (
        sr["peak_k"], sr["kcut"], sr["E_at_kcut"], sr["drop_decades"]))

    _log("[verify] truncation 128x128 -> %dx%d on %d snapshots ..." % (bench_grid, bench_grid, n_trunc))
    report["truncation"] = check_truncation(s, n_snapshots=n_trunc, M=bench_grid)
    _log("  -> div_max=%.3e energy_discarded_mean=%.3e" % (
        report["truncation"]["div_max"], report["truncation"]["energy_discarded_frac_mean"]))

    _log("[verify] chaos: two trajectories separated by 1e-8 in one mode ...")
    report["chaos"] = check_chaos(s.w_hat, nu=nu)
    _log("  -> final_rel_dist=%.4f (threshold 0.1)" % report["chaos"]["final_rel_dist"])

    u_rms = float(np.sqrt(2.0 * e_hist[cutoff:].mean())) if cutoff is not None else float(np.sqrt(2.0 * e_hist[-len(e_hist)//2:].mean()))
    tau_eddy = eddy_turnover_time(u_rms)
    report["spinup_scan"] = {
        "t": t_hist.tolist(), "E": e_hist.tolist(), "cutoff_index": None if cutoff is None else int(cutoff),
        "cutoff_time": None if cutoff is None else float(t_hist[cutoff]),
        "u_rms_stationary": u_rms, "tau_eddy": tau_eddy,
        "dt_snapshot": DT_SNAPSHOT, "dt_snapshot_over_tau_eddy": DT_SNAPSHOT / tau_eddy if tau_eddy > 0 else None,
    }
    _log("  u_rms=%.4f, tau_eddy=%.4f, dt_snapshot/tau_eddy=%.4f" % (
        u_rms, tau_eddy, DT_SNAPSHOT / tau_eddy if tau_eddy > 0 else float("nan")))

    stat_series = e_hist[cutoff:] if cutoff is not None else e_hist[-len(e_hist) // 2:]
    report["chaos"]["energy_series_stationary_mean"] = float(stat_series.mean())
    report["chaos"]["energy_series_stationary_std"] = float(stat_series.std())
    report["chaos"]["energy_series_flat_or_periodic_check_pass"] = bool(
        stat_series.std() / max(abs(stat_series.mean()), 1e-12) > 0.01)

    return report


# --------------------------------------------------------------------------
# Production run, resumable
# --------------------------------------------------------------------------
def _ckpt_paths(ckpt_dir):
    return {
        "meta": ckpt_dir / "meta.json",
        "state": ckpt_dir / "state.npy",
        "hist": ckpt_dir / "history.npy",
        "u": ckpt_dir / "u_buffer.npy",
        "v": ckpt_dir / "v_buffer.npy",
    }


def run_production(out_npz, nu=NU_PRODUCTION, bench_grid=M_BENCH, ckpt_dir=CKPT_DIR,
                    n_snapshots=N_SNAPSHOTS, ckpt_every=CKPT_EVERY_SNAPS, print_every=50):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    paths = _ckpt_paths(ckpt_dir)

    s = make_solver(nu=nu, nonlinear=True)
    resume = paths["meta"].exists() and paths["state"].exists()

    if resume:
        with open(paths["meta"]) as fh:
            meta = json.load(fh)
        s.set_state_hat(np.load(paths["state"]), t=meta["t"])
        isnap = meta["isnap"]
        phase = meta["phase"]
        spinup_time = meta.get("spinup_time")
        hist = np.load(paths["hist"]).tolist() if paths["hist"].exists() else []
        u_mm = np.lib.format.open_memmap(paths["u"], mode="r+")
        v_mm = np.lib.format.open_memmap(paths["v"], mode="r+")
        bench_grid = meta.get("M", bench_grid)
        _log("[resume] phase=%s t=%.3f isnap=%d/%d spinup_time=%s bench_grid=%d" % (
            phase, s.t, isnap, n_snapshots, spinup_time, bench_grid))
    else:
        s.set_laminar_plus_noise(seed=IC_SEED)
        isnap = 0
        phase = "spinup_scan"
        spinup_time = None
        hist = []
        u_mm = np.lib.format.open_memmap(paths["u"], mode="w+", dtype=np.float32,
                                          shape=(n_snapshots, bench_grid, bench_grid))
        v_mm = np.lib.format.open_memmap(paths["v"], mode="w+", dtype=np.float32,
                                          shape=(n_snapshots, bench_grid, bench_grid))
        _log("[start] N=%d nu=%.6g Re_naive=%.2f Re_ck=%.2f n=%d dt=%g dt_snap=%g "
             "n_snapshots=%d bench_grid=%d" % (
                 N_SIM, nu, 1.0 / nu, (N_FORCING ** -1.5) / nu, N_FORCING, DT, DT_SNAPSHOT,
                 n_snapshots, bench_grid))

    t0 = time.time()

    def save_ckpt():
        np.save(paths["state"], s.w_hat)
        np.save(paths["hist"], np.asarray(hist, dtype=np.float64))
        u_mm.flush()
        v_mm.flush()
        tmp = str(paths["meta"]) + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"t": s.t, "isnap": isnap, "phase": phase, "spinup_time": spinup_time,
                       "N": N_SIM, "M": bench_grid, "nu": s.nu, "n_forcing": N_FORCING, "dt": DT,
                       "dt_snapshot": DT_SNAPSHOT, "n_snapshots": n_snapshots}, fh)
        _safe_replace(tmp, paths["meta"])

    def record_hist():
        hist.append([s.t, s.kinetic_energy(), s.enstrophy(), s.energy_input(), s.dissipation()])

    # ---------------- phase 1: spin-up, auto-detected stationarity ---------
    if phase == "spinup_scan":
        _log("[spinup] scanning for a stationary kinetic-energy window (max %.0f time units) ..."
             % MAX_SPINUP_SCAN_TIME)
        t_hist, e_hist, cutoff = scan_for_stationarity(
            s, max_time=MAX_SPINUP_SCAN_TIME,
            on_progress=lambda i, n, sol: _log(
                "[spinup] t=%8.3f  E=%.5f  CFL=%.3f  (%.0fs)" % (sol.t, sol.kinetic_energy(), sol.cfl(),
                                                                   time.time() - t0)))
        for tt, ee in zip(t_hist, e_hist):
            hist.append([float(tt), float(ee), np.nan, np.nan, np.nan])
        if cutoff is None:
            _log("[spinup][warning] stationarity not detected within %.0f time units; "
                 "using the second half of the scanned window as a conservative fallback." %
                 MAX_SPINUP_SCAN_TIME)
            cutoff = len(t_hist) // 2
        spinup_time = float(t_hist[cutoff])
        _log("[spinup] stationary from t=%.2f onward (scan reached t=%.2f); discarding the transient, "
             "continuing the trajectory (no restart)." % (spinup_time, s.t))
        phase = "production"
        save_ckpt()

    # ---------------- phase 2: production snapshots -------------------------
    while isnap < n_snapshots:
        if bench_grid == N_SIM:
            uM, vM = s.velocity()
        else:
            omega128 = s.vorticity()
            uM, vM, _ = truncate_velocity_via_streamfunction(omega128, bench_grid)
        u_mm[isnap] = uM.astype(np.float32)
        v_mm[isnap] = vM.astype(np.float32)
        record_hist()
        isnap += 1
        if isnap % print_every == 0:
            el = time.time() - t0
            eta = el * (n_snapshots - isnap) / max(isnap, 1)
            _log("[prod] %d/%d t=%8.3f E=%.5f CFL=%.3f (%.0fs, eta %.0fs)" % (
                isnap, n_snapshots, s.t, hist[-1][1], s.cfl(), el, eta))
        if isnap % ckpt_every == 0:
            save_ckpt()
        if isnap < n_snapshots:
            s.advance(STEPS_PER_SNAPSHOT)
    save_ckpt()

    # ---------------- write the raw npz -------------------------------------
    _log("[write] assembling raw npz ...")
    xg = np.arange(bench_grid) * (2.0 * np.pi / bench_grid)
    yg = np.arange(bench_grid) * (2.0 * np.pi / bench_grid)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        u=np.asarray(u_mm),           # (Nt, Ny, Nx) float32, benchmark grid
        v=np.asarray(v_mm),
        x=xg.astype(np.float64),
        y=yg.astype(np.float64),
        dt_snapshot=np.float64(DT_SNAPSHOT),
        nu=np.float64(nu),
        Re=np.float64(1.0 / nu),          # Re_naive = 1/nu, kept for back-compat under this name
        Re_naive=np.float64(1.0 / nu),
        Re_ck=np.float64((N_FORCING ** -1.5) / nu),
        forcing_n=np.int64(N_FORCING),
        spinup_time=np.float64(spinup_time),
        dt_sim=np.float64(DT),
        N_sim=np.int64(N_SIM),
        bench_grid=np.int64(bench_grid),
    )
    wall = time.time() - t0
    _log("[done] %s  %.1f MB  (%.0fs)" % (out_npz, out_npz.stat().st_size / 1e6, wall))
    return {"wall_seconds": wall, "history": np.asarray(hist), "spinup_time": spinup_time,
            "out_npz": str(out_npz)}


# --------------------------------------------------------------------------
# Empirical viscosity sweep (picks nu for the production run)
# --------------------------------------------------------------------------
DEFAULT_SWEEP_NU = [0.025, 0.01, 0.005, 0.003125, 0.002, 0.001]


def run_viscosity_sweep(nu_list=DEFAULT_SWEEP_NU, spinup_max=300.0, stat_time=100.0,
                         block_time=20.0, tol=0.08, spec_every=10, perturb_eps=1e-8):
    """For each nu: spin up (auto-detected), then run stat_time further time units
    on the trajectory and a twin perturbed by perturb_eps in one mode, recording:
      - chaos_final_rel_dist: relative separation after stat_time (chaos criterion, > 0.1)
      - energy_mean/std/cv: kinetic-energy statistics over stat_time (genuine
        fluctuation vs a constant or clean periodic orbit)
      - spectral_drop_decades: how many decades E(k) has fallen by the 2/3
        dealiasing cutoff, averaged over the same window (resolution check)
    Returns a list of per-nu dicts, one row per nu, in the order given.
    """
    results = []
    for nu in nu_list:
        re_naive = 1.0 / nu
        re_ck = (N_FORCING ** -1.5) / nu
        _log("=== sweep nu=%.6g (Re_naive=%.2f, Re_ck=%.2f) ===" % (nu, re_naive, re_ck))
        t0 = time.time()
        s = make_solver(nu=nu, nonlinear=True)
        s.set_laminar_plus_noise(seed=IC_SEED)

        t_hist, e_hist, cutoff = scan_for_stationarity(
            s, max_time=spinup_max, block_time=block_time, tol=tol,
            on_progress=lambda i, n, sol: _log(
                "  [spinup] t=%8.3f E=%.5f CFL=%.3f (%.0fs)" % (
                    sol.t, sol.kinetic_energy(), sol.cfl(), time.time() - t0)))
        stationarity_detected = cutoff is not None
        if cutoff is None:
            _log("  [spinup] not detected within %.0f time units; using the second half as a "
                 "conservative fallback (this nu is likely too laminar or too slow to equilibrate)."
                 % spinup_max)
            cutoff = len(t_hist) // 2
        spinup_time = float(t_hist[cutoff])
        scan_end_time = float(t_hist[-1])
        _log("  spin-up: stationary from t=%.2f (scan ended at t=%.2f, detected=%s)" % (
            spinup_time, scan_end_time, stationarity_detected))

        # twin trajectory, perturbed by perturb_eps in one low mode, started at the
        # current (post spin-up) state
        base_w = s.w_hat.copy()
        s2 = make_solver(nu=nu, nonlinear=True)
        w2 = base_w.copy()
        w2[1, 1] = w2[1, 1] + perturb_eps
        s2.set_state_hat(w2, t=s.t)

        nsteps_stat = int(round(stat_time / DT))
        n_snap_stat = max(1, nsteps_stat // STEPS_PER_SNAPSHOT)
        e_stat = []
        specs = []
        for i in range(n_snap_stat):
            s.advance(STEPS_PER_SNAPSHOT)
            s2.advance(STEPS_PER_SNAPSHOT)
            e_stat.append(s.kinetic_energy())
            if i % spec_every == 0:
                _, E = s.energy_spectrum()
                specs.append(E)
        e_stat = np.asarray(e_stat)
        dist = float(np.linalg.norm(s.w_hat - s2.w_hat))
        norm1 = float(np.linalg.norm(s.w_hat))
        rel_dist = dist / norm1 if norm1 > 0 else float("inf")

        E_mean = np.mean(np.asarray(specs), axis=0)
        kk = np.arange(len(E_mean))
        peak = float(E_mean.max())
        peak_k = int(kk[np.argmax(E_mean)])
        kcut_idx = min(int(round(s.kcut)), len(E_mean) - 1)
        e_at_cut = float(E_mean[kcut_idx])
        drop_decades = float(np.log10(peak / e_at_cut)) if e_at_cut > 0 else float("inf")

        u_rms = float(np.sqrt(2.0 * e_stat.mean())) if e_stat.mean() > 0 else 0.0
        tau_eddy = eddy_turnover_time(u_rms)
        energy_cv = float(e_stat.std() / max(abs(e_stat.mean()), 1e-12))

        row = {
            "nu": nu, "re_naive": re_naive, "re_ck": re_ck,
            "spinup_time": spinup_time, "spinup_detected": stationarity_detected,
            "stat_time": stat_time,
            "chaos_final_rel_dist": rel_dist, "chaos_pass": bool(rel_dist > 0.1),
            "energy_mean": float(e_stat.mean()), "energy_std": float(e_stat.std()),
            "energy_cv": energy_cv, "fluctuates": bool(energy_cv > 0.01),
            "spectral_peak_k": peak_k, "spectral_peak_E": peak,
            "spectral_E_at_cutoff": e_at_cut, "spectral_drop_decades": drop_decades,
            "spectral_well_resolved": bool(drop_decades >= 4.0),
            "u_rms": u_rms, "tau_eddy": tau_eddy,
            "wall_seconds": time.time() - t0,
        }
        _log("  -> chaos_rel_dist=%.4g  E_mean=%.5f E_std=%.5f cv=%.4f  drop=%.2f decades  "
             "(%.0fs)" % (rel_dist, row["energy_mean"], row["energy_std"], energy_cv,
                           drop_decades, row["wall_seconds"]))
        results.append(row)
    return results


def pick_nu_from_sweep(rows):
    """Largest nu (least demanding case) that is unambiguously chaotic AND still
    well resolved at 128x128 (>= 4 decades of spectral drop at the cutoff)."""
    candidates = [r for r in rows if r["chaos_pass"] and r["fluctuates"] and r["spectral_well_resolved"]]
    if not candidates:
        return None
    return max(candidates, key=lambda r: r["nu"])


# --------------------------------------------------------------------------
# Contract-writing stage (depends on preprocess_common.py, may not exist yet)
# --------------------------------------------------------------------------
def try_write_contract(raw_npz_path, verification_report=None):
    """Stage 5: call preprocess_common.write_dataset with the raw npz.

    Never blocks dataset generation: if preprocess_common.py or write_dataset
    does not exist yet, logs a message and returns False (kept for safety even
    though, as of this run, the contract layer is confirmed to exist and to
    have already produced piv_tsb.h5 through 43 passing contract tests).

    write_dataset takes the physical **total** velocity as (Nt, 2, Ny, Nx) and
    does the Reynolds decomposition, normalisation and split itself, so the
    raw npz's u, v (which are total velocity, not fluctuation) are passed
    through unmodified, never pre-normalised here.
    """
    common_path = HERE / "preprocess_common.py"
    if not common_path.exists():
        _log("[contract] data/preprocess_common.py does not exist yet. "
             "Skipping the HDF5 contract stage; the raw npz at %s is unaffected "
             "and this stage can be re-run later with "
             "'python generate_kolmogorov.py --contract'." % raw_npz_path)
        return False
    sys.path.insert(0, str(HERE))
    try:
        import preprocess_common  # type: ignore
    except Exception as exc:  # pragma: no cover
        _log("[contract] preprocess_common.py exists but failed to import (%r); skipping." % exc)
        return False
    if not hasattr(preprocess_common, "write_dataset"):
        _log("[contract] preprocess_common.py exists but has no write_dataset() yet; skipping.")
        return False

    raw = np.load(raw_npz_path)
    u = raw["u"]  # (Nt, Ny, Nx), physical total velocity, benchmark grid
    v = raw["v"]
    Nt, Ny, Nx = u.shape
    uv = np.stack([u, v], axis=1).astype(np.float32)  # (Nt, 2, Ny, Nx), TOTAL velocity
    x = raw["x"].astype(np.float64)
    y = raw["y"].astype(np.float64)
    dt = float(raw["dt_snapshot"])
    nu = float(raw["nu"])
    re_naive = float(raw["Re_naive"]) if "Re_naive" in raw else 1.0 / nu
    re_ck = float(raw["Re_ck"]) if "Re_ck" in raw else (N_FORCING ** -1.5) / nu
    forcing_n = int(raw["forcing_n"])
    bench_grid = int(raw["bench_grid"]) if "bench_grid" in raw else Ny
    dx = float(2.0 * np.pi / bench_grid)
    time_arr = np.arange(Nt, dtype=np.float64) * dt
    u_ref = 1.0 / (nu * forcing_n ** 2)  # laminar-profile amplitude, a natural velocity scale here

    provenance = {
        "generator": "generate_kolmogorov.py",
        "solver_params": {
            "N_sim": int(raw["N_sim"]), "dt_sim": float(raw["dt_sim"]),
            "nu": nu, "Re_naive": re_naive, "Re_ck": re_ck, "forcing_n": forcing_n,
            "dt_snapshot": dt, "spinup_time": float(raw["spinup_time"]),
            "n_snapshots": Nt, "benchmark_grid": [Ny, Nx], "simulation_grid": [N_SIM, N_SIM],
            "ic_seed": IC_SEED,
        },
        "reynolds_convention_note": (
            "The dataset is named kolm_re40 for continuity with the configs, but "
            "the actual operating point (chosen by an empirical viscosity sweep, see "
            "docs/solver_kolmogorov_notes.md) is nu=%.6g, giving Re_naive=1/nu=%.2f and "
            "Re_ck=n**-1.5/nu=%.2f under the Chandler-Kerswell (2013) convention. An earlier "
            "attempt at nu=0.025 (intended to be Re_ck=40) was conclusively laminar; nu=%.6g "
            "is the largest (least demanding) value found to be both chaotic and well "
            "resolved at 128x128." % (nu, re_naive, re_ck, nu)
        ),
    }
    # verification_report is passed to write_dataset as its own `verification=` sidecar
    # section (see below), not duplicated inside provenance.

    stats = None
    if verification_report is not None and "truncation" in verification_report:
        tr = verification_report["truncation"]
        stats = {
            "div_truth_norm_mean": tr.get("div_mean"),
            "div_truth_norm_std": tr.get("div_std"),
        }

    _log("[contract] calling preprocess_common.write_dataset('kolm_re40', ...) ...")
    preprocess_common.write_dataset(
        name="kolm_re40",
        uv=uv,
        x=x, y=y, time=time_arr,
        mask=np.ones((Ny, Nx), dtype=np.uint8),
        dx=dx, dy=dx, dt=dt,
        periodic=(True, True),
        length_unit="rad", velocity_unit="nd", time_unit="nd",
        u_ref=u_ref,
        reynolds=re_ck,
        wall_row=-1,
        provenance=provenance,
        verification=verification_report,
        stats=stats,
        root=ROOT,
    )
    _log("[contract] wrote data/processed/kolm_re40.h5 (+ .json)")
    return True


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep-nu", action="store_true",
                    help="empirical viscosity sweep to pick nu; writes results/kolmogorov_nu_sweep.json")
    p.add_argument("--nu-list", default=None,
                    help="comma-separated nu values for --sweep-nu (default: %s)" % DEFAULT_SWEEP_NU)
    p.add_argument("--validate", action="store_true", help="cheap pilot run + all verification checks")
    p.add_argument("--production", action="store_true", help="full 4000-snapshot resumable run")
    p.add_argument("--contract", action="store_true", help="only (re)attempt the write_dataset stage")
    p.add_argument("--nu", type=float, default=NU_PRODUCTION,
                    help="kinematic viscosity for --validate/--production (default: %g, chosen by "
                         "the viscosity sweep, see docs/solver_kolmogorov_notes.md)" % NU_PRODUCTION)
    p.add_argument("--bench-grid", type=int, default=M_BENCH,
                    help="benchmark grid size (default 64; pass 128 to skip spectral truncation "
                         "if it turns out to discard too much energy)")
    p.add_argument("--out", default=str(RAW_DIR / "kolmogorov_re40_raw.npz"))
    p.add_argument("--ckpt-dir", default=str(CKPT_DIR))
    args = p.parse_args()

    if args.sweep_nu:
        nu_list = DEFAULT_SWEEP_NU if args.nu_list is None else [float(x) for x in args.nu_list.split(",")]
        rows = run_viscosity_sweep(nu_list=nu_list)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = RESULTS_DIR / "kolmogorov_nu_sweep.json"
        with open(out_json, "w") as fh:
            json.dump(rows, fh, indent=2)
        _log("[sweep] wrote %s" % out_json)
        _log("\n%-10s %-9s %-9s %-14s %-9s %-9s %-9s %-10s %-8s" % (
            "nu", "Re_naive", "Re_ck", "chaos_rel", "E_mean", "E_cv", "drop_dec", "well_res?", "chaotic?"))
        for r in rows:
            _log("%-10.6g %-9.2f %-9.2f %-14.3g %-9.4f %-9.4f %-9.2f %-10s %-8s" % (
                r["nu"], r["re_naive"], r["re_ck"], r["chaos_final_rel_dist"], r["energy_mean"],
                r["energy_cv"], r["spectral_drop_decades"], r["spectral_well_resolved"],
                r["chaos_pass"] and r["fluctuates"]))
        chosen = pick_nu_from_sweep(rows)
        if chosen is None:
            _log("[sweep] no candidate in the list is both chaotic and well resolved; extend --nu-list.")
        else:
            _log("[sweep] recommended nu=%.6g (Re_naive=%.2f, Re_ck=%.2f)" % (
                chosen["nu"], chosen["re_naive"], chosen["re_ck"]))
        return

    if args.contract and not (args.validate or args.production):
        try_write_contract(Path(args.out))
        return

    if args.validate:
        report = run_verification_suite(nu=args.nu, bench_grid=args.bench_grid, quick=True)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = RESULTS_DIR / "kolmogorov_validation.json"
        with open(out_json, "w") as fh:
            json.dump(report, fh, indent=2, default=lambda o: float(o))
        _log("[validate] wrote %s" % out_json)
        return

    if args.production:
        result = run_production(Path(args.out), nu=args.nu, bench_grid=args.bench_grid,
                                 ckpt_dir=Path(args.ckpt_dir))
        _log("[production] full verification suite on the completed trajectory ...")
        report = run_verification_suite(nu=args.nu, bench_grid=args.bench_grid, quick=False)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = RESULTS_DIR / "kolmogorov_verification.json"
        with open(out_json, "w") as fh:
            json.dump(report, fh, indent=2, default=lambda o: float(o))
        _log("[production] wrote %s" % out_json)
        try_write_contract(Path(args.out), verification_report=report)
        return

    p.error("pass --sweep-nu, --validate and/or --production (or --contract)")


if __name__ == "__main__":
    main()
