"""Verification of the cylinder wake datasets.

Runs every acceptance check and writes ``results/verification_cyl_re<RE>.json``,
which ``generate_cylinder.py --stage write`` copies into the dataset sidecar.

Checks
------
1. Taylor-Green vortex, second-order convergence, in both the doubly periodic
   mode and the "slip box" mode that exercises the production boundary
   conditions and the all-Neumann DCT Poisson solve.
2. Discrete MAC divergence after projection (machine precision expected).
3. Strouhal number, mean drag coefficient and lift amplitude against the
   windows.
4. Periodicity of the last ten shedding periods.
5. Mean recirculation length, the maximum speed inside the penalised body
   (the honest no-slip error of volume penalisation), and the normalised
   divergence of the saved benchmark-grid fields.
6. Grid-independence: Strouhal shift between dx = 1/32 and dx = 1/16.

    python verify_cylinder.py --re 100
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_cylinder import retry_io  # noqa: E402
from solvers.ns2d_projection import (  # noqa: E402
    NS2DChannel,
    taylor_green_error_periodic,
    taylor_green_error_slipbox,
)

logger = logging.getLogger("verify_cylinder")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

# acceptance windows item 3
WINDOWS: Dict[int, Dict[str, Tuple[float, float]]] = {
    100: {"St": (0.158, 0.175), "Cd": (1.28, 1.45), "Cl_amp": (0.25, 0.40)},
    200: {"St": (0.185, 0.205), "Cd": (1.28, 1.45), "Cl_amp": (0.55, 0.80)},
}
REFERENCE = {
    100: {"St": "0.164 to 0.166", "Cd": "1.33 to 1.35", "Cl_amp": "0.33"},
    200: {"St": "0.196", "Cd": "1.34", "Cl_amp": "0.69"},
}


# --------------------------------------------------------------------------
# 1. Taylor-Green convergence
# --------------------------------------------------------------------------
def taylor_green_check(sizes=(32, 64, 128), nu: float = 0.01,
                       t_end: float = 1.0) -> dict:
    out: dict = {"sizes": list(sizes), "nu": nu, "t_end": t_end}
    for mode, fn in (("periodic", taylor_green_error_periodic),
                     ("slipbox", taylor_green_error_slipbox)):
        errs = [float(fn(n, nu=nu, t_end=t_end)) for n in sizes]
        ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
        orders = [float(np.log2(r)) for r in ratios]
        # least-squares order over all levels
        h = np.log(1.0 / np.asarray(sizes, dtype=float))
        fit = float(np.polyfit(h, np.log(errs), 1)[0])
        out[mode] = {
            "linf_error": errs,
            "ratios": [float(r) for r in ratios],
            "orders": orders,
            "fitted_order": fit,
        }
    e64 = out["periodic"]["linf_error"][sizes.index(64)]
    r = out["periodic"]["ratios"][0]
    out["pass"] = bool(e64 < 2e-3 and 3.3 <= r <= 4.7)
    out["criterion"] = "L_inf(64^2) < 2e-3 and error ratio 32/64 in [3.3, 4.7]"
    return out


# --------------------------------------------------------------------------
# 2. Divergence after projection
# --------------------------------------------------------------------------
def projection_divergence_check(n: int = 64, seed: int = 0) -> dict:
    """One step from a random field, no body: the MAC divergence must vanish."""
    rng = np.random.default_rng(seed)
    s = NS2DChannel(nx=n, ny=n, xmin=-2.0, xmax=2.0, ymin=-2.0, ymax=2.0,
                    nu=0.01, dt=0.005, body_radius=0.0, outflow="convective")
    s.u[:] = 1.0 + 0.3 * rng.standard_normal(s.u.shape)
    s.v[:] = 0.3 * rng.standard_normal(s.v.shape)
    s.v[0, :] = 0.0
    s.v[-1, :] = 0.0
    s.step()
    d = float(s.max_divergence())
    s2 = NS2DChannel(nx=n, ny=n, xmin=-2.0, xmax=2.0, ymin=-2.0, ymax=2.0,
                     nu=0.01, dt=0.005, body_radius=0.5, outflow="convective")
    s2.set_uniform_flow()
    for _ in range(20):
        s2.step()
    d2 = float(s2.max_divergence())
    return {"max_div_random_field": d, "max_div_with_body_20_steps": d2,
            "criterion": "max |div| < 1e-9", "pass": bool(d < 1e-9 and d2 < 1e-9)}


# --------------------------------------------------------------------------
# 3 and 4. Force signal analysis
# --------------------------------------------------------------------------
def strouhal_fft(t: np.ndarray, sig: np.ndarray, n_pad: int = 2**18) -> float:
    """Peak frequency of ``sig`` by zero-padded FFT with parabolic interpolation."""
    dt = float(np.mean(np.diff(t)))
    s = np.asarray(sig, dtype=np.float64)
    s = s - s.mean()
    n_pad = max(n_pad, 2 * s.size)
    spec = np.abs(np.fft.rfft(s, n=n_pad))
    k = int(np.argmax(spec[1:]) + 1)
    # parabolic interpolation on the log magnitude
    a, b, c = np.log(spec[k - 1] + 1e-300), np.log(spec[k] + 1e-300), np.log(spec[k + 1] + 1e-300)
    delta = 0.5 * (a - c) / (a - 2.0 * b + c) if (a - 2.0 * b + c) != 0.0 else 0.0
    return float((k + delta) / (n_pad * dt))


def strouhal_peaks(t: np.ndarray, sig: np.ndarray) -> Tuple[float, int, np.ndarray]:
    """Frequency from the timing of the interpolated local maxima of ``sig``."""
    s = np.asarray(sig, dtype=np.float64)
    s = s - s.mean()
    i = np.nonzero((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    if i.size < 3:
        return float("nan"), 0, np.array([])
    # parabolic vertex in time and amplitude
    y0, y1, y2 = s[i - 1], s[i], s[i + 1]
    denom = y0 - 2.0 * y1 + y2
    denom = np.where(np.abs(denom) < 1e-30, 1e-30, denom)
    frac = 0.5 * (y0 - y2) / denom
    dt = float(np.mean(np.diff(t)))
    tp = t[i] + frac * dt
    amp = y1 - 0.25 * (y0 - y2) * frac
    freq = (tp.size - 1) / (tp[-1] - tp[0])
    return float(freq), int(tp.size), amp


def force_stats(t: np.ndarray, cd: np.ndarray, cl: np.ndarray,
                t_min: float, re: int) -> dict:
    sel = t >= t_min
    tt, cdd, cll = t[sel], cd[sel], cl[sel]
    st_fft = strouhal_fft(tt, cll)
    st_pk, n_peaks, peak_amp = strouhal_peaks(tt, cll)

    cl_amp = 0.5 * (cll.max() - cll.min())
    cd_mean = float(cdd.mean())
    cd_amp = 0.5 * float(cdd.max() - cdd.min())

    # periodicity: the last ten peak amplitudes agree to within 1 percent
    if peak_amp.size >= 10:
        last = peak_amp[-10:]
        spread = float((last.max() - last.min()) / np.abs(last.mean()))
    else:
        spread = float("nan")

    w = WINDOWS.get(int(re), {})
    def _in(key, val):
        lo, hi = w.get(key, (-np.inf, np.inf))
        return bool(lo <= val <= hi)

    return {
        "record_t_start": float(tt[0]),
        "record_t_end": float(tt[-1]),
        "record_length_time_units": float(tt[-1] - tt[0]),
        "record_n_samples": int(tt.size),
        "n_shedding_periods": n_peaks - 1 if n_peaks else 0,
        "St_fft": st_fft,
        "St_peak_timing": st_pk,
        "St": st_pk if np.isfinite(st_pk) else st_fft,
        "Cd_mean": cd_mean,
        "Cd_amplitude": cd_amp,
        "Cl_mean": float(cll.mean()),
        "Cl_amplitude": float(cl_amp),
        "periodicity_amplitude_spread": spread,
        "windows": {k: list(v) for k, v in w.items()},
        "reference": REFERENCE.get(int(re), {}),
        "pass_St": _in("St", st_pk if np.isfinite(st_pk) else st_fft),
        "pass_Cd": _in("Cd", cd_mean),
        "pass_Cl_amp": _in("Cl_amp", cl_amp),
        "pass_periodicity": bool(np.isfinite(spread) and spread < 0.01),
    }


# --------------------------------------------------------------------------
# 5. Wake and field diagnostics
# --------------------------------------------------------------------------
def _central_divergence(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    du = np.empty_like(u)
    du[..., :, 1:-1] = (u[..., :, 2:] - u[..., :, :-2]) / (2.0 * dx)
    du[..., :, 0] = (u[..., :, 1] - u[..., :, 0]) / dx
    du[..., :, -1] = (u[..., :, -1] - u[..., :, -2]) / dx
    dv = np.empty_like(v)
    dv[..., 1:-1, :] = (v[..., 2:, :] - v[..., :-2, :]) / (2.0 * dy)
    dv[..., 0, :] = (v[..., 1, :] - v[..., 0, :]) / dy
    dv[..., -1, :] = (v[..., -1, :] - v[..., -2, :]) / dy
    return du + dv


def _gradient_norm2(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    def gx(a):
        g = np.empty_like(a)
        g[..., :, 1:-1] = (a[..., :, 2:] - a[..., :, :-2]) / (2.0 * dx)
        g[..., :, 0] = (a[..., :, 1] - a[..., :, 0]) / dx
        g[..., :, -1] = (a[..., :, -1] - a[..., :, -2]) / dx
        return g

    def gy(a):
        g = np.empty_like(a)
        g[..., 1:-1, :] = (a[..., 2:, :] - a[..., :-2, :]) / (2.0 * dy)
        g[..., 0, :] = (a[..., 1, :] - a[..., 0, :]) / dy
        g[..., -1, :] = (a[..., -1, :] - a[..., -2, :]) / dy
        return g

    return gx(u) ** 2 + gy(u) ** 2 + gx(v) ** 2 + gy(v) ** 2


def field_stats(u: np.ndarray, v: np.ndarray, x: np.ndarray, y: np.ndarray,
                mask: np.ndarray, n_sample: int = 200, border: int = 1) -> dict:
    """Normalised divergence of the saved fields and the mean wake structure.

    ``u, v`` are ``(Nt, Ny, Nx)`` on the benchmark grid, fluctuations are formed
    by subtracting the time mean (divergence is evaluated on fluctuations).
    """
    Nt = u.shape[0]
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    valid = mask.astype(bool)
    # erode by `border` pixels and drop the domain frame
    er = valid.copy()
    for _ in range(border):
        e = er.copy()
        e[1:, :] &= er[:-1, :]
        e[:-1, :] &= er[1:, :]
        e[:, 1:] &= er[:, :-1]
        e[:, :-1] &= er[:, 1:]
        er = e
    er[:border, :] = False
    er[-border:, :] = False
    er[:, :border] = False
    er[:, -border:] = False

    umean = u.mean(axis=0)
    vmean = v.mean(axis=0)

    idx = np.linspace(0, Nt - 1, min(n_sample, Nt)).astype(int)
    dn_tot = []
    dn_fluc = []
    for i in idx:
        ui, vi = u[i].astype(np.float64), v[i].astype(np.float64)
        d = _central_divergence(ui, vi, dx, dy)
        g = _gradient_norm2(ui, vi, dx, dy)
        dn_tot.append(np.linalg.norm(d[er]) / max(np.sqrt(np.sum(g[er])), 1e-30))
        uf, vf = ui - umean, vi - vmean
        d = _central_divergence(uf, vf, dx, dy)
        g = _gradient_norm2(uf, vf, dx, dy)
        dn_fluc.append(np.linalg.norm(d[er]) / max(np.sqrt(np.sum(g[er])), 1e-30))
    dn_tot = np.asarray(dn_tot)
    dn_fluc = np.asarray(dn_fluc)

    dm = _central_divergence(umean.astype(np.float64), vmean.astype(np.float64), dx, dy)
    gm = _gradient_norm2(umean.astype(np.float64), vmean.astype(np.float64), dx, dy)
    div_mean_field = float(np.linalg.norm(dm[er]) / max(np.sqrt(np.sum(gm[er])), 1e-30))

    # recirculation length on the centreline, measured from the base of the
    # cylinder (the cylinder centre sits at x = 0, y = 0 in these coordinates)
    jm = np.argsort(np.abs(y))[:2]
    uline = umean[jm, :].mean(axis=0)
    down = x > 0.5
    xs, us = x[down], uline[down]
    lr = float("nan")
    neg = us < 0.0
    if neg.any():
        k = int(np.nonzero(neg)[0][-1])
        if k + 1 < us.size:
            # linear interpolation of the last sign change
            x0, x1 = xs[k], xs[k + 1]
            u0, u1 = us[k], us[k + 1]
            lr = float(x0 + (x1 - x0) * (-u0) / (u1 - u0))
    return {
        "div_truth_norm_mean": float(dn_fluc.mean()),
        "div_truth_norm_std": float(dn_fluc.std()),
        "div_total_field_norm_mean": float(dn_tot.mean()),
        "div_mean_field_norm": div_mean_field,
        "n_snapshots_sampled": int(idx.size),
        "recirculation_x_reattach": lr,
        "recirculation_length_from_base_D": float(lr - 0.5) if np.isfinite(lr) else float("nan"),
        "recirculation_length_from_centre_D": lr,
        "u_min_centreline": float(np.nanmin(uline[down])),
    }


def penalisation_error(ckpt: Path, dx: float, radius: float = 0.5) -> dict:
    """Maximum velocity inside the penalised body, from the checkpointed MAC state.

    Measured directly on the penalised staggered faces (``chi = 1``). Averaging
    face values to cell centres near the interface mixes a penalised face with a
    fluid face and reports a spuriously large "interior" speed, so the interface
    ring is reported separately.
    """
    with np.load(ckpt, allow_pickle=False) as d:
        u, v = np.array(d["u"]), np.array(d["v"])
    ny, nx = u.shape[0], u.shape[1] - 1
    xc = -8.0 + (np.arange(nx) + 0.5) * dx
    yc = -8.0 + (np.arange(ny) + 0.5) * dx
    xf = -8.0 + np.arange(nx + 1) * dx
    yf = -8.0 + np.arange(ny + 1) * dx

    Xu, Yu = np.meshgrid(xf, yc, indexing="xy")
    Xv, Yv = np.meshgrid(xc, yf, indexing="xy")
    chi_u = (Xu**2 + Yu**2) < radius**2
    chi_v = (Xv**2 + Yv**2) < radius**2

    X, Y = np.meshgrid(xc, yc, indexing="xy")
    r_cell = np.hypot(X, Y)
    # cells all four of whose faces are penalised
    core = chi_u[:, :-1] & chi_u[:, 1:] & chi_v[:-1, :] & chi_v[1:, :]
    uc = 0.5 * (u[:, :-1] + u[:, 1:])
    vc = 0.5 * (v[:-1, :] + v[1:, :])
    spd = np.hypot(uc, vc)
    body = r_cell < radius
    ring = body & ~core

    return {
        "max_u_on_penalised_faces_over_Uinf": float(np.abs(u)[chi_u].max()),
        "max_v_on_penalised_faces_over_Uinf": float(np.abs(v)[chi_v].max()),
        "max_speed_body_core_over_Uinf": float(spd[core].max()) if core.any() else float("nan"),
        "rms_speed_body_core_over_Uinf": (
            float(np.sqrt((spd[core] ** 2).mean())) if core.any() else float("nan")),
        "max_speed_interface_ring_over_Uinf": (
            float(spd[ring].max()) if ring.any() else float("nan")),
        "n_body_cells": int(body.sum()),
        "n_core_cells": int(core.sum()),
        "note": ("volume penalisation is a soft no-slip; the core value is the honest "
                 "interior error, the interface ring value mixes a penalised face with "
                 "a fluid face and is a staircase artefact of the sharp mask"),
    }


# --------------------------------------------------------------------------
def verify(re: int, tag: Optional[str] = None, coarse_tag: Optional[str] = None,
           run_taylor_green: bool = True) -> dict:
    tag = tag or f"cyl_re{int(re)}"
    raw_path = RAW / f"cylinder_re{int(re)}_raw.npz"
    raw = np.load(raw_path)
    meta = json.loads((RAW / tag / "solve_meta.json").read_text())

    t = raw["force_t"]
    cd = raw["force_cd"]
    cl = raw["force_cl"]
    t_min = float(raw["t_start"])

    result: dict = {
        "dataset": f"cyl_re{int(re)}",
        "reynolds": int(re),
        "solver": {
            "grid": [meta["ny"], meta["nx"]],
            "dx": meta["dx"], "dt": meta["dt"], "eta": meta["eta"],
            "domain": meta["domain"], "blockage": float(1.0 / (meta["domain"][3] - meta["domain"][2])),
            "t_start_discarded": meta["t_start"],
            "n_snapshots": meta["n_saved"],
            "snapshot_dt": meta["dt"] * meta["snap_every"],
            "wall_s": meta.get("wall_s"),
            "max_cfl": meta.get("max_cfl"),
            "pressure_scheme": meta.get("pressure_scheme"),
        },
        "max_discrete_divergence_mac": meta.get("max_div"),
        "forces": force_stats(t, cd, cl, t_min, re),
        "fields": field_stats(raw["u"], raw["v"], raw["x"], raw["y"], raw["mask"]),
        "penalisation": penalisation_error(RAW / tag / "ckpt.npz", meta["dx"]),
    }
    if run_taylor_green:
        result["taylor_green"] = taylor_green_check()
        result["projection_divergence"] = projection_divergence_check()

    # grid independence
    if coarse_tag is not None and (RAW / coarse_tag / "solve_meta.json").exists():
        cmeta = json.loads((RAW / coarse_tag / "solve_meta.json").read_text())
        with np.load(RAW / coarse_tag / "ckpt.npz", allow_pickle=False) as cd_:
            nf = int(cd_["n_forces"])
            f = np.array(cd_["forces"][:nf])
        cst = force_stats(f[:, 0], f[:, 1], f[:, 2], cmeta["t_start"], re)
        st_fine = result["forces"]["St"]
        shift = 100.0 * abs(cst["St"] - st_fine) / st_fine
        result["grid_independence"] = {
            "coarse_dx": cmeta["dx"], "fine_dx": meta["dx"],
            "coarse_dt": cmeta["dt"],
            "coarse_record_length": cst["record_length_time_units"],
            "St_coarse": cst["St"], "St_fine": st_fine,
            "St_shift_percent": shift,
            "Cd_coarse": cst["Cd_mean"], "Cd_fine": result["forces"]["Cd_mean"],
            "Cl_amp_coarse": cst["Cl_amplitude"],
            "criterion": "St changes by less than 3 percent",
            "pass": bool(shift < 3.0),
        }

    checks = {
        "taylor_green": result.get("taylor_green", {}).get("pass"),
        "projection_divergence": result.get("projection_divergence", {}).get("pass"),
        "mac_divergence": bool((result["max_discrete_divergence_mac"] or 1.0) < 1e-9),
        "strouhal": result["forces"]["pass_St"],
        "drag": result["forces"]["pass_Cd"],
        "lift_amplitude": result["forces"]["pass_Cl_amp"],
        "periodicity": result["forces"]["pass_periodicity"],
        "grid_independence": result.get("grid_independence", {}).get("pass"),
    }
    result["checks"] = checks
    result["all_pass"] = all(v for v in checks.values() if v is not None)
    result["stats"] = {
        "div_truth_norm_mean": result["fields"]["div_truth_norm_mean"],
        "div_truth_norm_std": result["fields"]["div_truth_norm_std"],
        "div_mean_field_norm": result["fields"]["div_mean_field_norm"],
    }
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--re", type=int, default=100)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--coarse-tag", type=str, default=None)
    ap.add_argument("--no-taylor-green", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero when any check fails")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")

    res = verify(args.re, args.tag, args.coarse_tag, not args.no_taylor_green)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"verification_cyl_re{int(args.re)}.json"
    retry_io(lambda: out.write_text(json.dumps(res, indent=2)), f"write {out.name}")
    print(json.dumps(res, indent=2))
    logger.info("wrote %s ; all_pass = %s", out, res["all_pass"])
    if args.strict and not res["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
