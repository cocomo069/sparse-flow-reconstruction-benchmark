"""Generate the cylinder wake datasets (`cyl_re100`, `cyl_re200`).

Three stages, selectable with ``--stage``:

``solve``
    Integrate the 2D Navier-Stokes equations past the transient, then record
    box-averaged snapshots on the benchmark region of interest. The full
    solver state is checkpointed periodically so an interrupted run resumes
    with ``--stage solve`` (resume is automatic when a checkpoint exists).

``pack``
    Assemble the recorded snapshots and the force history into
    ``data/raw/cylinder_re<RE>_raw.npz``.

``write``
    Hand the raw arrays to ``preprocess_common.write_dataset`` to produce the
    contract HDF5. Skipped with a warning if that module does not exist yet.

Example
-------
    python generate_cylinder.py --re 100 --stage all
    python generate_cylinder.py --re 100 --dx 0.0625 --tag coarse --t-end 250 --stage solve
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solvers.ns2d_projection import NS2DChannel  # noqa: E402

logger = logging.getLogger("generate_cylinder")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# benchmark region of interest, in diameters, cylinder centred at the origin
ROI = (-2.0, 10.0, -2.0, 2.0)
ROI_SPACING = 1.0 / 16.0

# domain of the production runs
DOMAIN = (-8.0, 24.0, -8.0, 8.0)


# --------------------------------------------------------------------------
def build_solver(re: float, dx: float, dt: float, eta: float, workers: int,
                 domain: Tuple[float, float, float, float] = DOMAIN) -> NS2DChannel:
    xmin, xmax, ymin, ymax = domain
    nx = int(round((xmax - xmin) / dx))
    ny = int(round((ymax - ymin) / dx))

    def v_kick(yf: np.ndarray, t: float):
        # symmetry breaking, active only for t in [0, 5]
        if t < 5.0:
            return 0.05 * np.sin(np.pi * t / 5.0)
        return 0.0

    s = NS2DChannel(
        nx=nx, ny=ny, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax,
        nu=1.0 / re, dt=dt, body_radius=0.5, body_center=(0.0, 0.0), eta=eta,
        U_inf=1.0, outflow="convective", inflow_v=v_kick, u_conv=1.0,
        workers=workers,
    )
    return s


def roi_indices(s: NS2DChannel, factor: int):
    i0 = int(round((ROI[0] - s.xmin) / s.dx))
    i1 = int(round((ROI[1] - s.xmin) / s.dx))
    j0 = int(round((ROI[2] - s.ymin) / s.dy))
    j1 = int(round((ROI[3] - s.ymin) / s.dy))
    if (i1 - i0) % factor or (j1 - j0) % factor:
        raise ValueError("region of interest is not divisible by the averaging factor")
    return i0, i1, j0, j1


def roi_grid(factor: int, dx: float):
    h = factor * dx
    nx_r = int(round((ROI[1] - ROI[0]) / h))
    ny_r = int(round((ROI[3] - ROI[2]) / h))
    x = ROI[0] + (np.arange(nx_r) + 0.5) * h
    y = ROI[2] + (np.arange(ny_r) + 0.5) * h
    return x, y


def resample(s: NS2DChannel, factor: int, idx) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Box-average cell-centre fields onto the benchmark grid."""
    i0, i1, j0, j1 = idx
    uc, vc = s.centred_velocity()
    ny_r = (j1 - j0) // factor
    nx_r = (i1 - i0) // factor
    out = []
    for a in (uc, vc, s.p):
        b = a[j0:j1, i0:i1].reshape(ny_r, factor, nx_r, factor)
        out.append(b.mean(axis=(1, 3)).astype(np.float32))
    return out[0], out[1], out[2]


# --------------------------------------------------------------------------
def retry_io(fn, what: str, attempts: int = 8, base_delay: float = 0.5, fatal: bool = True):
    """Run a file-writing callable, retrying transient Windows file locks.

    On this machine an antivirus scanner or the search indexer intermittently holds a
    freshly written file open, which surfaces as ``PermissionError`` (WinError 5 or 32)
    or ``OSError`` from ``os.replace``, ``write_text`` or ``np.savez``. Every file write
    in a long-running loop retries with exponential backoff. With ``fatal=False`` the
    caller keeps going after the last attempt instead of losing hours of compute.
    """
    delay = base_delay
    for attempt in range(attempts):
        try:
            return fn()
        except (PermissionError, OSError) as exc:
            if attempt == attempts - 1:
                if fatal:
                    raise
                logger.warning("could not %s after %d attempts (%s); continuing",
                               what, attempts, exc)
                return None
            time.sleep(delay)
            delay = min(delay * 2.0, 8.0)
    return None


def _atomic_savez(path: Path, **kw) -> None:
    """Write a checkpoint atomically, tolerating transient Windows file locks.

    ``os.replace`` raises ``PermissionError`` (WinError 5 or 32) when the destination is
    momentarily held open by another process, which on Windows routinely means an
    antivirus scanner or the search indexer touching the file we have just written. A
    multi-hour solve must not die because a scanner happened to be reading a 23 MB npz at
    the wrong instant, so retry with backoff, and if the replace still will not go
    through, keep the temporary file and carry on rather than losing the run: the next
    checkpoint will succeed, and a stale checkpoint is recoverable while a dead solve is
    four hours of wasted compute.
    """
    tmp = path.with_name(path.stem + "_tmp.npz")   # np.savez forces the .npz suffix
    np.savez(tmp, **kw)
    delay = 0.5
    for attempt in range(8):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 7:
                logger.warning(
                    "could not replace %s after 8 attempts (Windows file lock); leaving "
                    "the checkpoint at %s and continuing", path, tmp
                )
                return
            time.sleep(delay)
            delay = min(delay * 2.0, 8.0)


def solve(args) -> Path:
    outdir = RAW / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = outdir / "ckpt.npz"

    factor = int(round(ROI_SPACING / args.dx))
    if factor < 1:
        raise ValueError("dx is coarser than the benchmark spacing")
    s = build_solver(args.re, args.dx, args.dt, args.eta, args.workers)
    idx = roi_indices(s, factor)
    x_r, y_r = roi_grid(factor, args.dx)
    ny_r, nx_r = y_r.size, x_r.size

    n_pre = int(round(args.t_start / args.dt))
    n_total = n_pre + args.n_snap * args.snap_every
    logger.info("grid %d x %d, dt %.5g, factor %d, ROI %d x %d, %d steps total",
                s.nx, s.ny, args.dt, factor, ny_r, nx_r, n_total)

    # memmapped snapshot store
    stores = {}
    for key in ("u", "v", "p"):
        f = outdir / f"snaps_{key}.npy"
        mode = "r+" if (f.exists() and not args.restart) else "w+"
        stores[key] = retry_io(
            lambda f=f, mode=mode: np.lib.format.open_memmap(
                f, mode=mode, dtype=np.float32, shape=(args.n_snap, ny_r, nx_r)),
            f"open the snapshot store {f.name}")

    forces = np.zeros((n_total, 3), dtype=np.float64)
    n_saved = 0
    if ckpt_path.exists() and not args.restart:
        # `np.load` on an .npz returns a lazy NpzFile that keeps the zip handle open.
        # Holding it for the life of the run makes the process block its own
        # `os.replace` of ckpt.npz on Windows, so every later checkpoint fails. Read
        # everything out and close it immediately.
        with np.load(ckpt_path, allow_pickle=False) as d:
            state = {k: np.array(d[k]) for k in d.files}
        s.load_state_dict(state)
        n_saved = int(state["n_saved"])
        nf = int(state["n_forces"])
        forces[:nf] = state["forces"][:nf]
        del state
        logger.info("resumed at step %d (t = %.3f), %d snapshots saved", s.nstep, s.t, n_saved)
    else:
        s.set_uniform_flow()
        logger.info("fresh start")

    t_wall0 = time.time()
    step0 = s.nstep
    max_cfl = 0.0
    while s.nstep < n_total:
        cd, cl = s.step()
        forces[s.nstep - 1] = (s.t, cd, cl)

        if s.nstep % 50 == 0:
            c = s.cfl()
            max_cfl = max(max_cfl, c)
            if c > 0.9:
                _atomic_savez(ckpt_path, n_saved=np.array(n_saved),
                              n_forces=np.array(s.nstep), forces=forces,
                              **s.state_dict())
                raise RuntimeError(f"CFL {c:.3f} exceeded at step {s.nstep}")
            if s.max_speed() > 10.0:
                _atomic_savez(ckpt_path, n_saved=np.array(n_saved),
                              n_forces=np.array(s.nstep), forces=forces,
                              **s.state_dict())
                raise RuntimeError(f"blow-up: max speed {s.max_speed():.3f}")

        if s.nstep > n_pre and (s.nstep - n_pre) % args.snap_every == 0 and n_saved < args.n_snap:
            uu, vv, pp = resample(s, factor, idx)
            stores["u"][n_saved] = uu
            stores["v"][n_saved] = vv
            stores["p"][n_saved] = pp
            n_saved += 1

        if s.nstep % args.log_every == 0:
            el = time.time() - t_wall0
            done = s.nstep - step0
            rate = done / max(el, 1e-9)
            eta_s = (n_total - s.nstep) / max(rate, 1e-9)
            logger.info(
                "step %7d/%d  t %8.2f  %.1f%%  %.1f min elapsed, %.1f min left"
                "  Cd %.4f Cl %+.4f  CFL %.3f  snaps %d",
                s.nstep, n_total, s.t, 100.0 * s.nstep / n_total, el / 60.0, eta_s / 60.0,
                cd, cl, s.cfl(), n_saved)

        if s.nstep % args.ckpt_every == 0:
            for st in stores.values():
                retry_io(st.flush, "flush the snapshot store", fatal=False)
            _atomic_savez(ckpt_path, n_saved=np.array(n_saved),
                          n_forces=np.array(s.nstep), forces=forces, **s.state_dict())

    for st in stores.values():
        retry_io(st.flush, "flush the snapshot store", fatal=False)
    _atomic_savez(ckpt_path, n_saved=np.array(n_saved), n_forces=np.array(s.nstep),
                  forces=forces, **s.state_dict())
    meta = dict(re=args.re, dx=args.dx, dt=args.dt, eta=args.eta, nx=s.nx, ny=s.ny,
                t_start=args.t_start, snap_every=args.snap_every, n_snap=args.n_snap,
                n_saved=n_saved, factor=factor, domain=list(DOMAIN), roi=list(ROI),
                max_cfl=max_cfl, max_div=s.max_divergence(),
                wall_s=time.time() - t_wall0, steps_run=s.nstep - step0,
                pressure_scheme=s.pressure_scheme)
    meta_path = outdir / "solve_meta.json"
    retry_io(lambda: meta_path.write_text(json.dumps(meta, indent=2)),
             f"write {meta_path.name}")
    logger.info("solve finished: %d snapshots, %.2f h wall, max div %.2e",
                n_saved, (time.time() - t_wall0) / 3600.0, s.max_divergence())
    return outdir


# --------------------------------------------------------------------------
def pack(args) -> Path:
    outdir = RAW / args.tag
    meta = json.loads((outdir / "solve_meta.json").read_text())
    with np.load(outdir / "ckpt.npz", allow_pickle=False) as d:
        n_saved = int(d["n_saved"])
        nf = int(d["n_forces"])
        forces = np.array(d["forces"][:nf])

    factor = meta["factor"]
    x_r, y_r = roi_grid(factor, meta["dx"])
    u = np.load(outdir / "snaps_u.npy", mmap_mode="r")[:n_saved]
    v = np.load(outdir / "snaps_v.npy", mmap_mode="r")[:n_saved]
    p = np.load(outdir / "snaps_p.npy", mmap_mode="r")[:n_saved]

    X, Y = np.meshgrid(x_r, y_r, indexing="xy")
    mask = ((X**2 + Y**2) >= 0.25).astype(np.uint8)

    dt_snap = meta["dt"] * meta["snap_every"]
    t0 = meta["t_start"] + dt_snap
    time_arr = (t0 + dt_snap * np.arange(n_saved)).astype(np.float32)

    out = RAW / f"cylinder_re{int(args.re)}_raw.npz"
    logger.info("packing %d snapshots into %s", n_saved, out)
    retry_io(lambda: np.savez(
        out,
        u=np.asarray(u), v=np.asarray(v), pressure=np.asarray(p),
        x=x_r.astype(np.float32), y=y_r.astype(np.float32),
        mask=mask, time=time_arr,
        dt_snapshot=np.float64(dt_snap), nu=np.float64(1.0 / args.re),
        Re=np.float64(args.re), U_inf=np.float64(1.0), D=np.float64(1.0),
        force_t=forces[:, 0], force_cd=forces[:, 1], force_cl=forces[:, 2],
        solver_dt=np.float64(meta["dt"]), solver_dx=np.float64(meta["dx"]),
        t_start=np.float64(meta["t_start"]),
    ), f"write {out.name}")
    logger.info("wrote %s (%.0f MB)", out, out.stat().st_size / 1e6)
    return out


# --------------------------------------------------------------------------
def write_contract(args) -> Optional[Path]:
    """Final stage: emit the contract HDF5 through preprocess_common."""
    try:
        from preprocess_common import write_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on the preprocessing module
        logger.warning("preprocess_common.write_dataset unavailable (%s); "
                       "the raw .npz is complete, run --stage write later", exc)
        return None

    raw = np.load(RAW / f"cylinder_re{int(args.re)}_raw.npz")
    name = f"cyl_re{int(args.re)}"
    uv = np.stack([raw["u"], raw["v"]], axis=1).astype(np.float32)   # (Nt, 2, Ny, Nx)
    mask = raw["mask"]
    x = raw["x"] - raw["x"][0]      # contract: x[0] = y[0] = 0
    y = raw["y"] - raw["y"][0]
    dx = float(x[1] - x[0])

    ver_path = ROOT / "results" / f"verification_{name}.json"
    verification = json.loads(ver_path.read_text()) if ver_path.exists() else {}
    stats = verification.get("stats", {})

    provenance = {
        "generator": "data/generate_cylinder.py",
        "solver": "data/solvers/ns2d_projection.py",
        "solver_params": {
            "scheme": "MAC fractional step, AB2 explicit, rotational incremental "
                      "pressure correction",
            "domain": list(DOMAIN),
            "dx": float(raw["solver_dx"]),
            "dt": float(raw["solver_dt"]),
            "eta": args.eta,
            "reynolds": float(raw["Re"]),
            "penalisation": "Brinkman, implicit diagonal, sharp chi, u_body = 0",
            "poisson": "all-Neumann, scipy.fft.dctn type 2",
            "outflow": "convective U_c = 1 with global flux correction",
            "t_start": float(raw["t_start"]),
            "roi": list(ROI),
            "roi_spacing": ROI_SPACING,
            "cylinder_centre_in_roi_coords": [float(-ROI[0]), float(-ROI[2])],
        },
    }
    preprocess_log = {
        "resample": "cell-centre velocities box-averaged 2x2 from the 1/32 solver grid",
        "roi": list(ROI),
        "coordinate_shift": "x and y shifted so that x[0] = y[0] = 0; the cylinder "
                            f"centre sits at ({-ROI[0]:.4f}, {-ROI[2]:.4f}) in these "
                            "coordinates",
    }

    out = write_dataset(
        name=name,
        uv=uv,
        x=x, y=y,
        time=raw["time"],
        mask=mask,
        dx=dx, dy=dx, dt=float(raw["dt_snapshot"]),
        periodic=(False, False),
        length_unit="D", velocity_unit="U_inf", time_unit="D/U_inf",
        u_ref=1.0, reynolds=float(raw["Re"]), wall_row=-1,
        provenance=provenance,
        verification=verification,
        preprocess_log=preprocess_log,
        stats=stats,
        pressure=raw["pressure"],
    )
    logger.info("wrote contract dataset %s", out)
    return out


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--re", type=float, default=100.0)
    ap.add_argument("--dx", type=float, default=1.0 / 32.0)
    ap.add_argument("--dt", type=float, default=0.008)
    ap.add_argument("--eta", type=float, default=1e-3)
    ap.add_argument("--t-start", type=float, default=150.0)
    ap.add_argument("--n-snap", type=int, default=3200)
    ap.add_argument("--snap-every", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--tag", type=str, default=None,
                    help="subdirectory of data/raw (default cyl_re<RE>)")
    ap.add_argument("--restart", action="store_true", help="ignore any checkpoint")
    ap.add_argument("--stage", choices=["all", "solve", "pack", "write"], default="all")
    args = ap.parse_args()
    if args.tag is None:
        args.tag = f"cyl_re{int(args.re)}"

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(message)s")
    if args.stage in ("all", "solve"):
        solve(args)
    if args.stage in ("all", "pack"):
        pack(args)
    if args.stage in ("all", "write"):
        write_contract(args)


if __name__ == "__main__":
    main()
