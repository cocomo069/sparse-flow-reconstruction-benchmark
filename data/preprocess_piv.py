"""Preprocess Dataset A: time-resolved PIV of a turbulent separation bubble.

Reads the raw MATLAB workspace and emits the canonical contract HDF5 through
``preprocess_common.write_dataset``. This is the only place the raw ``.mat`` is touched.

Source
------
Julien Weiss (2019), TU Berlin DepositOnce, DOI 10.14279/depositonce-8447, CC BY 4.0.
The licence requires attribution: cite it if you use the processed file.

Raw layout (verified directly, not taken from the readme)
--------------------------------------------------------
``U_Z0_VER_Run1``, ``V_Z0_VER_Run1``  (386, 133, 3580) float64, axis order (x, y, t), m/s
``axeX_Z0``, ``axeY_Z0``              (386, 133) float64 coordinate grids, mm
Uniform spacing 0.5792 mm in both directions, zero NaN, wall at y index 0.

Pipeline
--------
1. Transpose to (y, x, t), which is the convention of the earlier published analysis of
   this same data, so a discrepancy between the two studies is a real discrepancy rather
   than an axis-order mismatch.
2. Undersample 1:3 in space, as the data provider prescribes, giving 45 x 129.
3. Crop to 44 x 128 for divisibility by the U-Net downsampling factor: drop the topmost
   (free-stream) row and the last (downstream) column. The wall stays at row 0, which
   matters because the no-slip residual is measured there.
4. Hand the physical total velocity to ``write_dataset``, which does the Reynolds
   decomposition, the normalisation and the split.

The temporal mean is computed by ``write_dataset`` over the **training block only**, never
over the whole record, so no test-set information leaks into the normalisation.
"""

from __future__ import annotations

import gc
import logging
import time
from typing import Any

import numpy as np
import scipy.io as sio

import src.paths as paths  # noqa: F401  (import first: disables HDF5 locking, fixes sys.path)
from data.preprocess_common import write_dataset

LOG = logging.getLogger(__name__)

RAW_NAME = "data_tsb.mat"
UNDERSAMPLE = 3
SAMPLING_RATE_HZ = 900.0
U_REF_TUNNEL = 25.0          # tunnel reference velocity quoted by the data provider, m/s
RE_THETA = 5000.0            # momentum-thickness Reynolds number quoted by the provider
DX_RAW_MM = 0.5792


def _normalised_divergence(uv: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Central-difference normalised divergence per snapshot, ``|div u| / |grad u|``.

    Computed inline here only to populate the sidecar for the raw truth. ``src.physics``
    is the single source of truth for every divergence number that enters a result table,
    and the two are cross-checked in ``tests/test_physics.py``.
    """
    u, v = uv[:, 0], uv[:, 1]
    du_dx = np.gradient(u, dx, axis=2)
    dv_dy = np.gradient(v, dy, axis=1)
    du_dy = np.gradient(u, dy, axis=1)
    dv_dx = np.gradient(v, dx, axis=2)
    div = du_dx + dv_dy
    grad_norm = np.sqrt(du_dx**2 + du_dy**2 + dv_dx**2 + dv_dy**2)
    num = np.sqrt((div**2).sum(axis=(1, 2)))
    den = np.sqrt((grad_norm**2).sum(axis=(1, 2)))
    return num / np.maximum(den, 1e-30)


def load_raw() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(uv, x_mm, y_mm)`` with ``uv`` of shape (Nt, 2, Ny, Nx), physical m/s."""
    raw_path = paths.RAW / RAW_NAME
    if not raw_path.exists():
        raise FileNotFoundError(
            f"{raw_path} not found. Download from DOI 10.14279/depositonce-8447 "
            "(CC BY 4.0) and place it there. See data/README.md."
        )

    t0 = time.time()
    coords = sio.loadmat(str(raw_path), variable_names=["axeX_Z0", "axeY_Z0"])
    # (386, 133) -> (133, 386) so rows are y, then undersample and crop.
    x_full = coords["axeX_Z0"].T
    y_full = coords["axeY_Z0"].T
    del coords
    gc.collect()

    x_mm = x_full[0, ::UNDERSAMPLE][:-1].astype(np.float64)      # drop last column -> 128
    y_mm = y_full[::UNDERSAMPLE, 0][:-1].astype(np.float64)      # drop free-stream row -> 44
    x_mm = x_mm - x_mm[0]
    y_mm = y_mm - y_mm[0]

    comps = []
    for var in ("U_Z0_VER_Run1", "V_Z0_VER_Run1"):
        d = sio.loadmat(str(raw_path), variable_names=[var])
        s = d[var]
        del d
        gc.collect()
        s = np.transpose(s, (2, 1, 0))                            # (t, y, x)
        s = s[:, ::UNDERSAMPLE, ::UNDERSAMPLE]
        s = s[:, :-1, :-1]                                        # crop to 44 x 128
        comps.append(np.ascontiguousarray(s, dtype=np.float32))
        del s
        gc.collect()
        LOG.info("loaded %s -> %s", var, comps[-1].shape)

    uv = np.stack(comps, axis=1)                                  # (Nt, 2, Ny, Nx)
    del comps
    gc.collect()
    LOG.info("raw load and crop took %.1f s, uv %s", time.time() - t0, uv.shape)
    return uv, x_mm, y_mm


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    uv, x_mm, y_mm = load_raw()
    nt, _, ny, nx = uv.shape
    dx = float(np.diff(x_mm).mean())
    dy = float(np.diff(y_mm).mean())
    dt = 1.0 / SAMPLING_RATE_HZ
    tvec = (np.arange(nt) * dt).astype(np.float64)

    n_nan = int(np.isnan(uv).sum())
    if n_nan:
        raise ValueError(f"{n_nan} NaNs in the raw PIV; the provider file should have none")

    # The whole plane is valid: the provider has already repaired outliers.
    mask = np.ones((ny, nx), dtype=np.uint8)

    # Diagnostics that go into the sidecar and into docs/results.md.
    mean_field = uv.mean(axis=0)
    u_edge = float(mean_field[0, -1, :].mean())   # mean streamwise speed on the top row
    wall_speed = float(np.sqrt(mean_field[0, 0, :] ** 2 + mean_field[1, 0, :] ** 2).mean())

    sample = np.linspace(0, nt - 1, 200).astype(int)
    div_raw = _normalised_divergence(uv[sample], dx, dy)
    div_mean_field = float(_normalised_divergence(mean_field[None], dx, dy)[0])

    LOG.info("measured plane-top mean u = %.3f m/s (tunnel reference is %.1f)", u_edge, U_REF_TUNNEL)
    LOG.info("raw truth normalised divergence: mean %.4f  std %.4f", div_raw.mean(), div_raw.std())
    LOG.info("mean-field normalised divergence: %.4f", div_mean_field)

    provenance: dict[str, Any] = {
        "source": "Julien Weiss (2019), time-resolved PIV of a turbulent separation bubble",
        "doi": "10.14279/depositonce-8447",
        "licence": "CC BY 4.0",
        "citation": (
            "Weiss, J. (2019). Time-resolved PIV data of a turbulent separation bubble. "
            "TU Berlin DepositOnce. https://doi.org/10.14279/depositonce-8447"
        ),
        "access_date": "2026-09-03",
        "facility": "boundary-layer wind tunnel, Ecole de technologie superieure, Montreal",
        "measurement": "planar time-resolved PIV, 2D2C, 900 Hz",
        "note": (
            "Redistributed under CC BY 4.0, which requires attribution. The code in this "
            "repository is MIT licensed; this dataset is not."
        ),
    }

    preprocess_log = {
        "raw_shape_xyt": [386, 133, 3580],
        "undersample": UNDERSAMPLE,
        "undersample_rationale": "prescribed by the data provider, and matches the earlier published analysis",
        "grid_after_undersample": [45, 129],
        "crop": "dropped the topmost free-stream row and the last downstream column",
        "grid_after_crop": [int(ny), int(nx)],
        "crop_rationale": "44 x 128 is divisible by the U-Net downsampling factor; the wall stays at row 0",
        "outlier_removal": "none applied: the provider file contains zero NaN and zero missing vectors",
        "nan_count": n_nan,
    }

    stats = {
        "div_truth_norm_mean": float(div_raw.mean()),
        "div_truth_norm_std": float(div_raw.std()),
        "div_mean_field_norm": div_mean_field,
        "wall_residual_truth": wall_speed / U_REF_TUNNEL,
        "u_edge_measured": u_edge,
        "u_ref_note": (
            "u_ref is the 25 m/s tunnel reference quoted by the provider. The freestream at "
            "the top of the measured plane is only about "
            f"{u_edge:.1f} m/s, so any physical scaling should use u_edge_measured instead."
        ),
    }

    verification = {
        "nan_count": {"value": n_nan, "pass": n_nan == 0},
        "uniform_spacing_mm": {
            "dx": dx, "dy": dy, "expected": DX_RAW_MM * UNDERSAMPLE,
            "pass": bool(abs(dx - DX_RAW_MM * UNDERSAMPLE) < 1e-3),
        },
        "wall_at_row_0": {
            "mean_speed_on_wall_row": wall_speed,
            "mean_u_on_top_row": u_edge,
            "pass": bool(wall_speed < u_edge),
        },
        "truth_is_not_divergence_free": {
            "div_truth_norm_mean": float(div_raw.mean()),
            "note": (
                "Expected and important. Planar PIV of a three-dimensional flow omits the "
                "out-of-plane derivative, and differentiation amplifies vector noise. Every "
                "divergence number reported for this dataset is printed next to this value."
            ),
        },
    }

    out = write_dataset(
        name="piv_tsb",
        uv=uv,
        x=x_mm,
        y=y_mm,
        time=tvec,
        mask=mask,
        dx=dx,
        dy=dy,
        dt=dt,
        periodic=(False, False),
        length_unit="mm",
        velocity_unit="m/s",
        time_unit="s",
        u_ref=U_REF_TUNNEL,
        reynolds=RE_THETA,
        wall_row=0,
        provenance=provenance,
        verification=verification,
        preprocess_log=preprocess_log,
        stats=stats,
    )
    LOG.info("wrote %s", out)


if __name__ == "__main__":
    main()
