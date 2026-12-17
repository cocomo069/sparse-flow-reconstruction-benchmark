"""The only writer of ``data/processed/<name>.h5`` and ``<name>.json``.

Implements the canonical data contract:

* axis order ``(t, c, y, x)``, C-order, ``c = 0`` is u and ``c = 1`` is v;
* the split rule (70 percent train, 10 percent val, a 50 snapshot gap
  between consecutive blocks, the remainder is test);
* the bit-reversed ``test_diff`` ordering, so that any prefix (32, 16, 8, 4)
  is still evenly spread over the test block;
* train-block-only mean, per-component scale and per-pixel ``aux/local_rms`` with the
  0.1 x global RMS floor;
* every required root attribute and the full JSON sidecar.

Nothing else in the project writes these files, and only ``src.datasets.load_dataset``
reads them.

Run directly for a quick look at the split layout of a given snapshot count:

    python data/preprocess_common.py --nt 3580
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

# Make `src.*` importable when this file is run as `python data/preprocess_common.py`.
_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from src.paths import processed_h5, processed_json, version  # noqa: E402  (sets HDF5 env)

import numpy as np  # noqa: E402
import h5py  # noqa: E402

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Contract constants
# --------------------------------------------------------------------------------------

CONTRACT_VERSION: int = 1
AXIS_ORDER: str = "t,c,y,x"
COMPONENTS: tuple[str, str] = ("u", "v")

TRAIN_FRAC: float = 0.70
VAL_FRAC: float = 0.10
SPLIT_GAP: int = 50
N_TEST_DIFF: int = 64
N_GALLERY: int = 4
LOCAL_RMS_FLOOR_FRAC: float = 0.1
CHUNK_T: int = 64

DATASET_NAMES: tuple[str, ...] = (
    "piv_tsb",
    "cyl_re100",
    "cyl_re200",
    "kolm_re40",
    "synthetic",
)

#: Smallest snapshot count for which the split rule leaves at least 64 test snapshots.
MIN_NT: int = 820

_STATS_KEYS: tuple[str, ...] = (
    "div_truth_norm_mean",
    "div_truth_norm_std",
    "div_truth_leray_mean",
    "div_mean_field_norm",
    "wall_residual_truth",
    "energy_first_10_modes_frac",
)


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------


def split_indices(Nt: int) -> dict[str, np.ndarray]:
    """Train / val / test index blocks.

    ``n_train = floor(0.70 Nt)``, ``n_val = floor(0.10 Nt)``, gap ``g = 50`` snapshots
    between consecutive blocks, ``test = [n_train + n_val + 2 g, Nt)``. Never random
    frames. Concretely: PIV 3580 gives train [0, 2506), val [2556, 2914), test
    [2964, 3580); cylinder 3200 gives [0, 2240), [2290, 2610), [2660, 3200); Kolmogorov
    4000 gives [0, 2800), [2850, 3250), [3300, 4000).
    """
    Nt = int(Nt)
    n_train = int(math.floor(TRAIN_FRAC * Nt))
    n_val = int(math.floor(VAL_FRAC * Nt))
    train_stop = n_train
    val_start = n_train + SPLIT_GAP
    val_stop = val_start + n_val
    test_start = n_train + n_val + 2 * SPLIT_GAP
    if test_start >= Nt:
        raise ValueError(
            f"Nt = {Nt} is too small for the split rule: "
            f"the test block would start at {test_start} >= Nt. "
            f"Use Nt >= {MIN_NT} (which leaves at least {N_TEST_DIFF} test snapshots)."
        )
    return {
        "train": np.arange(0, train_stop, dtype=np.int32),
        "val": np.arange(val_start, val_stop, dtype=np.int32),
        "test": np.arange(test_start, Nt, dtype=np.int32),
    }


def bit_reversed_permutation(n: int) -> np.ndarray:
    """Bit-reversal permutation of ``0 .. n-1``; ``n`` must be a power of two."""
    bits = int(round(math.log2(n)))
    if 2**bits != n:
        raise ValueError(f"bit_reversed_permutation needs a power of two, got {n}")
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def bit_reversed_test_diff(test_idx: np.ndarray, n: int = N_TEST_DIFF) -> np.ndarray:
    """``n`` evenly spaced test indices, stored in bit-reversed order.

    The bit reversal is what gives the prefix property: the first 32 entries are every
    second evenly spaced position, the first 16 every fourth, and so on, so a truncated
    diffusion evaluation still covers the whole test block, and a later top-up from 32 to
    64 snapshots reuses the first 32 with no waste.
    """
    test_idx = np.asarray(test_idx)
    n_test = test_idx.size
    if n_test < n:
        raise ValueError(f"test block has {n_test} snapshots, need at least {n}")
    base_pos = np.rint(np.linspace(0.0, n_test - 1.0, n)).astype(np.int64)
    if np.unique(base_pos).size != n:
        raise ValueError("evenly spaced test_diff positions are not unique")
    ordered = base_pos[bit_reversed_permutation(n)]
    return test_idx[ordered].astype(np.int32)


# --------------------------------------------------------------------------------------
# Normalisation statistics
# --------------------------------------------------------------------------------------


def compute_norm_stats(
    uv: np.ndarray,
    mask: np.ndarray,
    train_idx: np.ndarray,
    block: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train-block mean, per-component scale and per-pixel local RMS, in physical units.

    Parameters
    ----------
    uv
        ``(Nt, 2, Ny, Nx)`` physical velocity field (total velocity, not fluctuation).
    mask
        ``(Ny, Nx)``, nonzero where the pixel is valid.
    train_idx
        Indices of the train block. Mean and both RMS quantities use this block only
        (root attribute ``mean_block = "train"``).

    Returns
    -------
    mean : ``(2, Ny, Nx)`` float64
        Temporal mean over the train block.
    scale : ``(2,)`` float64
        Per-component standard deviation of the fluctuation over the train block and the
        valid pixels. The fluctuation has zero temporal mean per pixel by construction, so
        this is also the global RMS of that component.
    local_rms : ``(2, Ny, Nx)`` float64
        Per-pixel RMS of the fluctuation over the train block, floored at
        ``0.1 x scale[c]``: without the floor the cylinder
        free stream would get essentially zero measurement noise).
    """
    train_idx = np.asarray(train_idx, dtype=np.int64)
    valid = np.asarray(mask).astype(bool)
    n_train = train_idx.size
    n_valid = int(valid.sum())
    if n_train == 0:
        raise ValueError("empty train block")
    if n_valid == 0:
        raise ValueError("mask has no valid pixels")

    Ny, Nx = uv.shape[-2:]
    acc = np.zeros((2, Ny, Nx), dtype=np.float64)
    for s in range(0, n_train, block):
        chunk = np.asarray(uv[train_idx[s : s + block]], dtype=np.float64)
        acc += chunk.sum(axis=0)
    mean = acc / float(n_train)

    sq = np.zeros((2, Ny, Nx), dtype=np.float64)
    for s in range(0, n_train, block):
        chunk = np.asarray(uv[train_idx[s : s + block]], dtype=np.float64) - mean
        sq += np.einsum("tcyx,tcyx->cyx", chunk, chunk)

    local_rms = np.sqrt(sq / float(n_train))
    scale = np.sqrt(sq[:, valid].sum(axis=1) / float(n_train * n_valid))
    if not np.all(scale > 0):
        raise ValueError(f"non-positive component scale {scale}, the field is constant")
    floor = LOCAL_RMS_FLOOR_FRAC * scale
    local_rms = np.maximum(local_rms, floor[:, None, None])
    return mean, scale, local_rms


# --------------------------------------------------------------------------------------
# Writer
# --------------------------------------------------------------------------------------


def file_sha256(path: Path, block: int = 1 << 20) -> str:
    """sha256 of a file, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"{type(obj)!r} is not JSON serialisable")


def _check_uniform(v: np.ndarray, name: str, rtol: float = 1e-5) -> float:
    v = np.asarray(v, dtype=np.float64)
    if v.size < 2:
        return 1.0
    d = np.diff(v)
    step = float(d.mean())
    if step == 0.0:
        raise ValueError(f"{name} has zero spacing")
    if np.max(np.abs(d - step)) > rtol * abs(step):
        raise ValueError(f"{name} is not uniformly spaced within {rtol} relative")
    return step


def write_dataset(
    name: str,
    uv: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    time: np.ndarray,
    mask: np.ndarray,
    dx: float,
    dy: float,
    dt: float,
    periodic: tuple[bool, bool],
    length_unit: str,
    velocity_unit: str,
    time_unit: str,
    u_ref: float,
    reynolds: float,
    wall_row: int = -1,
    provenance: Mapping[str, Any] | None = None,
    verification: Mapping[str, Any] | None = None,
    preprocess_log: Mapping[str, Any] | None = None,
    stats: Mapping[str, Any] | None = None,
    pressure: np.ndarray | None = None,
    extra_aux: Mapping[str, np.ndarray] | None = None,
    extra_aux_attrs: Mapping[str, Mapping[str, Any]] | None = None,
    root: Path | None = None,
    path: Path | None = None,
    overwrite: bool = True,
    block: int = 256,
) -> Path:
    """Write ``<name>.h5`` and ``<name>.json`` in the canonical data contract.

    Parameters
    ----------
    name
        Dataset name, one of ``piv_tsb``, ``cyl_re100``, ``cyl_re200``, ``kolm_re40``,
        ``synthetic`` (other names are allowed but logged as non-canonical, which is what
        unit tests writing into a temporary directory use).
    uv
        ``(Nt, 2, Ny, Nx)`` **physical, total** velocity, C-order. The mean subtraction and
        the normalisation happen here; callers never pre-normalise.
    x, y, time
        ``(Nx,)``, ``(Ny,)``, ``(Nt,)`` physical coordinates and snapshot times. ``x`` and
        ``y`` must be uniformly spaced within 1e-5 relative and, except for a periodic
        dataset where the origin is arbitrary, start at 0.
    mask
        ``(Ny, Nx)``, 1 valid, 0 invalid. Masked pixels are written as exactly 0 in
        ``/fluct``.
    periodic
        ``(periodic_y, periodic_x)``, matching ``FlowDataset.periodic``.
    wall_row
        Row index of the wall, or -1 when the dataset has none.
    provenance, verification, preprocess_log, stats
        Sidecar sections. ``stats`` keys that the caller does not supply are
        written as null, so downstream code can rely on the keys existing.
    pressure
        Optional ``(Nt, Ny, Nx)`` field (cylinder only).
    extra_aux, extra_aux_attrs
        Optional additional arrays written under ``/aux/<key>`` and attributes attached to
        the containing group. Used by ``src.datasets.make_synthetic_dataset`` to ship the
        exact analytic ground truth of the synthetic fixture inside the file.
    root, path
        Destination. By default ``<ROOT>/data/processed/<name>.h5``; ``root`` moves the
        project root (tests), ``path`` overrides the file path outright.

    Returns
    -------
    Path
        The HDF5 file that was written. The JSON sidecar sits next to it.
    """
    uv = np.asarray(uv)
    if uv.ndim != 4 or uv.shape[1] != 2:
        raise ValueError(f"uv must be (Nt, 2, Ny, Nx), got {uv.shape}")
    Nt, _, Ny, Nx = (int(v) for v in uv.shape)

    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    time = np.asarray(time, dtype=np.float64).ravel()
    if x.size != Nx or y.size != Ny or time.size != Nt:
        raise ValueError(
            f"coordinate sizes {x.size, y.size, time.size} do not match {(Nx, Ny, Nt)}"
        )
    mask_u8 = np.asarray(mask)
    if mask_u8.shape != (Ny, Nx):
        raise ValueError(f"mask must be (Ny, Nx) = {(Ny, Nx)}, got {mask_u8.shape}")
    mask_u8 = (mask_u8 != 0).astype(np.uint8)
    valid = mask_u8.astype(bool)

    step_x = _check_uniform(x, "x")
    step_y = _check_uniform(y, "y")
    if not math.isclose(step_x, float(dx), rel_tol=1e-5, abs_tol=0.0):
        raise ValueError(f"dx = {dx} does not match the x spacing {step_x}")
    if not math.isclose(step_y, float(dy), rel_tol=1e-5, abs_tol=0.0):
        raise ValueError(f"dy = {dy} does not match the y spacing {step_y}")
    if Nt > 1:
        step_t = float(np.diff(time).mean())
        if not math.isclose(step_t, float(dt), rel_tol=1e-4, abs_tol=0.0):
            log.warning("dt = %g does not match the mean time step %g", dt, step_t)

    if name not in DATASET_NAMES:
        log.warning("dataset name %r is not one of the canonical names %s", name, DATASET_NAMES)

    splits = split_indices(Nt)
    td = bit_reversed_test_diff(splits["test"])
    splits["test_diff"] = td
    splits["gallery"] = td[:N_GALLERY].astype(np.int32)

    mean, scale, local_rms = compute_norm_stats(uv, mask_u8, splits["train"], block=block)
    log.info(
        "%s: Nt=%d Ny=%d Nx=%d, train %d, val %d, test %d, scale=%s",
        name,
        Nt,
        Ny,
        Nx,
        splits["train"].size,
        splits["val"].size,
        splits["test"].size,
        np.array2string(scale, precision=4),
    )

    out = Path(path) if path is not None else processed_h5(name, root)
    side = out.with_suffix(".json") if path is not None else processed_json(name, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not overwrite:
        raise FileExistsError(out)

    mean32 = mean.astype(np.float32)
    scale32 = scale.astype(np.float32)
    inv_scale = (1.0 / scale).astype(np.float64)

    with h5py.File(out, "w") as f:
        f.create_dataset(
            "fluct",
            shape=(Nt, 2, Ny, Nx),
            dtype=np.float32,
            chunks=(min(CHUNK_T, Nt), 2, Ny, Nx),
        )
        for s in range(0, Nt, block):
            e = min(s + block, Nt)
            chunk = np.asarray(uv[s:e], dtype=np.float64) - mean
            chunk *= inv_scale[None, :, None, None]
            chunk *= valid[None, None, :, :]
            f["fluct"][s:e] = chunk.astype(np.float32)

        f.create_dataset("mean", data=mean32)
        f.create_dataset("scale", data=scale32)
        f.create_dataset("mask", data=mask_u8)
        f.create_dataset("x", data=x.astype(np.float32))
        f.create_dataset("y", data=y.astype(np.float32))
        f.create_dataset("time", data=time.astype(np.float32))

        aux = f.create_group("aux")
        aux.create_dataset("local_rms", data=local_rms.astype(np.float32))
        if extra_aux:
            for key, arr in extra_aux.items():
                aux.create_dataset(key, data=np.asarray(arr))
        if extra_aux_attrs:
            for group_key, attrs in extra_aux_attrs.items():
                grp = aux.require_group(group_key) if group_key else aux
                for k, v in attrs.items():
                    grp.attrs[k] = v

        sp = f.create_group("splits")
        for key in ("train", "val", "test", "test_diff", "gallery"):
            sp.create_dataset(key, data=np.asarray(splits[key], dtype=np.int32))

        if pressure is not None:
            pressure = np.asarray(pressure)
            if pressure.shape != (Nt, Ny, Nx):
                raise ValueError(f"pressure must be {(Nt, Ny, Nx)}, got {pressure.shape}")
            f.create_dataset(
                "pressure",
                data=pressure.astype(np.float32),
                chunks=(min(CHUNK_T, Nt), Ny, Nx),
            )

        attrs = root_attributes(
            name=name,
            Nt=Nt,
            Ny=Ny,
            Nx=Nx,
            dx=dx,
            dy=dy,
            dt=dt,
            length_unit=length_unit,
            velocity_unit=velocity_unit,
            time_unit=time_unit,
            periodic=periodic,
            u_ref=u_ref,
            reynolds=reynolds,
            wall_row=wall_row,
        )
        for k, v in attrs.items():
            if k == "components":
                f.attrs.create("components", list(v), dtype=h5py.string_dtype())
            else:
                f.attrs[k] = v

    sha = file_sha256(out)
    sidecar: dict[str, Any] = dict(attrs)
    sidecar["components"] = list(COMPONENTS)
    sidecar["provenance"] = dict(provenance or {})
    sidecar["verification"] = dict(verification or {})
    sidecar["preprocess_log"] = dict(preprocess_log or {})
    merged_stats = {k: None for k in _STATS_KEYS}
    merged_stats.update(dict(stats or {}))
    sidecar["stats"] = merged_stats
    sidecar["splits"] = {
        "train": [int(splits["train"][0]), int(splits["train"][-1]) + 1],
        "val": [int(splits["val"][0]), int(splits["val"][-1]) + 1],
        "test": [int(splits["test"][0]), int(splits["test"][-1]) + 1],
        "gap": SPLIT_GAP,
        "n_train": int(splits["train"].size),
        "n_val": int(splits["val"].size),
        "n_test": int(splits["test"].size),
        "test_diff": [int(v) for v in splits["test_diff"]],
        "gallery": [int(v) for v in splits["gallery"]],
    }
    sidecar["scale"] = [float(v) for v in scale]
    sidecar["file_sha256"] = sha
    sidecar["code_version"] = version()
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(
        json.dumps(sidecar, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
    log.info("wrote %s (%.1f MB) and %s", out, out.stat().st_size / 1e6, side.name)
    return out


def root_attributes(
    name: str,
    Nt: int,
    Ny: int,
    Nx: int,
    dx: float,
    dy: float,
    dt: float,
    length_unit: str,
    velocity_unit: str,
    time_unit: str,
    periodic: Sequence[bool],
    u_ref: float,
    reynolds: float,
    wall_row: int,
) -> dict[str, Any]:
    """The complete set of required root attributes."""
    periodic_y, periodic_x = (bool(periodic[0]), bool(periodic[1]))
    return {
        "name": str(name),
        "contract_version": int(CONTRACT_VERSION),
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "axis_order": AXIS_ORDER,
        "components": list(COMPONENTS),
        "Nt": int(Nt),
        "Ny": int(Ny),
        "Nx": int(Nx),
        "dx": float(dx),
        "dy": float(dy),
        "dt": float(dt),
        "length_unit": str(length_unit),
        "velocity_unit": str(velocity_unit),
        "time_unit": str(time_unit),
        "periodic_x": bool(periodic_x),
        "periodic_y": bool(periodic_y),
        "u_ref": float(u_ref),
        "reynolds": float(reynolds),
        "wall_row": int(wall_row),
        "mean_block": "train",
    }


REQUIRED_ATTRS: tuple[str, ...] = (
    "name",
    "contract_version",
    "created",
    "axis_order",
    "components",
    "Nt",
    "Ny",
    "Nx",
    "dx",
    "dy",
    "dt",
    "length_unit",
    "velocity_unit",
    "time_unit",
    "periodic_x",
    "periodic_y",
    "u_ref",
    "reynolds",
    "wall_row",
    "mean_block",
)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect the canonical split rule.")
    parser.add_argument("--nt", type=int, default=3580, help="snapshot count")
    args = parser.parse_args(argv)
    sp = split_indices(args.nt)
    td = bit_reversed_test_diff(sp["test"])
    log.info("Nt = %d", args.nt)
    for key in ("train", "val", "test"):
        log.info("%-6s [%d, %d)  n = %d", key, sp[key][0], sp[key][-1] + 1, sp[key].size)
    log.info("test_diff[:8] = %s", td[:8].tolist())
    log.info("gallery       = %s", td[:N_GALLERY].tolist())
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(_main())
