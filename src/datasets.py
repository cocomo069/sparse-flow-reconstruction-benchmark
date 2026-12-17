"""Canonical dataset loader and the analytic synthetic fixture.

``load_dataset`` is the only reader of ``data/processed/<name>.h5``. It loads the whole
file into RAM (the contract says files are loaded whole, and every worker process gets its
own copy) and then asserts every loader-side invariant. Those
assertions are the point of this module: they stop a silent contract violation from
poisoning every downstream number.

Conventions repeated here so that nothing has to guess:

* array axis order is ``(t, c, y, x)``, C-order, ``c = 0`` is u and ``c = 1`` is v;
* ``x_flat = x.reshape(2 * Ny * Nx)``; the flat index of component ``c`` at pixel
  ``(iy, ix)`` is ``c * Ny * Nx + iy * Nx + ix``; ``pix = iy * Nx + ix``;
* ``periodic`` is ordered ``(periodic_y, periodic_x)``;
* ``fluct`` is normalised, ``mean``, ``scale``, ``local_rms`` are physical.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from src.paths import PROCESSED, processed_h5, processed_json  # import sets the HDF5 env

import numpy as np
import h5py

from data.preprocess_common import (  # noqa: E402
    MIN_NT,
    N_GALLERY,
    N_TEST_DIFF,
    REQUIRED_ATTRS,
    SPLIT_GAP,
    split_indices,
    write_dataset,
)

log = logging.getLogger(__name__)

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test", "test_diff", "gallery")

#: Snapshot count used by ``make_synthetic_dataset`` when the requested one is too small
#: for the split rule. See the module note in ``docs/wp0_notes.md``.
SYNTHETIC_NT: int = 960


class ContractError(AssertionError):
    """A dataset file violates the canonical contract."""


# --------------------------------------------------------------------------------------
# FlowDataset
# --------------------------------------------------------------------------------------


@dataclass
class FlowDataset:
    """Everything a method may read about a dataset."""

    name: str
    Nt: int
    Ny: int
    Nx: int
    fluct: np.ndarray  # (Nt, 2, Ny, Nx) float32, normalised, in RAM
    mean: np.ndarray  # (2, Ny, Nx) float32, physical
    scale: np.ndarray  # (2,) float32
    mask: np.ndarray  # (Ny, Nx) bool
    x: np.ndarray  # (Nx,) float32
    y: np.ndarray  # (Ny,) float32
    dx: float
    dy: float
    dt: float
    periodic: tuple[bool, bool]  # (periodic_y, periodic_x)
    wall_row: int | None
    u_ref: float
    local_rms: np.ndarray  # (2, Ny, Nx) physical
    splits: dict[str, np.ndarray]  # 'train','val','test','test_diff','gallery'
    meta: dict = field(default_factory=dict)  # sidecar contents (plus 'synthetic' truth)
    # derived
    valid_pix: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    valid_rows: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))

    # -- derived conveniences ----------------------------------------------------------

    @property
    def Npix(self) -> int:
        """``Ny * Nx``."""
        return self.Ny * self.Nx

    @property
    def n(self) -> int:
        """``2 * Ny * Nx``, the length of a flattened snapshot."""
        return 2 * self.Ny * self.Nx

    @property
    def shape(self) -> tuple[int, int, int]:
        """Snapshot shape ``(2, Ny, Nx)``."""
        return (2, self.Ny, self.Nx)

    @property
    def mask_flat(self) -> np.ndarray:
        """``(Ny * Nx,)`` bool."""
        return self.mask.reshape(-1)

    @property
    def n_valid(self) -> int:
        """Number of valid pixels."""
        return int(self.valid_pix.size)

    @property
    def time(self) -> np.ndarray:
        """``(Nt,)`` snapshot times in physical units."""
        t = self.meta.get("time")
        if t is None:
            return np.arange(self.Nt, dtype=np.float32) * np.float32(self.dt)
        return t

    @property
    def reynolds(self) -> float:
        """Reynolds number from the root attributes (0 when not applicable)."""
        return float(self.meta.get("h5_attrs", {}).get("reynolds", 0.0))


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "SO":
            return [_decode(v) for v in value.tolist()]
        return value
    if isinstance(value, np.generic):
        return value.item()
    return value


def _read_group(grp: h5py.Group) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, item in grp.items():
        if isinstance(item, h5py.Group):
            out[key] = _read_group(item)
        else:
            out[key] = item[()]
    for key, value in grp.attrs.items():
        out[key] = _decode(value)
    return out


_DATASET_CACHE: dict[tuple, "FlowDataset"] = {}
_DATASET_CACHE_MAX: int = 2


def clear_dataset_cache() -> None:
    """Drop the in-process dataset cache. Tests that rewrite a dataset in place need this."""
    _DATASET_CACHE.clear()


def load_dataset(name: str, root: Path | None = None, use_cache: bool = True) -> FlowDataset:
    """Load a processed dataset and assert the full contract.

    Parameters
    ----------
    name
        A canonical dataset name (``piv_tsb``, ``cyl_re100``, ``cyl_re200``, ``kolm_re40``,
        ``synthetic``) resolved to ``<root>/data/processed/<name>.h5``, or a path to an
        ``.h5`` file, which is loaded directly (used by unit tests writing to a tmp dir).
    root
        Alternative project root. ``None`` uses the root derived in ``src.paths``.
    use_cache
        Return the process-local cached object if this dataset has already been loaded.

        This matters a great deal in a sweep. Reading the 161 MB PIV file and re-checking
        every contract invariant costs about 18 seconds, and the sweep runner calls this
        once per cell. Across a few thousand cells that overhead alone dominates the run
        by hours, while the actual linear solve takes milliseconds. The cache is keyed by
        resolved file path, and the returned object must be treated as **read only**:
        ``get_split`` hands back a view for contiguous splits, so anything that needs to
        write into a split must ask for a copy. Pass ``use_cache=False`` to force a fresh
        read, and call ``clear_dataset_cache()`` after rewriting a file in place.

    Raises
    ------
    ContractError
        If any invariant fails, or a required field, dtype or root
        attribute is missing or wrong.
    """
    text = str(name)
    if text.endswith(".h5"):
        h5_path = Path(text)
        json_path = h5_path.with_suffix(".json")
        ds_name = h5_path.stem
    else:
        h5_path = processed_h5(text, root)
        json_path = processed_json(text, root)
        ds_name = text
    if not h5_path.exists():
        raise FileNotFoundError(
            f"processed dataset {ds_name!r} not found at {h5_path}. "
            "Run its preprocessing script, or src/datasets.py --write-synthetic."
        )

    # Key on the file's identity *and* its current mtime and size, so rewriting a dataset
    # invalidates the entry automatically. Keying on the path alone is a trap: a caller that
    # regenerates a dataset in place then reloads it would silently get the previous
    # contents. That is not hypothetical, it broke test isolation the moment the cache was
    # added (one test writes a synthetic dataset with a wall row, the next expects one
    # without, and the second received the first's object).
    stat = h5_path.stat()
    cache_key = (str(h5_path.resolve()), ds_name, stat.st_mtime_ns, stat.st_size)
    if use_cache:
        hit = _DATASET_CACHE.get(cache_key)
        if hit is not None:
            return hit

    with h5py.File(h5_path, "r") as f:
        attrs = {k: _decode(v) for k, v in f.attrs.items()}
        missing = [a for a in REQUIRED_ATTRS if a not in attrs]
        if missing:
            raise ContractError(f"{h5_path.name}: missing root attributes {missing}")
        for path in ("fluct", "mean", "scale", "mask", "x", "y", "time", "aux/local_rms"):
            if path not in f:
                raise ContractError(f"{h5_path.name}: missing dataset /{path}")
        for split in SPLIT_NAMES:
            if f"splits/{split}" not in f:
                raise ContractError(f"{h5_path.name}: missing /splits/{split}")

        _check_dtype(f["fluct"], np.float32, "fluct")
        _check_dtype(f["mean"], np.float32, "mean")
        _check_dtype(f["scale"], np.float32, "scale")
        _check_dtype(f["mask"], np.uint8, "mask")
        _check_dtype(f["x"], np.float32, "x")
        _check_dtype(f["y"], np.float32, "y")
        _check_dtype(f["time"], np.float32, "time")
        _check_dtype(f["aux/local_rms"], np.float32, "aux/local_rms")
        for split in SPLIT_NAMES:
            _check_dtype(f[f"splits/{split}"], np.int32, f"splits/{split}")

        fluct = f["fluct"][()]
        mean = f["mean"][()]
        scale = f["scale"][()]
        mask_u8 = f["mask"][()]
        x = f["x"][()]
        y = f["y"][()]
        time = f["time"][()]
        local_rms = f["aux/local_rms"][()]
        splits = {s: f[f"splits/{s}"][()].astype(np.int64) for s in SPLIT_NAMES}
        aux_extra = {
            key: _read_group(f["aux"][key])
            for key in f["aux"]
            if isinstance(f["aux"][key], h5py.Group)
        }

    Nt, Ny, Nx = int(attrs["Nt"]), int(attrs["Ny"]), int(attrs["Nx"])
    if fluct.shape != (Nt, 2, Ny, Nx):
        raise ContractError(f"fluct shape {fluct.shape} != {(Nt, 2, Ny, Nx)}")
    if mean.shape != (2, Ny, Nx) or scale.shape != (2,):
        raise ContractError(f"mean/scale shapes {mean.shape}, {scale.shape} are wrong")
    if local_rms.shape != (2, Ny, Nx):
        raise ContractError(f"aux/local_rms shape {local_rms.shape} != {(2, Ny, Nx)}")
    if mask_u8.shape != (Ny, Nx):
        raise ContractError(f"mask shape {mask_u8.shape} != {(Ny, Nx)}")
    if x.shape != (Nx,) or y.shape != (Ny,) or time.shape != (Nt,):
        raise ContractError("x, y or time has the wrong length")
    if attrs["axis_order"] != "t,c,y,x":
        raise ContractError(f"axis_order is {attrs['axis_order']!r}, expected 't,c,y,x'")
    if list(attrs["components"]) != ["u", "v"]:
        raise ContractError(f"components is {attrs['components']!r}, expected ['u','v']")
    if attrs["mean_block"] != "train":
        raise ContractError(f"mean_block is {attrs['mean_block']!r}, expected 'train'")

    meta: dict[str, Any] = {}
    if json_path.exists():
        import json

        meta = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        log.warning("sidecar %s is missing; FlowDataset.meta will be minimal", json_path)
    meta["h5_attrs"] = attrs
    meta["time"] = time
    meta["h5_path"] = str(h5_path)
    for key, value in aux_extra.items():
        meta[key] = value

    mask = mask_u8.astype(bool)
    valid_pix = np.flatnonzero(mask.reshape(-1)).astype(np.int64)
    valid_rows = np.concatenate([valid_pix, Ny * Nx + valid_pix]).astype(np.int64)
    wall_row = int(attrs["wall_row"])

    ds = FlowDataset(
        name=str(attrs["name"]),
        Nt=Nt,
        Ny=Ny,
        Nx=Nx,
        fluct=fluct,
        mean=mean,
        scale=scale,
        mask=mask,
        x=x,
        y=y,
        dx=float(attrs["dx"]),
        dy=float(attrs["dy"]),
        dt=float(attrs["dt"]),
        periodic=(bool(attrs["periodic_y"]), bool(attrs["periodic_x"])),
        wall_row=None if wall_row < 0 else wall_row,
        u_ref=float(attrs["u_ref"]),
        local_rms=local_rms,
        splits=splits,
        meta=meta,
        valid_pix=valid_pix,
        valid_rows=valid_rows,
    )
    if "synthetic" in meta and isinstance(meta["synthetic"], dict):
        truth = meta["synthetic"]
        if "modes_phys" in truth:
            truth["modes"] = np.asarray(truth["modes_phys"]) / scale[None, :, None, None]
    check_invariants(ds)
    log.debug(
        "loaded %s: Nt=%d Ny=%d Nx=%d, %d valid pixels", ds.name, Nt, Ny, Nx, ds.n_valid
    )
    if use_cache:
        # Bound the cache: the cylinder datasets are 472 MB each and a sweep worker that
        # touched every dataset would otherwise hold all of them resident. Evicting the
        # oldest entry keeps a worker to roughly one dataset, which is what makes six
        # concurrent workers fit in RAM on this machine.
        while len(_DATASET_CACHE) >= _DATASET_CACHE_MAX:
            _DATASET_CACHE.pop(next(iter(_DATASET_CACHE)))
        _DATASET_CACHE[cache_key] = ds
    return ds


def _check_dtype(dset: h5py.Dataset, dtype: Any, label: str) -> None:
    if dset.dtype != np.dtype(dtype):
        raise ContractError(f"/{label} has dtype {dset.dtype}, expected {np.dtype(dtype)}")


def check_invariants(ds: FlowDataset) -> None:
    """Assert every loader-side invariant.

    * mean of ``fluct`` over the train block is 0 within 1e-3 and the per-component std is
      1 within 1e-2, over valid pixels;
    * masked pixels are exactly 0 in every snapshot;
    * splits are disjoint, each contiguous, with a gap of at least 50 snapshots;
    * ``test_diff`` is a unique subset of ``test`` whose 32-prefix has consecutive gaps
      within a factor 2 of each other, and ``gallery`` is its first 4 entries;
    * ``x`` and ``y`` are uniformly spaced within 1e-5 relative.
    """
    valid = ds.mask
    train = ds.splits["train"]
    block = ds.fluct[train[0] : train[-1] + 1]

    tmean = block.mean(axis=0, dtype=np.float64)[:, valid]
    if np.max(np.abs(tmean)) > 1e-3:
        raise ContractError(
            f"train-block mean of fluct is {np.max(np.abs(tmean)):.3e}, must be < 1e-3"
        )
    ssq = np.zeros(2, dtype=np.float64)
    n_valid = int(valid.sum())
    for s in range(0, block.shape[0], 256):
        sel = block[s : s + 256][:, :, valid].astype(np.float64)
        ssq += np.einsum("tcv,tcv->c", sel, sel)
    std = np.sqrt(ssq / (block.shape[0] * n_valid))
    if np.max(np.abs(std - 1.0)) > 1e-2:
        raise ContractError(f"per-component std over the train block is {std}, must be 1")

    if valid.all():
        pass
    else:
        invalid = ~valid
        bad = np.abs(ds.fluct[:, :, invalid]).max()
        if bad != 0.0:
            raise ContractError(f"masked pixels are not exactly zero (max |fluct| = {bad})")

    for key in ("train", "val", "test"):
        idx = ds.splits[key]
        if idx.size == 0:
            raise ContractError(f"split {key} is empty")
        if not np.array_equal(idx, np.arange(idx[0], idx[0] + idx.size)):
            raise ContractError(f"split {key} is not contiguous and increasing")
    tr, va, te = ds.splits["train"], ds.splits["val"], ds.splits["test"]
    if not (tr[-1] < va[0] and va[-1] < te[0]):
        raise ContractError("splits are not ordered train < val < test")
    for a, b, label in ((tr, va, "train/val"), (va, te, "val/test")):
        gap = int(b[0] - a[-1] - 1)
        if gap < SPLIT_GAP:
            raise ContractError(f"{label} gap is {gap} snapshots, must be >= {SPLIT_GAP}")
    if te[-1] >= ds.Nt:
        raise ContractError("test split runs past Nt")
    for a, b, label in ((tr, va, "train/val"), (va, te, "val/test"), (tr, te, "train/test")):
        if np.intersect1d(a, b).size:
            raise ContractError(f"splits {label} are not disjoint")

    td = ds.splits["test_diff"]
    if td.size != N_TEST_DIFF:
        raise ContractError(f"test_diff has {td.size} entries, expected {N_TEST_DIFF}")
    if np.unique(td).size != td.size:
        raise ContractError("test_diff has duplicate entries")
    if not np.all(np.isin(td, te)):
        raise ContractError("test_diff is not a subset of the test split")
    for prefix in (32, 16, 8, 4):
        pref = np.sort(td[:prefix])
        gaps = np.diff(pref)
        if gaps.min() <= 0:
            raise ContractError(f"test_diff prefix {prefix} is degenerate")
        if gaps.max() > 2 * gaps.min():
            raise ContractError(
                f"test_diff prefix {prefix} is not evenly spread: gaps "
                f"{gaps.min()} to {gaps.max()}"
            )
    gallery = ds.splits["gallery"]
    if gallery.size != N_GALLERY or not np.array_equal(gallery, td[:N_GALLERY]):
        raise ContractError("gallery must be the first 4 entries of test_diff")

    for arr, step, label in ((ds.x, ds.dx, "x"), (ds.y, ds.dy, "y")):
        d = np.diff(np.asarray(arr, dtype=np.float64))
        if d.size and np.max(np.abs(d - step)) > 1e-5 * abs(step):
            raise ContractError(f"{label} is not uniformly spaced within 1e-5 relative")

    if ds.local_rms.min() <= 0:
        raise ContractError("aux/local_rms has non-positive entries (floor not applied)")
    if np.any(ds.scale <= 0):
        raise ContractError("scale has non-positive entries")


# --------------------------------------------------------------------------------------
# Views and conversions
# --------------------------------------------------------------------------------------


def get_split(
    ds: FlowDataset, split: str, n_train: int | None = None, copy: bool = False
) -> np.ndarray:
    """Snapshots of a split as ``(N, 2, Ny, Nx)`` normalised float32.

    ``n_train`` truncates the ``'train'`` split to its first ``n_train`` snapshots and is ignored for the other splits. The result is a view into
    ``ds.fluct`` when the index block is contiguous, unless ``copy`` is True.
    """
    if split not in ds.splits:
        raise KeyError(f"unknown split {split!r}, have {sorted(ds.splits)}")
    idx = ds.splits[split]
    if split == "train" and n_train is not None:
        if n_train <= 0 or n_train > idx.size:
            raise ValueError(f"n_train = {n_train} outside 1..{idx.size}")
        idx = idx[:n_train]
    contiguous = idx.size > 0 and np.array_equal(
        idx, np.arange(idx[0], idx[0] + idx.size)
    )
    if contiguous and not copy:
        return ds.fluct[idx[0] : idx[0] + idx.size]
    return ds.fluct[idx].copy() if copy else ds.fluct[idx]


def to_physical(ds: FlowDataset, xn: np.ndarray) -> np.ndarray:
    """Normalised fluctuation to physical fluctuation: multiply by ``scale``, zero masked.

    The temporal mean is deliberately not added back: every error metric is computed on the fluctuation field in physical units.
    """
    xn = np.asarray(xn)
    if xn.shape[-3:] != (2, ds.Ny, ds.Nx):
        raise ValueError(f"expected (..., 2, {ds.Ny}, {ds.Nx}), got {xn.shape}")
    out = xn * ds.scale.reshape((2, 1, 1)).astype(xn.dtype, copy=False)
    return out * ds.mask


def flatten(x: np.ndarray) -> np.ndarray:
    """``(..., 2, Ny, Nx)`` to ``(..., 2 * Ny * Nx)`` in C-order."""
    x = np.asarray(x)
    if x.ndim < 3:
        raise ValueError(f"expected at least 3 dimensions, got {x.shape}")
    return x.reshape(*x.shape[:-3], -1)


def unflatten(v: np.ndarray, ds: FlowDataset) -> np.ndarray:
    """``(..., 2 * Ny * Nx)`` back to ``(..., 2, Ny, Nx)``."""
    v = np.asarray(v)
    if v.shape[-1] != ds.n:
        raise ValueError(f"expected last axis {ds.n}, got {v.shape}")
    return v.reshape(*v.shape[:-1], 2, ds.Ny, ds.Nx)


# --------------------------------------------------------------------------------------
# Synthetic dataset with a known exact low-rank structure
# --------------------------------------------------------------------------------------


def _wavenumber_pairs(rank: int, Ny: int, Nx: int) -> np.ndarray:
    """Distinct ``(kx, ky)`` integer pairs, ordered by wavenumber magnitude."""
    kmax = 1
    pairs: list[tuple[int, int]] = []
    while len(pairs) < rank:
        kmax += 1
        pairs = [
            (kx, ky)
            for kx in range(0, kmax + 1)
            for ky in range(-kmax, kmax + 1)
            if not (kx == 0 and ky <= 0)
        ]
        pairs.sort(key=lambda kk: (kk[0] ** 2 + kk[1] ** 2, kk[0], kk[1]))
    chosen = np.array(pairs[:rank], dtype=np.int64)
    if chosen[:, 0].max() >= Nx // 2 or np.abs(chosen[:, 1]).max() >= Ny // 2:
        raise ValueError(
            f"rank {rank} needs wavenumbers beyond the Nyquist limit of a {Ny}x{Nx} grid"
        )
    return chosen


def make_synthetic_fields(
    Ny: int = 16,
    Nx: int = 24,
    Nt: int = SYNTHETIC_NT,
    rank: int = 6,
    seed: int = 0,
    noise: float = 0.0,
) -> dict[str, Any]:
    """Build the analytic synthetic flow in memory (no file involved).

    Returns a dict with ``uv`` (physical total velocity), ``modes`` (physical, unmasked),
    ``coeffs_raw`` (the raw time coefficients before train-block centring), ``mask``, the
    coordinates and the wavenumbers. See :func:`make_synthetic_dataset` for the
    construction and the guarantees.
    """
    rng = np.random.default_rng(seed)
    dx = 2.0 * np.pi / Nx
    dy = 2.0 * np.pi / Ny
    x = np.arange(Nx, dtype=np.float64) * dx
    y = np.arange(Ny, dtype=np.float64) * dy
    X, Y = np.meshgrid(x, y, indexing="xy")  # both (Ny, Nx)

    mask = np.ones((Ny, Nx), dtype=np.uint8)
    iy0, ix0 = Ny // 2, Nx // 2
    mask[iy0 : iy0 + 2, ix0 : ix0 + 2] = 0  # a 2x2 hole
    mask[Ny // 4, (3 * Nx) // 4] = 0  # and one isolated invalid pixel
    valid = mask.astype(bool)

    kk = _wavenumber_pairs(rank, Ny, Nx)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=rank)
    modes = np.zeros((rank, 2, Ny, Nx), dtype=np.float64)
    for j in range(rank):
        kx, ky = float(kk[j, 0]), float(kk[j, 1])
        arg = kx * X + ky * Y + phases[j]
        s = np.sin(arg)
        # streamfunction psi = cos(arg): u = d(psi)/dy, v = -d(psi)/dx, so div(u) == 0
        modes[j, 0] = -ky * s
        modes[j, 1] = kx * s
        rms = np.sqrt(np.mean(modes[j][:, valid] ** 2))
        modes[j] *= (1.0 / (j + 1.0)) / rms  # unit-RMS mode times a decaying amplitude

    t = np.arange(Nt, dtype=np.float64) * 0.05
    freqs = (0.05 + 0.03 * np.arange(rank)) * (1.0 + 0.05 * rng.uniform(-1.0, 1.0, rank))
    thetas = rng.uniform(0.0, 2.0 * np.pi, size=rank)
    coeffs = np.cos(2.0 * np.pi * freqs[None, :] * t[:, None] + thetas[None, :])

    base = np.zeros((2, Ny, Nx), dtype=np.float64)
    base[0] = 1.0 + 0.2 * np.cos(Y)  # divergence-free base flow, u(y) only
    uv = base[None, ...] + np.einsum("tj,jcyx->tcyx", coeffs, modes)
    if noise > 0.0:
        uv = uv + rng.normal(0.0, float(noise) * float(uv.std()), size=uv.shape)

    return {
        "uv": uv,
        "modes": modes,
        "coeffs_raw": coeffs,
        "mask": mask,
        "x": x,
        "y": y,
        "time": t,
        "dx": dx,
        "dy": dy,
        "dt": 0.05,
        "wavenumbers": kk,
        "base": base,
        "phases": phases,
        "freqs": freqs,
    }


def make_synthetic_dataset(
    path: Path,
    Ny: int = 16,
    Nx: int = 24,
    Nt: int = 240,
    rank: int = 6,
    seed: int = 0,
    periodic: tuple[bool, bool] = (True, True),
    noise: float = 0.0,
) -> Path:
    """Write a contract-conforming dataset with a **known exact low-rank structure**.

    This is the fixture every test module uses, so its guarantees are part of the
    contract:

    * The stored normalised fluctuation is exactly rank ``rank`` up to float32 storage
      round-off (the singular values beyond ``rank`` sit near 1e-9 of the leading one, not
      at zero, because ``/fluct`` is float32 by contract). Writing
      ``truth = ds.meta['synthetic']``, the identity

          ``ds.fluct[t] == sum_j truth['coeffs'][t, j] * truth['modes'][j]``

      holds to float32 round-off for every snapshot (exactly zero ``noise`` only). Both
      arrays are float64. ``truth['modes']`` is in normalised units and has the mask
      applied, so it spans ``ds.fluct`` exactly; ``truth['modes_phys']`` is the same in
      physical units and ``truth['modes_unmasked_phys']`` is the analytic field before
      masking.
    * Every mode comes from a streamfunction ``psi_j = cos(kx x + ky y + phase)`` with
      ``u = d(psi)/dy`` and ``v = -d(psi)/dx``, so the divergence of the unmasked field is
      exactly zero analytically and at machine precision spectrally. The base flow
      ``u = 1 + 0.2 cos(y)``, ``v = 0`` is divergence-free too. Masked pixels are zeroed in
      ``/fluct`` per the contract, which of course breaks divergence-freeness at those few
      pixels: use ``modes_unmasked_phys`` for divergence checks.
    * Time coefficients are ``cos(2 pi f_j t + theta_j)`` with distinct frequencies, so the
      coefficient matrix has full rank ``rank`` and stays smooth in time.
    * The mask has 5 invalid pixels (a 2x2 hole plus one isolated pixel) so that masking is
      exercised by every method.
    * ``truth['rank']`` is the true rank, ``truth['wavenumbers']`` the ``(rank, 2)`` integer
      ``(kx, ky)`` pairs.

    Parameters
    ----------
    path
        Destination ``.h5`` file. The JSON sidecar is written next to it.
    Nt
        Snapshot count. The documented default of 240 is **too small** for the split rule (70 percent train, 10 percent val, two 50 snapshot gaps, and
        64 ``test_diff`` entries need at least 820 snapshots), so any value below
        ``MIN_NT`` is raised to ``SYNTHETIC_NT = 960`` with a warning. See
        ``docs/wp0_notes.md``.
    noise
        Relative amplitude of Gaussian noise added to the physical field. Nonzero values
        break the exact rank identity above on purpose.
    """
    if Nt < MIN_NT:
        log.warning(
            "synthetic Nt = %d cannot satisfy the split rule; "
            "using Nt = %d instead",
            Nt,
            SYNTHETIC_NT,
        )
        Nt = SYNTHETIC_NT

    fields = make_synthetic_fields(Ny=Ny, Nx=Nx, Nt=Nt, rank=rank, seed=seed, noise=noise)
    uv = fields["uv"]
    modes = fields["modes"]
    mask = fields["mask"]

    train = split_indices(Nt)["train"]
    coeffs = fields["coeffs_raw"] - fields["coeffs_raw"][train].mean(axis=0, keepdims=True)
    modes_masked = modes * mask[None, None, :, :]

    path = Path(path)
    provenance = {
        "generator": "src.datasets.make_synthetic_dataset",
        "solver_params": {
            "Ny": int(Ny),
            "Nx": int(Nx),
            "Nt": int(Nt),
            "rank": int(rank),
            "seed": int(seed),
            "noise": float(noise),
            "periodic": [bool(periodic[0]), bool(periodic[1])],
            "wavenumbers": fields["wavenumbers"].tolist(),
            "frequencies": fields["freqs"].tolist(),
            "base_flow": "u = 1 + 0.2 cos(y), v = 0",
            "streamfunction": "psi_j = cos(kx x + ky y + phase_j), u = dpsi/dy, v = -dpsi/dx",
        },
    }
    verification = {
        "exact_rank": {"pass": bool(noise == 0.0), "value": int(rank)},
        "divergence_free_by_construction": {"pass": True, "value": 0.0},
    }
    return write_dataset(
        name=path.stem,
        uv=uv,
        x=fields["x"],
        y=fields["y"],
        time=fields["time"],
        mask=mask,
        dx=fields["dx"],
        dy=fields["dy"],
        dt=fields["dt"],
        periodic=periodic,
        length_unit="rad",
        velocity_unit="nd",
        time_unit="nd",
        u_ref=1.0,
        reynolds=1.0,
        wall_row=-1,
        provenance=provenance,
        verification=verification,
        preprocess_log={"outlier_fraction": 0.0, "crop": None, "undersample": None},
        stats={"div_truth_norm_mean": 0.0, "div_truth_norm_std": 0.0},
        extra_aux={
            "synthetic/modes_phys": modes_masked,
            "synthetic/modes_unmasked_phys": modes,
            "synthetic/coeffs": coeffs,
            "synthetic/wavenumbers": fields["wavenumbers"].astype(np.int32),
        },
        extra_aux_attrs={"synthetic": {"rank": int(rank), "noise": float(noise)}},
        path=path,
    )


# --------------------------------------------------------------------------------------
# Torch bridge
# --------------------------------------------------------------------------------------

try:  # torch is optional for the linear-algebra modules
    import torch as _torch

    class SnapshotTensorDataset(_torch.utils.data.Dataset):
        """Wraps a ``(N, 2, Ny, Nx)`` float32 tensor already on the chosen device.

        All snapshot data lives in RAM (or VRAM) as one tensor, so DataLoaders use
        ``num_workers = 0``.
        """

        def __init__(self, tensor: "Any", device: str | None = None) -> None:
            if not isinstance(tensor, _torch.Tensor):
                tensor = _torch.from_numpy(np.ascontiguousarray(tensor, dtype=np.float32))
            tensor = tensor.to(dtype=_torch.float32)
            if device is not None:
                tensor = tensor.to(device)
            if tensor.ndim != 4 or tensor.shape[1] != 2:
                raise ValueError(f"expected (N, 2, Ny, Nx), got {tuple(tensor.shape)}")
            self.tensor = tensor

        def __len__(self) -> int:
            return int(self.tensor.shape[0])

        def __getitem__(self, index: int):
            return self.tensor[index]

except ImportError:  # pragma: no cover - torch is installed on this machine

    class SnapshotTensorDataset:  # type: ignore[no-redef]
        """Placeholder used when torch is not importable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("torch is required for SnapshotTensorDataset")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dataset contract utilities.")
    parser.add_argument(
        "--write-synthetic",
        action="store_true",
        help="write data/processed/synthetic.h5 and its sidecar",
    )
    parser.add_argument("--check", type=str, default=None, help="load and verify a dataset")
    args = parser.parse_args(argv)
    if args.write_synthetic:
        out = make_synthetic_dataset(PROCESSED / "synthetic.h5")
        ds = load_dataset("synthetic")
        log.info("wrote and verified %s: %s", out, ds.fluct.shape)
    if args.check:
        ds = load_dataset(args.check)
        log.info(
            "%s: Nt=%d Ny=%d Nx=%d valid=%d splits=%s",
            ds.name,
            ds.Nt,
            ds.Ny,
            ds.Nx,
            ds.n_valid,
            {k: int(v.size) for k, v in ds.splits.items()},
        )
    if not args.write_synthetic and not args.check:
        parser.print_help()
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(_main())
