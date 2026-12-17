"""Sensor placement, readings, noise, dropout and moving sensors.

A sensor is a valid pixel. Every placement function returns a :class:`SensorSet` whose
``pix`` is unique and ordered by *selection order*, not by pixel index.
QR-pivot placement replaces ``pysensors`` entirely via ``scipy.linalg.qr(..., pivoting=True)``, pitfall 8); ``pysensors`` is never imported here or anywhere else.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg
import scipy.sparse
from scipy.spatial import cKDTree

from src.datasets import FlowDataset, flatten

if TYPE_CHECKING:  # avoid a hard import cycle; POD is only used for type hints here
    from src.linear.pod import POD

log = logging.getLogger(__name__)


@dataclass
class SensorSet:
    """A fixed set of ``p`` sensors.

    ``pix`` and ``iy``/``ix`` are ordered by *selection order* (the order the placement
    algorithm chose them in), not sorted by pixel index. ``rows`` is the flat-entry index
    into a ``(2*Ny*Nx,)`` state vector: the first ``p`` entries are the u-readings, the
    next ``p`` the v-readings.
    """

    pix: np.ndarray  # (p,) int64, unique, all valid, selection order
    rows: np.ndarray  # (2p,) int64
    p: int
    kind: str
    seed: int | None
    iy: np.ndarray  # (p,) int64
    ix: np.ndarray  # (p,) int64


def _build_sensor_set(pix: np.ndarray, ds: FlowDataset, kind: str, seed: int | None) -> SensorSet:
    pix = np.asarray(pix, dtype=np.int64)
    if np.unique(pix).size != pix.size:
        raise ValueError(f"sensor pixels are not unique: {pix}")
    if not np.all(ds.mask.reshape(-1)[pix]):
        raise ValueError("sensor placement selected an invalid (masked) pixel")
    p = int(pix.size)
    rows = np.concatenate([pix, ds.Npix + pix]).astype(np.int64)
    iy = (pix // ds.Nx).astype(np.int64)
    ix = (pix % ds.Nx).astype(np.int64)
    return SensorSet(pix=pix, rows=rows, p=p, kind=kind, seed=seed, iy=iy, ix=ix)


# --------------------------------------------------------------------------------------
# Placement
# --------------------------------------------------------------------------------------


def qr_pivot_placement(
    pod: "POD", ds: FlowDataset, p: int, candidates: np.ndarray | None = None
) -> SensorSet:
    """QR column-pivoting sensor placement (Manohar et al.).

    Builds ``M = vstack([Psi_u[:, :r_place].T, Psi_v[:, :r_place].T])`` restricted to the
    candidate pixels, with ``r_place = min(p, pod.r_max)``: "placement
    basis: r_place = p modes"; clipped when the basis itself has fewer modes than ``p``,
    which is the oversampled ``p > r`` regime). The first ``p`` pivots
    of ``scipy.linalg.qr(M, mode='economic', pivoting=True)`` are the sensor pixels: LAPACK's
    column-pivoted QR continues past the numerical rank by picking the column of largest
    remaining (deflated) norm at each step, which is exactly the "fill with unselected
    candidates of largest row norm of M.T" fallback for ``p > rank(M)``,
    so no separate fallback branch is needed.
    """
    if candidates is None:
        candidates = ds.valid_pix
    candidates = np.asarray(candidates, dtype=np.int64)
    if p <= 0:
        raise ValueError(f"p must be positive, got {p}")
    if p > candidates.size:
        raise ValueError(f"p={p} exceeds {candidates.size} candidate pixels")

    Npix = ds.Npix
    r_place = int(min(p, pod.r_max))
    if r_place <= 0:
        raise ValueError("POD basis has zero modes; cannot place sensors")
    psi_u = pod.psi[:Npix, :r_place]
    psi_v = pod.psi[Npix:, :r_place]
    M = np.vstack([psi_u.T, psi_v.T])  # (2*r_place, Npix)
    Mc = M[:, candidates]  # (2*r_place, n_candidates)

    _, _, piv = scipy.linalg.qr(Mc, mode="economic", pivoting=True)
    chosen = candidates[piv[:p]]
    return _build_sensor_set(chosen, ds, kind="qr", seed=None)


def random_placement(
    ds: FlowDataset, p: int, seed: int, candidates: np.ndarray | None = None
) -> SensorSet:
    """Uniform-random sensor placement, reproducible given ``seed``."""
    if candidates is None:
        candidates = ds.valid_pix
    candidates = np.asarray(candidates, dtype=np.int64)
    if p > candidates.size:
        raise ValueError(f"p={p} exceeds {candidates.size} candidate pixels")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidates, size=p, replace=False)
    return _build_sensor_set(chosen, ds, kind="random", seed=int(seed))


def uniform_placement(
    ds: FlowDataset, p: int, candidates: np.ndarray | None = None
) -> SensorSet:
    """Uniform-grid sensor placement.

    ``ny = round(sqrt(p * Ny / Nx))``, ``nx = ceil(p / ny)``; lattice cell centres taken in
    raster order (``iy`` slow, ``ix`` fast), each snapped to its nearest unused valid pixel.
    """
    if candidates is None:
        candidates = ds.valid_pix
    candidates = np.asarray(candidates, dtype=np.int64)
    if p > candidates.size:
        raise ValueError(f"p={p} exceeds {candidates.size} candidate pixels")

    Ny, Nx = ds.Ny, ds.Nx
    ny = max(1, int(round(np.sqrt(p * Ny / Nx))))
    nx = max(1, int(np.ceil(p / ny)))
    ys = (np.arange(ny) + 0.5) * Ny / ny
    xs = (np.arange(nx) + 0.5) * Nx / nx
    grid_iy, grid_ix = np.meshgrid(ys, xs, indexing="ij")  # raster order: iy slow, ix fast
    targets = np.stack([grid_iy.ravel(), grid_ix.ravel()], axis=1)[:p]

    cand_iy = (candidates // Nx).astype(np.float64)
    cand_ix = (candidates % Nx).astype(np.float64)

    chosen: list[int] = []
    used: set[int] = set()
    for ty, tx in targets:
        d2 = (cand_iy - ty) ** 2 + (cand_ix - tx) ** 2
        order = np.argsort(d2, kind="stable")
        for idx in order:
            pix = int(candidates[idx])
            if pix not in used:
                used.add(pix)
                chosen.append(pix)
                break
        else:  # pragma: no cover - unreachable when p <= candidates.size
            raise RuntimeError("uniform_placement ran out of unused candidates")
    return _build_sensor_set(np.array(chosen, dtype=np.int64), ds, kind="uniform", seed=None)


def wall_placement(
    pod: "POD", ds: FlowDataset, p: int, seed: int | None = None, band_rows: int = 4
) -> SensorSet:
    """QR placement restricted to the wall band ``[wall_row, wall_row + band_rows)``."""
    if ds.wall_row is None:
        raise ValueError("wall_placement requires a dataset with wall_row set")
    wr = int(ds.wall_row)
    Nx = ds.Nx
    hi = min(wr + band_rows, ds.Ny)
    band_pix = np.array([iy * Nx + ix for iy in range(wr, hi) for ix in range(Nx)], dtype=np.int64)
    candidates = np.intersect1d(band_pix, ds.valid_pix)
    ss = qr_pivot_placement(pod, ds, p, candidates=candidates)
    return SensorSet(pix=ss.pix, rows=ss.rows, p=ss.p, kind="wall", seed=seed, iy=ss.iy, ix=ss.ix)


def make_sensor_set(
    kind: str, ds: FlowDataset, p: int, seed: int, pod: "POD | None" = None
) -> SensorSet:
    """Dispatch to the placement named by ``kind`` ('qr' | 'random' | 'uniform' | 'wall')."""
    if kind == "qr":
        if pod is None:
            raise ValueError("qr placement requires a POD basis")
        return qr_pivot_placement(pod, ds, p)
    if kind == "random":
        return random_placement(ds, p, seed)
    if kind == "uniform":
        return uniform_placement(ds, p)
    if kind == "wall":
        if pod is None:
            raise ValueError("wall placement requires a POD basis")
        return wall_placement(pod, ds, p, seed=seed)
    raise ValueError(f"unknown sensor placement kind {kind!r}")


def moving_sensor_sets(base: SensorSet, ds: FlowDataset, n_frames: int, seed: int) -> list[SensorSet]:
    """Per-frame sensor sets that random-walk from ``base``.

    Each coordinate steps by -1, 0 or +1 with probability 1/3 each per frame, clipped to
    stay inside the grid and rejected (reverted to the previous position) if it would land
    on an invalid pixel. Frame 0 is ``base`` itself.
    """
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    rng = np.random.default_rng(seed)
    Ny, Nx = ds.Ny, ds.Nx
    mask_flat = ds.mask.reshape(-1)

    iy = base.iy.copy()
    ix = base.ix.copy()
    result = [base]
    for _ in range(1, n_frames):
        step_y = rng.integers(-1, 2, size=iy.shape)  # {-1, 0, 1}
        step_x = rng.integers(-1, 2, size=ix.shape)
        new_iy = iy + step_y
        new_ix = ix + step_x
        in_bounds = (new_iy >= 0) & (new_iy < Ny) & (new_ix >= 0) & (new_ix < Nx)
        clipped_iy = np.clip(new_iy, 0, Ny - 1)
        clipped_ix = np.clip(new_ix, 0, Nx - 1)
        flat_new = clipped_iy * Nx + clipped_ix
        ok = in_bounds & mask_flat[flat_new]
        iy = np.where(ok, new_iy, iy)
        ix = np.where(ok, new_ix, ix)
        pix = (iy * Nx + ix).astype(np.int64)
        rows = np.concatenate([pix, ds.Npix + pix]).astype(np.int64)
        result.append(
            SensorSet(
                pix=pix,
                rows=rows,
                p=base.p,
                kind=f"{base.kind}_moving",
                seed=seed,
                iy=iy.astype(np.int64).copy(),
                ix=ix.astype(np.int64).copy(),
            )
        )
    return result


# --------------------------------------------------------------------------------------
# Readings: noise, dropout, selection matrix
# --------------------------------------------------------------------------------------


def _rows_scale_and_rms(ds: FlowDataset, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Physical ``local_rms`` and ``scale`` at flat entry indices ``rows``."""
    Npix = ds.Npix
    comp = (rows >= Npix).astype(np.int64)
    pix = rows % Npix
    iy = pix // ds.Nx
    ix = pix % ds.Nx
    local_rms = ds.local_rms[comp, iy, ix]
    scale = ds.scale[comp]
    return local_rms, scale


def measure(
    ds: FlowDataset,
    x: np.ndarray,
    ss: "SensorSet | list[SensorSet]",
    noise_pct: float,
    noise_model: str,
    noise_seed: int,
    snapshot_idx: np.ndarray,
) -> np.ndarray:
    """Noisy readings ``y`` of shape ``(N, 2p)`` in normalised units.

    ``ss`` is a single :class:`SensorSet` shared by every snapshot, or a list of one
    :class:`SensorSet` per snapshot (moving sensors). RNG is
    ``np.random.default_rng([noise_seed, snapshot_index, p])`` per snapshot, so noise is
    reproducible and independent of the order snapshots are processed in.
    """
    x = np.asarray(x)
    xf = flatten(x).astype(np.float64)  # (N, n)
    snapshot_idx = np.atleast_1d(np.asarray(snapshot_idx))
    N = xf.shape[0]
    if N != snapshot_idx.size:
        raise ValueError(f"x has {N} snapshots but snapshot_idx has {snapshot_idx.size}")
    is_list = isinstance(ss, list)
    if is_list and len(ss) != N:
        raise ValueError(f"ss list has {len(ss)} entries but x has {N} snapshots")
    p = (ss[0] if is_list else ss).p
    two_p = 2 * p

    readings = np.empty((N, two_p), dtype=np.float64)
    for i in range(N):
        ssi = ss[i] if is_list else ss
        rows = ssi.rows
        clean = xf[i, rows]
        local_rms, scale = _rows_scale_and_rms(ds, rows)
        sigma = (float(noise_pct) / 100.0) * local_rms / scale
        rng = np.random.default_rng([int(noise_seed), int(snapshot_idx[i]), int(p)])
        y = clean + rng.normal(0.0, sigma, size=two_p)
        if noise_model == "outlier2":
            n_out = max(1, round(0.02 * two_p))
            out_idx = rng.choice(two_p, size=n_out, replace=False)
            y[out_idx] = rng.uniform(-3.0, 3.0, size=n_out)
        elif noise_model != "gaussian":
            raise ValueError(f"unknown noise_model {noise_model!r}")
        readings[i] = y
    return readings


def dropout_mask(p: int, frac: float, dropout_seed: int, snapshot_idx: np.ndarray) -> np.ndarray:
    """``(N, 2p)`` bool ``keep`` mask.

    Exactly ``round(frac * p)`` sensors are dropped per snapshot, both components together,
    drawn once per ``(dropout_seed, snapshot)``.
    """
    snapshot_idx = np.atleast_1d(np.asarray(snapshot_idx))
    N = snapshot_idx.size
    two_p = 2 * p
    n_drop = int(round(float(frac) * p))
    keep = np.ones((N, two_p), dtype=bool)
    if n_drop <= 0:
        return keep
    for i in range(N):
        rng = np.random.default_rng([int(dropout_seed), int(snapshot_idx[i])])
        drop_idx = rng.choice(p, size=n_drop, replace=False)
        keep[i, drop_idx] = False
        keep[i, p + drop_idx] = False
    return keep


def selection_matrix(ss: SensorSet, n: int) -> scipy.sparse.csr_matrix:
    """Sparse ``(2p, n)`` selection matrix ``C`` such that ``C @ x_flat == x_flat[ss.rows]``."""
    two_p = ss.rows.size
    data = np.ones(two_p, dtype=np.float64)
    row_ind = np.arange(two_p)
    col_ind = ss.rows
    return scipy.sparse.csr_matrix((data, (row_ind, col_ind)), shape=(two_p, n))
