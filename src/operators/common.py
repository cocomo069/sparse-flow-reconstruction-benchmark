"""Shared input encoding and the any-mask ``MaskSampler`` for operator learning.

Two input encodings feed the two architectures, both built from the same ``(y, keep, ss)``
triple every other method uses: :func:`scatter_to_grid` for FNO (a
dense grid with an explicit sensor-presence channel) and :func:`sensors_to_set` for DeepONet
(a padded, permutation-free set of sensor tokens). Read the module docstring of each function
before touching either: the sensor-presence / token-presence channel is not decoration, it is
what stops "no sensor here" from being confused with "a sensor reading exactly zero here",
the classic failure mode of scattering sparse data onto a zero-filled grid.

:class:`MaskSampler` is the other half of what makes the generalist models generalist: it
draws a fresh ``(SensorSet, noise_pct, dropout_frac)`` every training step so the network
never gets to memorise one sensor layout. Its ``sample`` method takes the caller's RNG as an
explicit argument rather than owning one internally, so a checkpoint of that one RNG's state
(alongside the model and optimiser state) is sufficient for exact resume: replaying the same
RNG bit-for-bit reproduces the same sequence of draws, and every cache MaskSampler itself
builds is a pure function of ``(dataset, pod, p)`` with no randomness involved in *when* it is
populated, so the caches never need checkpointing at all.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np

from src import paths  # noqa: F401  (sets HDF5 env var and sys.path before anything else)

from src.datasets import FlowDataset
from src.sensors import (
    SensorSet,
    qr_pivot_placement,
    uniform_placement,
    wall_placement,
)

if TYPE_CHECKING:  # pragma: no cover - type-checking only
    import torch

    from src.linear.pod import POD

log = logging.getLogger(__name__)

#: Largest sensor count in the sweep, Axis P); the DeepONet branch's fixed
#: token budget and the shape of the FNO scatter grid's sensor channel are both independent
#: of this constant, but MaskSampler and sensors_to_set clip to it.
P_MAX_SENSORS: int = 128


# ============================================================================================
# MaskSampler
# ============================================================================================


class MaskSampler:
    """Draws ``(SensorSet, noise_pct, dropout_frac)`` for training an any-mask generalist.

    Distribution:

    * ``p`` ~ log-uniform integer in ``[2, 128]`` (clipped to the dataset's valid pixel
      count if that is smaller).
    * placement kind ~ ``{'qr': 0.4, 'random': 0.4, 'uniform': 0.2}``, plus ``'wall': 0.1``
      when the dataset has a wall row (PIV only), renormalised to sum to 1.
    * ``noise_pct`` ~ ``{0: 0.25, 1: 0.35, 5: 0.25, 10: 0.15}``.
    * ``dropout_frac`` ~ ``{0: 0.7, 0.1: 0.15, 0.25: 0.15}`` (already a fraction, not a
      percent, matching :func:`src.sensors.dropout_mask`'s ``frac`` argument).

    Caching. QR and wall sets are memoised **lazily**, one entry per distinct ``p`` actually
    drawn, rather than eagerly for all 127 values of ``p`` in ``2..128`` as the initial prose
    literally describes: both give every distinct ``p`` exactly one QR solve over the life of
    the sampler (the quantity that matters), and lazy caching does not
    pay for the ~120 values of ``p`` a short run or a test never draws. A prefix of one QR
    ordering is deliberately **not** reused across different ``p``, because ``r_place = p``
    changes the placement basis itself; each ``p`` gets its own call to
    :func:`~src.sensors.qr_pivot_placement`. Random placement instead pre-draws
    ``n_random_cache`` (default 2000) full permutations of the valid pixels at construction
    time, and a draw at sensor count ``p`` takes the first ``p`` entries of one of them
    (chosen by the caller-supplied ``rng``): a prefix of a random permutation is itself a
    valid uniform-without-replacement sample of that size, so nesting is harmless here in a
    way it is not for QR.

    Evaluation-time sensor sets never come from this cache: they always come from
    :func:`src.sensors.make_sensor_set`, called directly by the run harness.
    """

    P_MIN: int = 2
    P_MAX: int = P_MAX_SENSORS
    PLACEMENT_BASE: dict[str, float] = {"qr": 0.4, "random": 0.4, "uniform": 0.2}
    WALL_WEIGHT: float = 0.1
    NOISE_WEIGHTS: dict[float, float] = {0.0: 0.25, 1.0: 0.35, 5.0: 0.25, 10.0: 0.15}
    DROPOUT_WEIGHTS: dict[float, float] = {0.0: 0.7, 0.1: 0.15, 0.25: 0.15}
    N_RANDOM_CACHE: int = 2000

    def __init__(
        self,
        ds: FlowDataset,
        pod: "POD | None" = None,
        seed: int = 0,
        p_max: int | None = None,
        n_random_cache: int | None = None,
    ) -> None:
        self.ds = ds
        self.pod = pod
        self.p_max = int(min(p_max or self.P_MAX, ds.n_valid))
        if self.p_max < 1:
            raise ValueError("dataset has no valid pixels to place sensors on")
        self.p_min = int(min(self.P_MIN, self.p_max))

        weights = dict(self.PLACEMENT_BASE)
        if ds.wall_row is not None:
            weights["wall"] = self.WALL_WEIGHT
        total = sum(weights.values())
        self._kinds: list[str] = list(weights.keys())
        self._kind_probs = np.array([weights[k] / total for k in self._kinds], dtype=np.float64)

        n_cache = int(n_random_cache or self.N_RANDOM_CACHE)
        build_rng = np.random.default_rng(seed)
        self._random_perms: list[np.ndarray] = [
            build_rng.permutation(ds.valid_pix) for _ in range(n_cache)
        ]

        self._qr_cache: dict[int, SensorSet] = {}
        self._uniform_cache: dict[int, SensorSet] = {}
        self._wall_cache: dict[int, SensorSet] = {}

        #: set by :meth:`for_specialist`; when not None, :meth:`sample` always returns this
        #: fixed triple instead of drawing (the "specialist" training mode:
        #: one fixed sensor set, used by ``fno_spec``).
        self.specialist_config: tuple[SensorSet, float, float] | None = None

    @classmethod
    def for_specialist(
        cls,
        ds: FlowDataset,
        ss: SensorSet,
        noise_pct: float,
        dropout_pct: float,
        pod: "POD | None" = None,
        seed: int = 0,
    ) -> "MaskSampler":
        """A sampler whose :meth:`sample` always returns the same fixed ``(ss, noise_pct,
        dropout_frac)``, for training the specialist FNO control:
        ``fno_spec``). ``dropout_pct`` is a percent (matching ``RunConfig.dropout_pct``); it
        is converted to the fraction :meth:`sample` returns.
        """
        obj = cls(ds, pod=pod, seed=seed)
        obj.specialist_config = (ss, float(noise_pct), float(dropout_pct) / 100.0)
        return obj

    # -- lazy per-p caches ---------------------------------------------------------------

    def _ensure_qr(self, p: int) -> SensorSet:
        if p not in self._qr_cache:
            if self.pod is None:
                raise ValueError("MaskSampler needs a POD basis for 'qr' placement")
            self._qr_cache[p] = qr_pivot_placement(self.pod, self.ds, p)
        return self._qr_cache[p]

    def _ensure_uniform(self, p: int) -> SensorSet:
        if p not in self._uniform_cache:
            self._uniform_cache[p] = uniform_placement(self.ds, p)
        return self._uniform_cache[p]

    def _ensure_wall(self, p: int) -> SensorSet:
        if p not in self._wall_cache:
            if self.pod is None:
                raise ValueError("MaskSampler needs a POD basis for 'wall' placement")
            self._wall_cache[p] = wall_placement(self.pod, self.ds, p)
        return self._wall_cache[p]

    def _random_set(self, p: int, rng: np.random.Generator) -> SensorSet:
        pool_idx = int(rng.integers(0, len(self._random_perms)))
        pix = np.array(self._random_perms[pool_idx][:p], dtype=np.int64, copy=True)
        Npix = self.ds.Npix
        rows = np.concatenate([pix, Npix + pix]).astype(np.int64)
        iy = (pix // self.ds.Nx).astype(np.int64)
        ix = (pix % self.ds.Nx).astype(np.int64)
        return SensorSet(pix=pix, rows=rows, p=int(p), kind="random", seed=pool_idx, iy=iy, ix=ix)

    # -- the draw -------------------------------------------------------------------------

    def sample(self, rng: np.random.Generator) -> tuple[SensorSet, float, float]:
        """One ``(SensorSet, noise_pct, dropout_frac)`` draw, using ``rng`` for every random
        choice (see the class docstring on why ``rng`` is a parameter, not internal state).
        """
        if self.specialist_config is not None:
            return self.specialist_config

        lo, hi = math.log(self.p_min), math.log(self.p_max)
        p = int(round(math.exp(rng.uniform(lo, hi)))) if hi > lo else self.p_min
        p = min(max(p, self.p_min), self.p_max)

        kind = str(rng.choice(self._kinds, p=self._kind_probs))
        if kind == "qr":
            ss = self._ensure_qr(p)
        elif kind == "uniform":
            ss = self._ensure_uniform(p)
        elif kind == "wall":
            ss = self._ensure_wall(p)
        else:
            ss = self._random_set(p, rng)

        noise_keys = list(self.NOISE_WEIGHTS)
        noise_probs = np.array([self.NOISE_WEIGHTS[k] for k in noise_keys], dtype=np.float64)
        noise_probs /= noise_probs.sum()
        noise_pct = float(rng.choice(noise_keys, p=noise_probs))

        drop_keys = list(self.DROPOUT_WEIGHTS)
        drop_probs = np.array([self.DROPOUT_WEIGHTS[k] for k in drop_keys], dtype=np.float64)
        drop_probs /= drop_probs.sum()
        dropout_frac = float(rng.choice(drop_keys, p=drop_probs))

        return ss, noise_pct, dropout_frac


# ============================================================================================
# Coordinate grids (shared by both encodings)
# ============================================================================================


def _coord_grids(ds: FlowDataset) -> tuple[np.ndarray, np.ndarray]:
    """``(x_norm, y_norm)``, each ``(Ny, Nx)`` float32 in ``[-1, 1]``.

    Normalised by *pixel index*, not physical spacing, so every dataset's grid (however
    large or however it is spaced physically) maps onto the same coordinate range: a query
    point at ``(-1, -1)`` is always "first row, first column" regardless of dataset.
    """
    Ny, Nx = ds.Ny, ds.Nx
    y_lin = np.linspace(-1.0, 1.0, Ny, dtype=np.float32) if Ny > 1 else np.zeros(1, np.float32)
    x_lin = np.linspace(-1.0, 1.0, Nx, dtype=np.float32) if Nx > 1 else np.zeros(1, np.float32)
    x_norm, y_norm = np.meshgrid(x_lin, y_lin, indexing="xy")  # each (Ny, Nx)
    return x_norm.astype(np.float32), y_norm.astype(np.float32)


def _broadcast_keep(keep: np.ndarray, n: int, two_p: int) -> np.ndarray:
    keep = np.asarray(keep, dtype=bool)
    if keep.ndim == 1:
        keep = np.broadcast_to(keep, (n, two_p))
    if keep.shape != (n, two_p):
        raise ValueError(f"keep must be ({n}, {two_p}) or ({two_p},), got {keep.shape}")
    return keep


# ============================================================================================
# FNO encoding: scatter to a grid with an explicit presence channel
# ============================================================================================


def scatter_to_grid(
    ds: FlowDataset,
    y: np.ndarray,
    keep: np.ndarray,
    ss: "SensorSet | list[SensorSet]",
) -> "torch.Tensor":
    """``(N, 6, Ny, Nx)`` float32: ``[u_scatter, v_scatter, sensor_mask, x_norm, y_norm,
    valid_mask]``.

    Channel layout, and why it is exactly this and not fewer channels
    ------------------------------------------------------------------
    * 0, 1 ``u_scatter``, ``v_scatter``: the sensor reading at its pixel, ``0.0`` everywhere
      else, including at pixels of a **dropped** sensor (``keep is False``): a dropped
      sensor contributes nothing to these two channels.
    * 2 ``sensor_mask``: ``1.0`` at a pixel that currently holds a kept sensor reading (in
      either component), ``0.0`` everywhere else. **This is the channel that makes the
      encoding unambiguous.** Channels 0/1 alone cannot distinguish "no sensor was ever
      placed here" from "a sensor is placed here and it read exactly 0.0": both produce a
      literal zero in ``u_scatter``/``v_scatter``. A network trained without this channel
      degenerate-cases towards ignoring the sparse input and predicting something close to
      the unconditional mean, which is the
      classic failure mode of scattering sparse data onto a grid. With the mask channel the
      two situations are two different 6-vectors at that pixel and nothing downstream has to
      guess.
    * 3, 4 ``x_norm``, ``y_norm``: the coordinate channels from :func:`_coord_grids`,
      identical for every snapshot in the batch. These give the (translation-agnostic)
      spectral convolution layers of the FNO a way to know *where* they are, which they have
      no other access to (a global Fourier filter has no notion of position on its own).
    * 5 ``valid_mask``: ``ds.mask`` cast to float, ``1.0`` on the physical domain and ``0.0``
      on a masked-out interior pixel (the cylinder body). This is a *domain-validity* flag,
      independent of ``sensor_mask``: a valid pixel with no sensor on it has
      ``(sensor_mask, valid_mask) = (0, 1)``; an invalid interior pixel has ``(0, 0)`` even
      if (degenerately) a sensor placement algorithm were ever asked to put one there, which
      the placement functions in ``src.sensors`` already refuse to do.

    ``ss`` is a single :class:`~src.sensors.SensorSet` shared by every one of the ``N``
    snapshots, or a list of one per snapshot (moving sensors, matching the
    convention of :func:`src.sensors.measure`.
    """
    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 2:
        raise ValueError(f"y must be (N, 2p), got {y.shape}")
    N = y.shape[0]
    p = y.shape[1] // 2
    if 2 * p != y.shape[1]:
        raise ValueError(f"y's last axis must be even (2p), got {y.shape[1]}")
    keep_full = _broadcast_keep(keep, N, 2 * p)

    is_list = isinstance(ss, list)
    if is_list and len(ss) != N:
        raise ValueError(f"ss list has {len(ss)} entries but y has {N} snapshots")

    Ny, Nx = ds.Ny, ds.Nx
    out = np.zeros((N, 6, Ny, Nx), dtype=np.float32)
    x_norm, y_norm = _coord_grids(ds)
    out[:, 3, :, :] = x_norm[None, :, :]
    out[:, 4, :, :] = y_norm[None, :, :]
    out[:, 5, :, :] = ds.mask.astype(np.float32)[None, :, :]

    for i in range(N):
        ssi = ss[i] if is_list else ss
        iy, ix = ssi.iy, ssi.ix
        keep_u = keep_full[i, : ssi.p]
        keep_v = keep_full[i, ssi.p : 2 * ssi.p]
        u_vals = y[i, : ssi.p]
        v_vals = y[i, ssi.p : 2 * ssi.p]
        if keep_u.any():
            out[i, 0, iy[keep_u], ix[keep_u]] = u_vals[keep_u]
        if keep_v.any():
            out[i, 1, iy[keep_v], ix[keep_v]] = v_vals[keep_v]
        present = keep_u | keep_v
        if present.any():
            out[i, 2, iy[present], ix[present]] = 1.0

    import torch

    return torch.from_numpy(out)


# ============================================================================================
# DeepONet encoding: a padded, order-free set of sensor tokens
# ============================================================================================


def sensors_to_set(
    ds: FlowDataset,
    y: np.ndarray,
    keep: np.ndarray,
    ss: "SensorSet | list[SensorSet]",
    p_max: int = P_MAX_SENSORS,
) -> "torch.Tensor":
    """``(N, p_max, 5)`` float32: padded ``[x_norm, y_norm, u, v, present]`` sensor tokens.

    This is the resolution of DeepONet's "fixed branch input size" problem (see
    ``deeponet.DeepONetSet`` for the model side): rather than concatenating the ``2p``
    readings into one vector whose length changes with ``p`` (which a fixed-width network
    cannot accept at all) or zero-padding that vector out to a fixed ``2 * p_max`` length
    (which reintroduces exactly the "no sensor vs. a zero reading" ambiguity that
    :func:`scatter_to_grid`'s ``sensor_mask`` channel exists to avoid), every sensor becomes
    its own 5-vector token and the token axis is padded out to a fixed ``p_max`` with an
    explicit ``present`` flag. A permutation- and cardinality-invariant set encoder (masked
    mean/max pooling, see ``DeepONetSet.branch``) then does not care how many of the
    ``p_max`` slots are real, or in what order, only which ones have ``present == 1``, so a
    dropped sensor (``keep is False``) and a genuine padding slot (beyond the real ``p``) are
    represented identically: both correctly reduce the *effective* sensor count the pooling
    operates over.

    Token layout: ``[x_norm, y_norm, u, v, present]``, coordinates from :func:`_coord_grids`
    at the sensor's own pixel; ``u``/``v`` are ``0.0`` when ``present == 0`` (dropped or
    padding), matching the zero-vs-absent convention of :func:`scatter_to_grid`.
    """
    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 2:
        raise ValueError(f"y must be (N, 2p), got {y.shape}")
    N = y.shape[0]
    p = y.shape[1] // 2
    if 2 * p != y.shape[1]:
        raise ValueError(f"y's last axis must be even (2p), got {y.shape[1]}")
    if p > p_max:
        raise ValueError(f"p={p} exceeds p_max={p_max}")
    keep_full = _broadcast_keep(keep, N, 2 * p)

    is_list = isinstance(ss, list)
    if is_list and len(ss) != N:
        raise ValueError(f"ss list has {len(ss)} entries but y has {N} snapshots")

    x_norm_grid, y_norm_grid = _coord_grids(ds)
    out = np.zeros((N, p_max, 5), dtype=np.float32)

    for i in range(N):
        ssi = ss[i] if is_list else ss
        pp = int(ssi.p)
        if pp > p_max:
            raise ValueError(f"sensor set has p={pp} > p_max={p_max}")
        iy, ix = ssi.iy, ssi.ix
        keep_u = keep_full[i, :pp]
        keep_v = keep_full[i, pp : 2 * pp]
        present = (keep_u | keep_v).astype(np.float32)
        out[i, :pp, 0] = x_norm_grid[iy, ix]
        out[i, :pp, 1] = y_norm_grid[iy, ix]
        u_vals = y[i, :pp]
        v_vals = y[i, pp : 2 * pp]
        out[i, :pp, 2] = np.where(keep_u, u_vals, 0.0)
        out[i, :pp, 3] = np.where(keep_v, v_vals, 0.0)
        out[i, :pp, 4] = present

    import torch

    return torch.from_numpy(out)
