"""Fourier Neural Operator, and the Reconstructor wrapping both operator families.

Design decision: non-periodic domains and the Fourier layer's implicit periodicity
--------------------------------------------------------------------------------------
A Fourier layer filters the discrete Fourier transform of its input, and the DFT is only a
faithful representation of a field that actually repeats across the domain boundary. Only
Kolmogorov flow is periodic in both directions in this project; PIV (a finite window of a
much larger boundary layer) and the cylinder wake (inflow/outflow in x, free-slip walls in
y) are **not periodic in either direction**. Feeding a non-periodic field straight into
``torch.fft.rfft2`` is not merely inaccurate at the edges, it manufactures a *discontinuity*
at the seam (the DFT implicitly wraps the right edge onto the left, and the two do not
match), which trains the network to reproduce a wrap-around artefact that has nothing to do
with the physics, a known failure mode.

The mitigation implemented here, applied to every axis flagged non-periodic, is **domain
padding by replication**: extend the field by ``pad`` pixels on each side using
``replicate`` padding (repeat the edge value) before the spectral layers, run every Fourier
layer on the padded grid, then crop the ``pad`` pixels back off afterwards. Replication
(rather than zero-padding) was chosen because our fields are not close to zero at the domain
edges (PIV's free-stream row, the cylinder wake's inflow), so zero-padding would manufacture
a large, sharp jump of its own; replication keeps the extended field continuous in *value*
at the seam (its derivative still jumps, so this is a mitigation, not a cure, which is stated
here rather than left implicit). ``pad = 8`` on each side, matching. A
periodic axis is left untouched (Kolmogorov gets no padding on either axis, and the FFT
along it is exact wrap-around by construction, which is correct there).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src import paths  # noqa: F401  (sets HDF5 env var and sys.path before anything else)

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.base import BaseReconstructor, Prediction
from src.config import RunConfig, derived_seed, train_hash
from src.datasets import FlowDataset
from src.operators.common import scatter_to_grid, sensors_to_set
from src.operators.deeponet import DeepONetSet
from src.operators.train_operator import GENERALIST_TRAIN_KEYS, SPECIALIST_TRAIN_KEYS, train_operator

if TYPE_CHECKING:  # pragma: no cover
    from src.linear.pod import POD
    from src.sensors import SensorSet

log = logging.getLogger(__name__)

#: Per-dataset ``(modes_y, modes_x)`` and ``periodic``. Kept as data, not
#: a hardcoded branch, so a new dataset name only needs one dict entry.
FNO_CONFIGS: dict[str, dict[str, Any]] = {
    "kolm_re40": {"modes": (16, 16), "periodic": (True, True)},
    "piv_tsb": {"modes": (12, 32), "periodic": (False, False)},
    "cyl_re100": {"modes": (16, 48), "periodic": (False, False)},
    "cyl_re200": {"modes": (16, 48), "periodic": (False, False)},
    # Small grid used by every unit test (16x24, periodic: modes must
    # respect modes_y <= Ny//2 = 8 and modes_x <= Nx//2+1 = 13 (see SpectralConv2d).
    "synthetic": {"modes": (6, 8), "periodic": (True, True)},
}


def fno_config_for(ds: FlowDataset) -> dict[str, Any]:
    """``FNO_CONFIGS[ds.name]``, or a conservative fallback derived from ``ds`` itself so an
    unlisted dataset (a future one) still gets a valid, if unturned, mode count.
    """
    cfg = FNO_CONFIGS.get(ds.name)
    if cfg is not None:
        return cfg
    my = max(1, min(16, ds.Ny // 4))
    mx = max(1, min(32, ds.Nx // 4))
    log.warning("no FNO_CONFIGS entry for dataset %r; using fallback modes (%d, %d)", ds.name, my, mx)
    return {"modes": (my, mx), "periodic": ds.periodic}


# ============================================================================================
# Spectral convolution
# ============================================================================================


class SpectralConv2d(nn.Module):
    """One global spectral convolution: a learned per-mode linear map in Fourier space.

    ``v_out = F^{-1}(R . F(v_in))``, truncated to the lowest ``modes_y`` x ``modes_x``
    frequencies (Li et al. 2020). Two independent complex weight banks cover the two ends of
    the (non-negative-only, since the input is real and this uses ``rfft2``) ``ky`` axis:
    ``weight1`` for ``ky in [0, modes_y)`` and ``weight2`` for ``ky in [Ny - modes_y, Ny)``.
    The last (``kx``, rfft) axis needs only one bank, ``[0, modes_x)``, since a real signal's
    negative-``kx`` content is the conjugate of its positive content and ``rfft2`` never
    stores it.

    Full-mode identity, the strongest FFT/indexing test in the package):
    every grid in this project has even ``Ny``, so ``modes_y = Ny // 2`` makes the two banks
    partition the whole ``ky`` axis with **no gap and no overlap** (``weight1`` covers
    ``[0, Ny//2)``, ``weight2`` covers ``[Ny//2, Ny)``, together ``[0, Ny)``), and
    ``modes_x = Nx // 2 + 1`` is the entire ``rfft2`` width. With both set to their full
    value and an identity weight (``weight[i, o] = delta_{io}`` at every retained mode), the
    truncation removes nothing and the per-mode map is literally the identity, so the layer
    reproduces its input to machine precision, not merely approximately.
    """

    def __init__(self, in_ch: int, out_ch: int, modes_y: int, modes_x: int) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes_y = int(modes_y)
        self.modes_x = int(modes_x)
        scale = 1.0 / (in_ch * out_ch)
        self.weight1 = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, self.modes_y, self.modes_x, dtype=torch.cfloat)
        )
        self.weight2 = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, self.modes_y, self.modes_x, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, Ny, Nx = x.shape
        my = min(self.modes_y, Ny // 2)
        mx = min(self.modes_x, Nx // 2 + 1)

        x_ft = torch.fft.rfft2(x, dim=(-2, -1))  # (B, C, Ny, Nx//2+1)
        out_ft = torch.zeros(B, self.out_ch, Ny, Nx // 2 + 1, dtype=x_ft.dtype, device=x.device)

        # Cast the (possibly lower-precision) weight to the FFT's own complex dtype rather
        # than requiring the caller to have cast the whole module: `nn.Module.double()`
        # silently discards the imaginary part of a complex parameter instead of widening it
        # (a PyTorch surprise, not a project convention), so this is also what makes the
        # float64 precision tests below actually exercise float64 arithmetic.
        w1 = self.weight1[:, :, :my, :mx].to(x_ft.dtype)
        w2 = self.weight2[:, :, :my, :mx].to(x_ft.dtype)
        out_ft[:, :, :my, :mx] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :my, :mx], w1)
        if my > 0:
            out_ft[:, :, Ny - my : Ny, :mx] = torch.einsum(
                "bixy,ioxy->boxy", x_ft[:, :, Ny - my : Ny, :mx], w2
            )
        return torch.fft.irfft2(out_ft, s=(Ny, Nx), dim=(-2, -1))


class _FourierLayer(nn.Module):
    """``phi(SpectralConv(v) + W v)``: the global spectral path plus a local 1x1-conv path."""

    def __init__(self, width: int, modes_y: int, modes_x: int) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes_y, modes_x)
        self.local = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spectral(x) + self.local(x)


# ============================================================================================
# FNO2d
# ============================================================================================


class FNO2d(nn.Module):
    """``in=6 -> width=32, 4 Fourier layers, GELU -> out=2``.

    ``periodic`` (``(periodic_y, periodic_x)``, matching ``FlowDataset.periodic``) controls
    the domain-padding mitigation described in the module docstring: ``pad`` pixels of
    ``replicate`` padding are added to each non-periodic axis before the Fourier layers and
    cropped back off afterwards. Resolution-flexible by construction: :meth:`forward` reads
    ``Ny, Nx`` off its input every call (padding and the spectral-conv mode slicing both
    recompute from the actual input shape), so evaluating on a grid other than the one the
    model was trained on (2x-resolution shape check) needs no code change, only a
    differently-shaped input tensor; the frequency content beyond ``modes_y``/``modes_x`` is
    still never modelled, because resolution flexibility is a
    discretisation property, not a free source of extra accuracy.
    """

    def __init__(
        self,
        modes: tuple[int, int],
        periodic: tuple[bool, bool],
        width: int = 32,
        n_layers: int = 4,
        pad: int = 8,
        in_ch: int = 6,
        out_ch: int = 2,
    ) -> None:
        super().__init__()
        self.modes_y, self.modes_x = int(modes[0]), int(modes[1])
        self.periodic_y, self.periodic_x = bool(periodic[0]), bool(periodic[1])
        self.pad = int(pad)
        self.width = width

        self.lift = nn.Conv2d(in_ch, width, kernel_size=1)
        self.layers = nn.ModuleList(
            [_FourierLayer(width, self.modes_y, self.modes_x) for _ in range(n_layers)]
        )
        self.act = nn.GELU()
        self.proj1 = nn.Conv2d(width, 128, kernel_size=1)
        self.proj2 = nn.Conv2d(128, out_ch, kernel_size=1)

    def _pad_input(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        py = self.pad if not self.periodic_y else 0
        px = self.pad if not self.periodic_x else 0
        if py == 0 and px == 0:
            return x, (0, 0)
        return F.pad(x, (px, px, py, py), mode="replicate"), (py, px)

    @staticmethod
    def _crop(x: torch.Tensor, pads: tuple[int, int]) -> torch.Tensor:
        py, px = pads
        if py == 0 and px == 0:
            return x
        Ny = x.shape[-2] - 2 * py
        Nx = x.shape[-1] - 2 * px
        return x[..., py : py + Ny, px : px + Nx]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1] != self.lift.in_channels:
            raise ValueError(f"expected (B, {self.lift.in_channels}, Ny, Nx), got {tuple(x.shape)}")
        x, pads = self._pad_input(x)
        v = self.lift(x)
        for i, layer in enumerate(self.layers):
            v = layer(v)
            if i < len(self.layers) - 1:
                v = self.act(v)
        v = self.act(self.proj1(v))
        out = self.proj2(v)
        return self._crop(out, pads)


# ============================================================================================
# Reconstructor
# ============================================================================================


#: Snapshots per inference forward pass (see OperatorReconstructor.predict).
PREDICT_CHUNK: int = 64


class OperatorReconstructor(BaseReconstructor):
    """The ``Reconstructor`` for the operator-learning generalists.

    Handles ``cfg.method in {'deeponet', 'fno'}``: one model is trained per dataset with
    :class:`~src.operators.common.MaskSampler` drawing a fresh sensor configuration every
    training step (the "any-mask generalist"), so ``fit`` trains (or
    loads a cached artefact for) a model that ``predict`` then serves for every evaluation
    cell on that dataset: ``TRAIN_KEYS`` deliberately excludes ``p``/``placement``/
    ``noise_pct``/etc, which is what makes one training serve the whole controls grid.

    :class:`SpecialistFNOReconstructor` below handles ``'fno_spec'``, the one-fixed-sensor-set
    control that quantifies the generalist's accuracy penalty; it shares
    every method here except ``TRAIN_KEYS`` and how the sampler is built, so it subclasses
    this class rather than duplicating it. A registry wiring ``'deeponet'`` and ``'fno'`` to
    :class:`OperatorReconstructor` and ``'fno_spec'`` to :class:`SpecialistFNOReconstructor` in ``src/registry.py`` gives each registry
    key the right ``TRAIN_KEYS`` without needing three separate model implementations.
    """

    TRAIN_KEYS: tuple[str, ...] = GENERALIST_TRAIN_KEYS

    def __init__(self) -> None:
        super().__init__()
        self.model: nn.Module | None = None
        self.pod: "POD | None" = None
        self.sampler = None
        self.model_dir: Path | None = None

    def _build_model(self, ds: FlowDataset, cfg: RunConfig) -> nn.Module:
        method = "fno" if cfg.method == "fno_spec" else cfg.method
        if method == "deeponet":
            variant = cfg.variant
            return DeepONetSet(
                q=int(variant.get("q", 64)),
                n_freq=int(variant.get("n_freq", 16)),
            )
        if method == "fno":
            conf = fno_config_for(ds)
            variant = cfg.variant
            return FNO2d(
                modes=tuple(variant.get("modes", conf["modes"])),
                periodic=conf["periodic"],
                width=int(variant.get("width", 32)),
                n_layers=int(variant.get("n_layers", 4)),
                pad=int(variant.get("pad", 8)),
            )
        raise ValueError(f"OperatorReconstructor does not handle method {cfg.method!r}")

    def _build_sampler(self, ds: FlowDataset, cfg: RunConfig, ss: "SensorSet | None", pod: "POD"):
        from src.operators.common import MaskSampler

        return MaskSampler(ds, pod=pod, seed=derived_seed(cfg, "mask_sampler"))

    def fit(self, ds: FlowDataset, cfg: RunConfig, ss: "SensorSet | None", device: str) -> None:
        from src.linear.pod import get_pod

        self.ds, self.cfg, self.ss, self.device = ds, cfg, ss, device
        pod = get_pod(ds, r_max=min(128, ds.n_valid))
        sampler = self._build_sampler(ds, cfg, ss, pod)
        model = self._build_model(ds, cfg)

        model_dir = train_operator(model, ds, sampler, cfg, device)

        self.model = model.to(device).eval()
        self.pod = pod
        self.sampler = sampler
        self.model_dir = model_dir
        self.n_params = sum(t.numel() for t in model.parameters())
        self.extra = {"method": cfg.method}

    def predict(
        self,
        y: np.ndarray,
        keep: np.ndarray,
        ss: "SensorSet | list[SensorSet]",
        snapshot_idx: np.ndarray,
    ) -> Prediction:
        if self.model is None or self.ds is None:
            raise RuntimeError("OperatorReconstructor.predict called before fit")
        y = np.asarray(y, dtype=np.float32)
        n = y.shape[0]
        p = y.shape[1] // 2
        keep_full = self.broadcast_keep(keep, n, 2 * p)

        t0 = time.perf_counter()
        # Inference in chunks. One forward pass over a whole test split built activation
        # tensors of several GB on the cylinder (a single 2.7 GB allocation failed on
        # 2026-10-04) and three workers took the machine to 99 % memory commit. Both models act
        # on each snapshot independently, so chunking changes nothing but the peak memory.
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for a in range(0, n, PREDICT_CHUNK):
                b = min(n, a + PREDICT_CHUNK)
                ss_c = ss[a:b] if isinstance(ss, (list, tuple)) else ss
                if isinstance(self.model, DeepONetSet):
                    tokens = sensors_to_set(self.ds, y[a:b], keep_full[a:b], ss_c).to(self.device)
                    present = tokens[..., 4]
                    out = self.model.forward_grid(tokens, present, self.ds)
                else:
                    grid = scatter_to_grid(self.ds, y[a:b], keep_full[a:b], ss_c).to(self.device)
                    out = self.model(grid)
                chunks.append(out.detach().cpu().numpy())
        out_np = np.concatenate(chunks, axis=0)
        elapsed = time.perf_counter() - t0
        infer_s = elapsed / max(n, 1)

        field = out_np.astype(np.float32) * self.ds.mask[None, None, :, :]
        return Prediction(
            mean=field,
            samples=None,
            std=None,
            infer_s_per_snap=infer_s,
            infer_device=self.device,
            n_params=self.n_params,
            extra=dict(self.extra),
        )


class SpecialistFNOReconstructor(OperatorReconstructor):
    """``'fno_spec'``: FNO trained on one fixed sensor set, the control
    that quantifies the accuracy penalty the generalist pays for handling any mask. Needs
    the sensor-set fields in its trained-artefact key: one training per
    ``(dataset, p, placement, placement_seed, noise_pct)``, unlike the two generalists.
    """

    TRAIN_KEYS: tuple[str, ...] = SPECIALIST_TRAIN_KEYS

    def _build_model(self, ds: FlowDataset, cfg: RunConfig) -> nn.Module:
        conf = fno_config_for(ds)
        variant = cfg.variant
        return FNO2d(
            modes=tuple(variant.get("modes", conf["modes"])),
            periodic=conf["periodic"],
            width=int(variant.get("width", 32)),
            n_layers=int(variant.get("n_layers", 4)),
            pad=int(variant.get("pad", 8)),
        )

    def _build_sampler(self, ds: FlowDataset, cfg: RunConfig, ss: "SensorSet | None", pod: "POD"):
        from src.operators.common import MaskSampler

        if ss is None:
            raise ValueError("fno_spec is a specialist method and needs a fixed SensorSet")
        return MaskSampler.for_specialist(
            ds, ss, cfg.noise_pct, cfg.dropout_pct, pod=pod, seed=derived_seed(cfg, "mask_sampler")
        )
