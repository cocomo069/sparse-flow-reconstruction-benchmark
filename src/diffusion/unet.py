"""Compact epsilon-prediction U-Net for 2D velocity fields.

The production configuration is the one the initial cost model was built on: ``in_ch = 2``,
``out_ch = 2``, ``base = 32``, ``mult = (1, 2, 4)``, ``n_res = 2``, attention at the lowest
level only, ``time_dim = 128``, ``GroupNorm(8)`` and ``SiLU``. That lands at about 3.8 M
parameters, inside the ``[3.0 M, 4.5 M]`` window asserted in tests/test_diffusion.py.

Note on the parameter budget: diffusion U-Nets in the literature often have 10 to 20 M
parameters. This one is smaller, both because the initial 18.9 h GPU ledger was costed on it and
because 4.29 GB of VRAM on a GP107 does not leave room for a 20 M-parameter net at batch
32 on a 64 x 192 grid. Width is a config field, so a larger net is a config change.

Non-square, non-power-of-two grids
----------------------------------
The three benchmark grids are 64 x 64 (Kolmogorov), 44 x 128 (PIV) and 64 x 192
(cylinder). 44 is not divisible by 8, so :class:`PaddedUNet` reflect-pads the field up to
the next multiple of the network's downsampling factor (at least 8:
"the U-Net wrapper pads y to 48 internally, cropped on output") and crops the output back.
Padding is added at the high-index edge of each axis, which on the PIV grid is the
free-stream side, never the wall. The pad-then-crop pair is exactly invertible and the
test suite checks it, because silently resizing the physics would corrupt every metric.
"""

from __future__ import annotations

import logging
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

#: The production configuration. Anything else is an ablation.
PRODUCTION_UNET: dict = {
    "in_ch": 2,
    "out_ch": 2,
    "base": 32,
    "mult": (1, 2, 4),
    "n_res": 2,
    "attn_levels": (2,),
    "time_dim": 128,
    "groups": 8,
    "dropout": 0.0,
}

#: A deliberately tiny configuration for unit tests and the S0 smoke sweep.
SMOKE_UNET: dict = {
    "in_ch": 2,
    "out_ch": 2,
    "base": 16,
    "mult": (1, 2),
    "n_res": 1,
    "attn_levels": (),
    "time_dim": 64,
    "groups": 8,
    "dropout": 0.0,
}

MIN_PAD_MULTIPLE: int = 8
"""Grids are padded to a multiple of at least this: PIV 44 -> 48)."""


# --------------------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------------------


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal timestep embedding, ``(B,)`` integer timesteps to ``(B, dim)`` float."""
    if dim % 2 != 0:
        raise ValueError(f"timestep embedding dim must be even, got {dim}")
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t.float().reshape(-1, 1) * freqs.reshape(1, -1)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _norm(channels: int, groups: int) -> nn.GroupNorm:
    """GroupNorm with the requested group count, reduced if it does not divide channels."""
    g = groups
    while g > 1 and channels % g != 0:
        g -= 1
    return nn.GroupNorm(g, channels)


class ResBlock(nn.Module):
    """Pre-activation residual block with an additive timestep embedding."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_dim: int,
        groups: int = 8,
        dropout: float = 0.0,
        padding_mode: str = "zeros",
    ) -> None:
        super().__init__()
        self.norm1 = _norm(in_ch, groups)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode=padding_mode)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = _norm(out_ch, groups)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode=padding_mode)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        # Zero-init the last conv: the block starts as the identity, which stabilises the
        # first few hundred training steps of a deep stack.
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(temb)).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Single-head self-attention over the spatial grid, at the lowest level only.

    Pascal (sm_61) has no flash or memory-efficient attention kernel, so
    ``scaled_dot_product_attention`` falls back to the math kernel. With at most
    16 x 48 = 768 tokens at the bottleneck that is cheap.
    """

    def __init__(self, channels: int, groups: int = 8, n_heads: int = 1) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.norm = _norm(channels, groups)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))
        q, k, v = qkv.reshape(b, 3, self.n_heads, c // self.n_heads, h * w).unbind(1)
        q, k, v = (t.transpose(-2, -1).contiguous() for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-2, -1).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    """Strided 3x3 convolution, halving both spatial axes."""

    def __init__(self, channels: int, padding_mode: str = "zeros") -> None:
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1, padding_mode=padding_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    """Nearest-neighbour upsampling followed by a 3x3 convolution."""

    def __init__(self, channels: int, padding_mode: str = "zeros") -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1, padding_mode=padding_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


# --------------------------------------------------------------------------------------
# the network
# --------------------------------------------------------------------------------------


class UNet(nn.Module):
    """Epsilon-prediction U-Net: ``forward(x, t) -> eps_hat`` with ``x`` of ``(B, C, Ny, Nx)``.

    Both spatial axes must be divisible by :attr:`downsample_factor`. Use
    :class:`PaddedUNet` for the real grids; this class never resizes anything itself.
    """

    def __init__(
        self,
        in_ch: int = 2,
        out_ch: int = 2,
        base: int = 32,
        mult: Sequence[int] = (1, 2, 4),
        n_res: int = 2,
        attn_levels: Sequence[int] = (2,),
        time_dim: int = 128,
        groups: int = 8,
        dropout: float = 0.0,
        padding_mode: str = "zeros",
    ) -> None:
        # padding_mode "circular" is for fully periodic grids (Kolmogorov). With the default
        # zero padding every 3x3 convolution sees a wall at the domain edge, and on 2026-10-03
        # the Kolmogorov diffusion mean had 13x the interior error in a 4-pixel border strip
        # while the linear methods showed none. Non-periodic grids keep zeros.
        super().__init__()
        pm = str(padding_mode)
        self.padding_mode = pm
        mult = tuple(int(m) for m in mult)
        attn = set(int(a) for a in attn_levels)
        if attn and (min(attn) < 0 or max(attn) >= len(mult)):
            raise ValueError(f"attn_levels {sorted(attn)} outside 0..{len(mult) - 1}")

        self.in_ch, self.out_ch = int(in_ch), int(out_ch)
        self.base, self.mult, self.n_res = int(base), mult, int(n_res)
        self.attn_levels, self.time_dim, self.groups = tuple(sorted(attn)), int(time_dim), int(groups)
        self.n_levels = len(mult)

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.conv_in = nn.Conv2d(in_ch, base * mult[0], 3, padding=1, padding_mode=pm)

        # -- encoder -------------------------------------------------------------------
        self.down_blocks = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        skip_channels: list[int] = [base * mult[0]]
        ch = base * mult[0]
        for level, m in enumerate(mult):
            out_c = base * m
            for _ in range(n_res):
                self.down_blocks.append(ResBlock(ch, out_c, time_dim, groups, dropout, pm))
                self.down_attn.append(
                    AttentionBlock(out_c, groups) if level in attn else nn.Identity()
                )
                ch = out_c
                skip_channels.append(ch)
            if level != self.n_levels - 1:
                self.downsamplers.append(Downsample(ch, pm))
                skip_channels.append(ch)
            else:
                self.downsamplers.append(nn.Identity())

        # -- bottleneck ----------------------------------------------------------------
        self.mid_block1 = ResBlock(ch, ch, time_dim, groups, dropout, pm)
        self.mid_attn = AttentionBlock(ch, groups)
        self.mid_block2 = ResBlock(ch, ch, time_dim, groups, dropout, pm)

        # -- decoder -------------------------------------------------------------------
        self.up_blocks = nn.ModuleList()
        self.up_attn = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        for level in reversed(range(self.n_levels)):
            out_c = base * mult[level]
            for _ in range(n_res + 1):
                self.up_blocks.append(
                    ResBlock(ch + skip_channels.pop(), out_c, time_dim, groups, dropout, pm)
                )
                self.up_attn.append(
                    AttentionBlock(out_c, groups) if level in attn else nn.Identity()
                )
                ch = out_c
            self.upsamplers.append(Upsample(ch, pm) if level != 0 else nn.Identity())

        self.norm_out = _norm(ch, groups)
        self.conv_out = nn.Conv2d(ch, out_ch, 3, padding=1, padding_mode=pm)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    # -- properties ---------------------------------------------------------------------

    @property
    def downsample_factor(self) -> int:
        """Product of the strides on the encoder path: ``2 ** (n_levels - 1)``."""
        return 2 ** (self.n_levels - 1)

    def n_parameters(self, trainable_only: bool = True) -> int:
        """Parameter count, for the CSV ``n_params`` column."""
        ps = self.parameters()
        return int(sum(p.numel() for p in ps if p.requires_grad or not trainable_only))

    # -- forward ------------------------------------------------------------------------

    def forward(self, x: torch.Tensor, t: torch.Tensor | int) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected (B, C, Ny, Nx), got {tuple(x.shape)}")
        f = self.downsample_factor
        if x.shape[-2] % f or x.shape[-1] % f:
            raise ValueError(
                f"grid {tuple(x.shape[-2:])} is not divisible by the downsampling factor "
                f"{f}; wrap the network in PaddedUNet"
            )
        if not isinstance(t, torch.Tensor):
            t = torch.full((x.shape[0],), int(t), dtype=torch.long, device=x.device)
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        temb = self.time_mlp(timestep_embedding(t, self.time_dim).to(x.dtype))

        h = self.conv_in(x)
        skips: list[torch.Tensor] = [h]
        i = 0
        for level in range(self.n_levels):
            for _ in range(self.n_res):
                h = self.down_blocks[i](h, temb)
                h = self.down_attn[i](h)
                skips.append(h)
                i += 1
            if level != self.n_levels - 1:
                h = self.downsamplers[level](h)
                skips.append(h)

        h = self.mid_block1(h, temb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, temb)

        j = 0
        for k, _level in enumerate(reversed(range(self.n_levels))):
            for _ in range(self.n_res + 1):
                h = self.up_blocks[j](torch.cat([h, skips.pop()], dim=1), temb)
                h = self.up_attn[j](h)
                j += 1
            h = self.upsamplers[k](h)

        return self.conv_out(F.silu(self.norm_out(h)))


# --------------------------------------------------------------------------------------
# padding wrapper
# --------------------------------------------------------------------------------------


def pad_to_multiple(
    x: torch.Tensor, multiple: int
) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Pad the last two axes up to a multiple of ``multiple`` at the high-index edge.

    Reflect padding is used where the pad width is strictly smaller than the axis length
    (torch's requirement); otherwise it falls back to replicate, then to zeros. Returns the
    padded tensor and the original ``(Ny, Nx, pad_y, pad_x)`` needed to crop back.
    """
    ny, nx = int(x.shape[-2]), int(x.shape[-1])
    pad_y = (-ny) % multiple
    pad_x = (-nx) % multiple
    if pad_y == 0 and pad_x == 0:
        return x, (ny, nx, 0, 0)
    pad = (0, pad_x, 0, pad_y)  # (left, right, top, bottom) over (x, y)
    if pad_x < nx and pad_y < ny:
        mode = "reflect"
    elif pad_x <= nx and pad_y <= ny:
        mode = "replicate"
    else:  # pragma: no cover - only for absurdly small grids
        mode = "constant"
    out = F.pad(x, pad, mode=mode) if mode != "constant" else F.pad(x, pad, value=0.0)
    return out, (ny, nx, pad_y, pad_x)


def crop_from_multiple(x: torch.Tensor, orig: tuple[int, int, int, int]) -> torch.Tensor:
    """Inverse of :func:`pad_to_multiple`: crop back to the original ``(Ny, Nx)``."""
    ny, nx, _pad_y, _pad_x = orig
    return x[..., :ny, :nx]


class PaddedUNet(nn.Module):
    """Wraps a :class:`UNet` so it accepts any grid, including 44 x 128 and 64 x 192.

    ``multiple`` defaults to ``max(net.downsample_factor, 8)``: PIV is padded
    44 -> 48, which needs a multiple of 8 even though the production net downsamples by 4,
    and keeping the padded grid divisible by 8 leaves headroom for a deeper ablation.
    """

    def __init__(self, net: UNet, multiple: int | None = None) -> None:
        super().__init__()
        self.net = net
        base = max(int(net.downsample_factor), MIN_PAD_MULTIPLE)
        self.multiple = int(multiple) if multiple is not None else base
        if self.multiple % net.downsample_factor:
            raise ValueError(
                f"pad multiple {self.multiple} must be a multiple of the network's "
                f"downsampling factor {net.downsample_factor}"
            )

    @property
    def downsample_factor(self) -> int:
        return self.net.downsample_factor

    def n_parameters(self, trainable_only: bool = True) -> int:
        return self.net.n_parameters(trainable_only)

    def padded_shape(self, ny: int, nx: int) -> tuple[int, int]:
        """The internal grid size for a given output grid size."""
        m = self.multiple
        return (ny + (-ny) % m, nx + (-nx) % m)

    def forward(self, x: torch.Tensor, t: torch.Tensor | int) -> torch.Tensor:
        xp, orig = pad_to_multiple(x, self.multiple)
        out = self.net(xp, t)
        return crop_from_multiple(out, orig)


def build_unet(config: dict | None = None, **overrides) -> PaddedUNet:
    """Build the production U-Net (or a variant), already wrapped for arbitrary grids."""
    cfg = dict(PRODUCTION_UNET if config is None else config)
    pad_multiple = overrides.pop("pad_multiple", None)
    cfg.update(overrides)
    net = UNet(**cfg)
    wrapped = PaddedUNet(net, multiple=pad_multiple)
    log.debug(
        "built UNet base=%d mult=%s n_res=%d attn=%s: %d parameters",
        cfg["base"],
        cfg["mult"],
        cfg["n_res"],
        cfg["attn_levels"],
        wrapped.n_parameters(),
    )
    return wrapped


if __name__ == "__main__":  # pragma: no cover - manual inspection
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    model = build_unet()
    log.info("production U-Net parameters: %d", model.n_parameters())
    for shape in ((64, 64), (44, 128), (64, 192)):
        x = torch.randn(1, 2, *shape)
        y = model(x, torch.zeros(1, dtype=torch.long))
        log.info("grid %s -> padded %s -> out %s", shape, model.padded_shape(*shape), tuple(y.shape))
