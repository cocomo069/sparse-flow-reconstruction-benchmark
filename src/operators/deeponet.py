"""DeepONet with a Deep Sets branch, for a varying sensor count.

Binding form: branch net ``b: sensors -> R^q`` encodes
the sensor readings, trunk net ``tau: R^d -> R^q`` encodes a query coordinate, and

    u_hat(xi) = sum_j b_j(y) tau_j(xi) + b_0.

Design decision: how the varying-``p`` problem is resolved
------------------------------------------------------------
A textbook DeepONet branch is a plain MLP ``R^p -> R^q``, which needs a *fixed* input width.
This project trains one generalist model per dataset across the whole sensor-count sweep
(``p`` in ``2..128``, sensor-count axis P) and across placements, so the branch must accept a
different number of sensors on every call. Two ways to make that fit a fixed-width network
exist: (a) zero-pad the raw ``2p``-length reading vector out to ``2 * p_max``, or (b) treat
the sensors as an unordered **set** and use a permutation-invariant set encoder with a
padding *mask* rather than padding the values. This module takes (b), a **Deep Sets**
branch (Zaheer et al. 2017): a per-sensor token ``[x, y, u, v, present]`` (see
``common.sensors_to_set``) goes through a shared per-token MLP, then a masked mean **and**
max pooling over the token axis, then a projection head to the branch output. Option (a) was
rejected on purpose: padding the *reading vector itself* makes "no sensor here" and "a sensor
reading exactly 0.0" indistinguishable at the padded positions, exactly the ambiguity
``common.py``'s module docstring calls out for the FNO encoding, and a fixed concatenation
order also has no natural way to be invariant to which physical sensor happens to land in
which slot when the sensor *set* (not just its size) changes between calls. The set encoder
gets both for free: pooling only ever sees "present" tokens (padding and dropped sensors are
identical to it, see ``common.sensors_to_set``), and it is invariant to token order by
construction.
"""

from __future__ import annotations

import logging
import math

from src import paths  # noqa: F401  (sets HDF5 env var and sys.path before anything else)

import numpy as np
import torch
from torch import nn

from src.datasets import FlowDataset
from src.operators.common import _coord_grids

log = logging.getLogger(__name__)


class _FourierFeatures(nn.Module):
    """Fixed (non-learned) NeRF-style positional encoding of a low-dimensional coordinate.

    ``xi`` in ``[-1, 1]^d`` maps to ``concat(sin(2 pi 2^k xi), cos(2 pi 2^k xi))`` for
    ``k = 0 .. n_freq - 1`` and every coordinate dimension, giving the trunk network a
    high-frequency-capable input the way plain coordinates famously do not (Tancik et al.
    2020): an MLP fed raw ``(x, y)`` learns only very low-frequency functions of position.
    """

    def __init__(self, n_freq: int = 16, in_dim: int = 2) -> None:
        super().__init__()
        freqs = (2.0 ** torch.arange(n_freq)).float() * math.pi
        self.register_buffer("freqs", freqs)
        self.in_dim = in_dim
        self.out_dim = in_dim * n_freq * 2

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        # xy: (..., in_dim) -> (..., in_dim, n_freq) -> (..., out_dim)
        proj = xy[..., None] * self.freqs
        feat = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return feat.flatten(start_dim=-2)


class DeepONetSet(nn.Module):
    """DeepONet: a masked Deep Sets branch and a Fourier-feature trunk.

    * branch: per-sensor token MLP ``5 -> 128 -> 128`` (shared weights across sensors),
      masked mean **and** max pooling over the (padded) sensor axis, ``256 -> 128 -> 2q``.
    * trunk: Fourier features (16 frequencies) of the query coordinate, ``64 -> 128 -> 128
      -> 128 -> 2q``.
    * output: the branch and trunk vectors are each split into two halves of size ``q``, one
      per velocity component, and combined as ``u_hat = b_u . tau_u + bias_u``,
      ``v_hat = b_v . tau_v + bias_v``. This is the standard inner-product form applied
      per-component with two independent bases sharing one branch/trunk backbone, the
      natural generalisation of the scalar-output form to a 2-component velocity field.

    Because the trunk depends only on the query coordinate, it can be evaluated at points
    the model never saw sensors or targets at (the "zero-shot query" property of DeepONet): :meth:`forward` takes an explicit ``xy`` and
    :meth:`forward_grid` is a convenience that queries a dataset's own pixel grid (what the
    training loop and every fixed-grid evaluation in this benchmark use), so evaluating on a
    finer or coarser grid than training is one call to :meth:`forward` with a different
    ``xy``, no retraining and no architecture change.
    """

    def __init__(
        self,
        q: int = 64,
        n_freq: int = 16,
        token_hidden: int = 128,
        trunk_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.q = q
        self.token_mlp = nn.Sequential(
            nn.Linear(5, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, token_hidden),
            nn.GELU(),
        )
        self.pool_proj = nn.Sequential(
            nn.Linear(2 * token_hidden, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 2 * q),
        )
        self.fourier = _FourierFeatures(n_freq=n_freq, in_dim=2)
        self.trunk = nn.Sequential(
            nn.Linear(self.fourier.out_dim, trunk_hidden),
            nn.GELU(),
            nn.Linear(trunk_hidden, trunk_hidden),
            nn.GELU(),
            nn.Linear(trunk_hidden, trunk_hidden),
            nn.GELU(),
            nn.Linear(trunk_hidden, 2 * q),
        )
        self.bias = nn.Parameter(torch.zeros(2))

    # -- branch -----------------------------------------------------------------------------

    def branch(self, tokens: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """``(B, p_max, 5)``, ``(B, p_max)`` -> ``(B, 2q)``. Permutation-invariant in the
        ``p_max`` axis: masked mean and masked max are both symmetric functions of
        the (token, present) pairs, so any joint permutation of the two along that axis
        leaves the result unchanged up to floating-point summation order.
        """
        h = self.token_mlp(tokens)  # (B, p_max, H)
        pres = present.to(h.dtype).unsqueeze(-1)  # (B, p_max, 1)
        denom = pres.sum(dim=1).clamp_min(1.0)
        mean = (h * pres).sum(dim=1) / denom
        neg_inf = torch.finfo(h.dtype).min
        h_masked = torch.where(pres.bool(), h, torch.full_like(h, neg_inf))
        mx, _ = h_masked.max(dim=1)
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))  # guard: no present tokens
        pooled = torch.cat([mean, mx], dim=-1)  # (B, 2H)
        return self.pool_proj(pooled)  # (B, 2q)

    # -- trunk ------------------------------------------------------------------------------

    def trunk_forward(self, xy: torch.Tensor) -> torch.Tensor:
        """``(..., 2)`` query coordinates in ``[-1, 1]`` -> ``(..., 2q)``."""
        return self.trunk(self.fourier(xy))

    # -- combine ------------------------------------------------------------------------------

    def forward(self, tokens: torch.Tensor, present: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """``xy`` is ``(Q, 2)`` (one query set shared by the whole batch) or ``(B, Q, 2)``
        (per-sample queries). Returns ``(B, 2, Q)``.
        """
        b = self.branch(tokens, present)  # (B, 2q)
        bu, bv = b[..., : self.q], b[..., self.q :]
        tau = self.trunk_forward(xy)  # (Q, 2q) or (B, Q, 2q)
        tu, tv = tau[..., : self.q], tau[..., self.q :]
        if tau.dim() == 2:
            u = torch.einsum("bq,nq->bn", bu, tu) + self.bias[0]
            v = torch.einsum("bq,nq->bn", bv, tv) + self.bias[1]
        elif tau.dim() == 3:
            u = torch.einsum("bq,bnq->bn", bu, tu) + self.bias[0]
            v = torch.einsum("bq,bnq->bn", bv, tv) + self.bias[1]
        else:
            raise ValueError(f"xy must be (Q,2) or (B,Q,2), got trunk output {tau.shape}")
        return torch.stack([u, v], dim=1)

    def forward_grid(self, tokens: torch.Tensor, present: torch.Tensor, ds: FlowDataset) -> torch.Tensor:
        """Convenience: query ``ds``'s own pixel grid, reshaped to ``(B, 2, Ny, Nx)``."""
        xy = grid_query_points(ds, tokens.device)
        out = self.forward(tokens, present, xy)  # (B, 2, Ny*Nx)
        return out.view(tokens.shape[0], 2, ds.Ny, ds.Nx)


def grid_query_points(ds: FlowDataset, device: "torch.device | str | None" = None) -> torch.Tensor:
    """``(Ny*Nx, 2)`` normalised ``(x, y)`` query coordinates of every pixel of ``ds``, in
    the flattening order ``pix = iy * Nx + ix``, so
    ``forward_grid``'s reshape back to ``(Ny, Nx)`` lines up with every other module.
    """
    x_norm, y_norm = _coord_grids(ds)  # each (Ny, Nx)
    xy = torch.from_numpy(
        np.stack([x_norm.reshape(-1), y_norm.reshape(-1)], axis=-1)
    ).float()
    if device is not None:
        xy = xy.to(device)
    return xy
