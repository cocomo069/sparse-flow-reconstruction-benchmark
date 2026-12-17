"""The forward noise schedule and every quantity derived from it.

The whole of diffusion indexing lives in this one module, because almost every subtle
diffusion bug is an off-by-one in ``alpha_bar``. The conventions here are fixed and every
other module in the package reads them rather than recomputing anything.

Conventions
-----------
Timesteps are integers ``t`` in ``[0, T - 1]``. The forward process is

    x_t = sqrt(abar[t]) * x_0 + sqrt(1 - abar[t]) * eps,      eps ~ N(0, I),

with ``abar[t] = prod_{s <= t} (1 - beta[s])``, so that ``abar[0] = 1 - beta[0]`` is
already one step of noise and ``abar[T - 1]`` is essentially zero (asserted below 1e-3). The single-step transition that composes into the marginal above is

    x_t = sqrt(1 - beta[t]) * x_{t - 1} + sqrt(beta[t]) * eps_t,

with ``x_{-1} := x_0``. ``NoiseSchedule.q_sample_step`` implements exactly that recursion
and the test suite checks that iterating it agrees with the closed form.

The master arrays are float64 NumPy (the schedule is computed once, and float32 cumulative
products over 1000 steps lose accuracy where ``abar`` is tiny); float32 torch copies live
on whatever device the model is on.

Sampling uses one generalised transition, ``ddim_step``, written directly in terms of
``abar[t]`` and ``abar[t_prev]``. With ``eta = 1`` it is DDPM ancestral sampling, with
``eta = 0`` it is deterministic DDIM, and because it never touches ``beta`` it is correct
on an arbitrary respaced subsequence of timesteps (sampling-step axis S: 10, 50, 250 steps).
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import torch

log = logging.getLogger(__name__)

T_DEFAULT: int = 1000
"""Number of training timesteps."""

MAX_BETA: float = 0.999
"""Cosine-schedule beta clip (Nichol and Dhariwal 2021)."""


# --------------------------------------------------------------------------------------
# beta schedules
# --------------------------------------------------------------------------------------


def cosine_betas(T: int = T_DEFAULT, s: float = 0.008, max_beta: float = MAX_BETA) -> np.ndarray:
    """Nichol and Dhariwal cosine schedule, returned as ``betas`` of shape ``(T,)``.

    ``f(i) = cos(((i / T) + s) / (1 + s) * pi / 2) ** 2`` and ``abar_cos(i) = f(i) / f(0)``
    for ``i = 0 .. T``; ``beta[t] = 1 - abar_cos(t + 1) / abar_cos(t)`` clipped at
    ``max_beta``. The clip is what keeps the final steps numerically sane.
    """
    i = np.arange(T + 1, dtype=np.float64)
    f = np.cos(((i / T) + s) / (1.0 + s) * (np.pi / 2.0)) ** 2
    abar_cos = f / f[0]
    betas = 1.0 - abar_cos[1:] / abar_cos[:-1]
    return np.clip(betas, 0.0, max_beta)


def linear_betas(
    T: int = T_DEFAULT, beta_start: float = 1e-4, beta_end: float = 0.02
) -> np.ndarray:
    """The original DDPM linear schedule (kept for the ablation, not the default)."""
    return np.linspace(beta_start, beta_end, T, dtype=np.float64)


# --------------------------------------------------------------------------------------
# NoiseSchedule
# --------------------------------------------------------------------------------------


class NoiseSchedule:
    """Precomputed forward-process quantities, on CPU in float64 and on device in float32.

    Parameters
    ----------
    T
        Number of training timesteps.
    kind
        ``'cosine'`` (default or ``'linear'``.
    device
        Device for the float32 copies. ``to()`` moves them later.

    Attributes
    ----------
    betas, alphas, alphas_cumprod, alphas_cumprod_prev
        float64 NumPy masters of shape ``(T,)``. ``alphas_cumprod_prev[0] = 1``.
    sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod
        float64 NumPy, the two coefficients of the closed-form marginal.
    posterior_variance
        ``beta_tilde[t] = beta[t] * (1 - abar[t-1]) / (1 - abar[t])``, the DDPM ancestral
        variance on the full (unrespaced) schedule. Sampling does not use it (``ddim_step``
        derives its own variance so that respacing is correct), it is kept for reference
        and for the schedule self-check.
    """

    def __init__(
        self,
        T: int = T_DEFAULT,
        kind: str = "cosine",
        device: str | torch.device = "cpu",
        *,
        s: float = 0.008,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ) -> None:
        if T < 2:
            raise ValueError(f"T must be at least 2, got {T}")
        kind = str(kind).lower()
        if kind == "cosine":
            betas = cosine_betas(T, s=s)
        elif kind == "linear":
            betas = linear_betas(T, beta_start=beta_start, beta_end=beta_end)
        else:
            raise ValueError(f"unknown schedule kind {kind!r}, expected 'cosine' or 'linear'")

        self.T: int = int(T)
        self.kind: str = kind

        self.betas: np.ndarray = betas
        self.alphas: np.ndarray = 1.0 - betas
        self.alphas_cumprod: np.ndarray = np.cumprod(self.alphas)
        self.alphas_cumprod_prev: np.ndarray = np.concatenate(
            [np.ones(1, dtype=np.float64), self.alphas_cumprod[:-1]]
        )

        ab = self.alphas_cumprod
        self.sqrt_alphas_cumprod: np.ndarray = np.sqrt(ab)
        self.sqrt_one_minus_alphas_cumprod: np.ndarray = np.sqrt(1.0 - ab)
        self.sqrt_recip_alphas_cumprod: np.ndarray = np.sqrt(1.0 / ab)
        self.sqrt_recipm1_alphas_cumprod: np.ndarray = np.sqrt(1.0 / ab - 1.0)
        self.posterior_variance: np.ndarray = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - ab)
        )

        self._validate()

        self.device: torch.device = torch.device(device)
        self._buffers: dict[str, torch.Tensor] = {}
        self._build_buffers()

    # -- construction helpers -----------------------------------------------------------

    def _validate(self) -> None:
        if not np.all((self.betas > 0.0) & (self.betas < 1.0)):
            raise ValueError("betas must lie strictly inside (0, 1)")
        if not np.all(np.diff(self.alphas_cumprod) < 0.0):
            raise ValueError("alphas_cumprod must be strictly decreasing")
        if self.alphas_cumprod[-1] >= 1e-3:
            raise ValueError(
                f"alphas_cumprod[T-1] = {self.alphas_cumprod[-1]:.3e} is not small enough; "
                "the forward process does not reach pure noise"
            )

    _BUFFER_NAMES: tuple[str, ...] = (
        "betas",
        "alphas",
        "alphas_cumprod",
        "alphas_cumprod_prev",
        "sqrt_alphas_cumprod",
        "sqrt_one_minus_alphas_cumprod",
        "sqrt_recip_alphas_cumprod",
        "sqrt_recipm1_alphas_cumprod",
        "posterior_variance",
    )

    def _build_buffers(self) -> None:
        self._buffers = {
            name: torch.as_tensor(
                getattr(self, name), dtype=torch.float32, device=self.device
            )
            for name in self._BUFFER_NAMES
        }

    def to(self, device: str | torch.device) -> "NoiseSchedule":
        """Move the float32 copies to ``device``; returns self so calls can be chained."""
        device = torch.device(device)
        if device != self.device:
            self.device = device
            self._build_buffers()
        return self

    def __repr__(self) -> str:  # pragma: no cover - debugging convenience
        return (
            f"NoiseSchedule(T={self.T}, kind={self.kind!r}, device={self.device}, "
            f"abar[0]={self.alphas_cumprod[0]:.6f}, abar[-1]={self.alphas_cumprod[-1]:.3e})"
        )

    # -- indexed access -----------------------------------------------------------------

    def buffer(self, name: str) -> torch.Tensor:
        """The float32 device copy of one master array."""
        return self._buffers[name]

    def abar(self, t: int | np.ndarray | torch.Tensor) -> torch.Tensor:
        """``alphas_cumprod[t]`` as a float32 tensor on the schedule's device."""
        return self._gather("alphas_cumprod", t)

    def abar64(self, t: int | np.ndarray | torch.Tensor) -> torch.Tensor:
        """``alphas_cumprod[t]`` in float64, from the NumPy master."""
        return self._gather("alphas_cumprod", t, float64=True)

    def _gather(
        self, name: str, t: int | np.ndarray | torch.Tensor, float64: bool = False
    ) -> torch.Tensor:
        """One coefficient array indexed at ``t``.

        ``float64=True`` reads the NumPy master instead of the float32 device copy. That
        matters at large ``t``, where ``1 / sqrt(abar)`` reaches 2e4 on the cosine schedule
        and a float32 coefficient would inject a 1e-3 absolute error into the Tweedie
        estimate through catastrophic cancellation.
        """
        buf = self._buffers[name]
        if isinstance(t, torch.Tensor):
            idx = t.to(device=buf.device, dtype=torch.long)
        else:
            idx = torch.as_tensor(np.asarray(t), dtype=torch.long, device=buf.device)
        if float64:
            master = torch.as_tensor(getattr(self, name), dtype=torch.float64, device=buf.device)
            return master[idx]
        return buf[idx]

    @staticmethod
    def _expand(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """Reshape a scalar or ``(B,)`` coefficient to broadcast against ``like``."""
        if v.ndim == 0:
            return v
        return v.reshape(v.shape[0], *((1,) * (like.ndim - 1)))

    def coef(
        self, name: str, t: int | np.ndarray | torch.Tensor, like: torch.Tensor
    ) -> torch.Tensor:
        """One schedule coefficient, broadcast-ready against ``like`` and on its device."""
        v = self._gather(name, t, float64=(like.dtype == torch.float64))
        v = v.to(device=like.device, dtype=like.dtype)
        return self._expand(v, like)

    # -- forward process ----------------------------------------------------------------

    def q_sample(
        self,
        x0: torch.Tensor,
        t: int | np.ndarray | torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        """Closed-form marginal ``x_t = sqrt(abar[t]) x0 + sqrt(1 - abar[t]) eps``.

        ``t`` is an int (all samples at the same timestep) or a ``(B,)`` integer array.
        """
        a = self.coef("sqrt_alphas_cumprod", t, x0)
        b = self.coef("sqrt_one_minus_alphas_cumprod", t, x0)
        return a * x0 + b * eps

    def q_sample_step(
        self, x_prev: torch.Tensor, t: int | np.ndarray | torch.Tensor, eps: torch.Tensor
    ) -> torch.Tensor:
        """Single forward step ``x_t = sqrt(1 - beta[t]) x_{t-1} + sqrt(beta[t]) eps``.

        Iterating this from ``x_0`` for ``t = 0 .. k`` must reproduce the distribution of
        ``q_sample(x0, k, eps)``. That equivalence is the schedule's main unit test.
        """
        beta = self.coef("betas", t, x_prev)
        return torch.sqrt(1.0 - beta) * x_prev + torch.sqrt(beta) * eps

    def predict_x0(
        self,
        xt: torch.Tensor,
        t: int | np.ndarray | torch.Tensor,
        eps_hat: torch.Tensor,
    ) -> torch.Tensor:
        """Tweedie estimate ``x0_hat = (x_t - sqrt(1 - abar) eps_hat) / sqrt(abar)``.

        With the true ``eps`` this inverts :meth:`q_sample` exactly.
        """
        a = self.coef("sqrt_recip_alphas_cumprod", t, xt)
        b = self.coef("sqrt_recipm1_alphas_cumprod", t, xt)
        return a * xt - b * eps_hat

    def predict_eps(
        self,
        xt: torch.Tensor,
        t: int | np.ndarray | torch.Tensor,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        """The noise implied by a clean field and a noisy state (inverse of predict_x0)."""
        a = self.coef("sqrt_recip_alphas_cumprod", t, xt)
        b = self.coef("sqrt_recipm1_alphas_cumprod", t, xt)
        return (a * xt - x0) / b

    def score_from_eps(
        self, eps_hat: torch.Tensor, t: int | np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """``grad_x log p_t(x_t) = -eps_hat / sqrt(1 - abar[t])``."""
        b = self.coef("sqrt_one_minus_alphas_cumprod", t, eps_hat)
        return -eps_hat / b

    # -- respacing and the reverse transition -------------------------------------------

    def respaced(self, n_steps: int) -> np.ndarray:
        """Strided timesteps for an ``n_steps``-step reverse chain, including 0 and T-1.

        Returned increasing; the sampler walks it backwards. Duplicates that appear when
        ``n_steps`` is close to ``T`` are removed, so the returned length can be slightly
        below ``n_steps`` only when ``n_steps > T``.
        """
        n_steps = int(n_steps)
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        if n_steps >= self.T:
            return np.arange(self.T, dtype=np.int64)
        ts = np.linspace(0.0, self.T - 1, n_steps)
        ts = np.unique(np.rint(ts).astype(np.int64))
        if ts[0] != 0 or ts[-1] != self.T - 1:  # pragma: no cover - defensive
            raise AssertionError("respaced timesteps must include 0 and T-1")
        return ts

    def ddim_step(
        self,
        xt: torch.Tensor,
        eps_hat: torch.Tensor,
        t: int,
        t_prev: int,
        eta: float = 1.0,
        noise: torch.Tensor | None = None,
        x0_hat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One reverse transition from ``t`` to ``t_prev`` on an arbitrary subsequence.

        ``t_prev < 0`` means "finish": ``abar_prev = 1``, the step becomes deterministic
        and returns ``x0_hat`` itself.

        With ``eta = 1`` this reproduces DDPM ancestral sampling (on the full schedule it
        equals the usual posterior mean and variance ``beta_tilde``); with ``eta = 0`` it
        is deterministic DDIM. Returns ``(x_prev, x0_hat)``.

        Passing ``x0_hat`` skips its recomputation (the guided sampler already has it, and
        may have clamped it, in which case the step must use the clamped value).
        """
        ab_t = self.coef("alphas_cumprod", t, xt)
        if x0_hat is None:
            x0_hat = self.predict_x0(xt, t, eps_hat)

        if t_prev < 0:
            return x0_hat, x0_hat

        ab_prev = self.coef("alphas_cumprod", t_prev, xt)
        # DDIM (Song et al. 2021) eq. 12, written with abar only so respacing is exact.
        sigma_sq = (
            (eta**2)
            * ((1.0 - ab_prev) / (1.0 - ab_t))
            * (1.0 - ab_t / ab_prev)
        )
        sigma_sq = torch.clamp(sigma_sq, min=0.0)
        dir_coef = torch.clamp(1.0 - ab_prev - sigma_sq, min=0.0).sqrt()
        x_prev = torch.sqrt(ab_prev) * x0_hat + dir_coef * eps_hat
        if eta > 0.0:
            if noise is None:
                raise ValueError("ddim_step with eta > 0 needs an explicit noise tensor")
            x_prev = x_prev + sigma_sq.sqrt() * noise
        return x_prev, x0_hat

    # -- convenience --------------------------------------------------------------------

    def sample_timesteps(
        self, batch: int, generator: torch.Generator, device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        """Uniform timesteps in ``[0, T)`` for a training batch, from an explicit RNG."""
        return torch.randint(
            0, self.T, (batch,), generator=generator, device=device, dtype=torch.long
        )

    def state_dict(self) -> dict:
        """Everything needed to rebuild an identical schedule."""
        return {"T": self.T, "kind": self.kind}

    @classmethod
    def from_state_dict(
        cls, state: dict, device: str | torch.device = "cpu"
    ) -> "NoiseSchedule":
        return cls(T=int(state["T"]), kind=str(state["kind"]), device=device)


def marginal_moments(
    schedule: NoiseSchedule, x0: np.ndarray, ts: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic mean and variance of ``x_t`` for a fixed ``x0``, for reference in tests."""
    ab = schedule.alphas_cumprod[np.asarray(ts, dtype=np.int64)]
    mean = np.sqrt(ab)[:, None] * np.asarray(x0, dtype=np.float64).reshape(1, -1)
    var = np.repeat((1.0 - ab)[:, None], mean.shape[1], axis=1)
    return mean, var


if __name__ == "__main__":  # pragma: no cover - manual inspection
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sch = NoiseSchedule()
    log.info("%s", sch)
    for n in (10, 50, 250):
        ts = sch.respaced(n)
        log.info("respaced(%d): len=%d first=%s last=%s", n, ts.size, ts[:4], ts[-4:])
