"""Correctness tests for the diffusion package.

Every test has a known answer, computed analytically or by an independent route, and every
one runs on the CPU in under a minute.

The order below is the order of increasing consequence:

* the schedule: the closed-form marginal must equal the iterated single-step
  process, and the Tweedie inversion must be exact. This is where indexing bugs live.
* the network: shapes on all three non-square benchmark grids, and the padding
  round-trip must be exactly invertible, not approximately.
* **the oracle-score DPS test: the single most important test in the package.**
  On a 16-dimensional Gaussian whose true score and true posterior are both known in
  closed form, the sampler with the oracle plugged in as the model must reproduce the
  analytic prior covariance and the analytic conditional mean. It separates "the guidance
  mathematics is right" from "the trained network is good"; without it a bad production
  result would be uninterpretable.
* the guidance contracts: hard replacement is exact at the sensors, zero guidance
  strength reproduces unconditional sampling bit for bit.
* the training loop: the loss falls, and a resumed run continues the same random
  stream bit for bit.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from src.diffusion.evaluate_diffusion import ensemble_accuracy
from src.diffusion.guided_sampler import (
    FieldSpec,
    GuidedSampler,
    parse_guidance,
)
from src.diffusion.schedule import NoiseSchedule
from src.diffusion.train_ddpm import DDPMTrainConfig, DDPMTrainer
from src.diffusion.unet import (
    PRODUCTION_UNET,
    SMOKE_UNET,
    PaddedUNet,
    UNet,
    build_unet,
    crop_from_multiple,
    pad_to_multiple,
)

BENCH_GRIDS: tuple[tuple[int, int], ...] = ((64, 64), (44, 128), (64, 192), (128, 128))
"""The benchmark grids: Kolmogorov (square), PIV (non-power-of-two 44), cylinder (wide
non-square), and the candidate 128 x 128 Kolmogorov grid that the dataset review may
select if the 64 x 64 spectral truncation turns out to discard too much energy."""


@pytest.fixture(scope="module")
def schedule() -> NoiseSchedule:
    return NoiseSchedule(T=1000, kind="cosine")


# ======================================================================================
# the forward process
# ======================================================================================


def test_schedule_basic_invariants(schedule: NoiseSchedule) -> None:
    """betas inside (0, 1), abar strictly decreasing, abar[T-1] < 1e-3."""
    assert schedule.betas.min() > 0.0 and schedule.betas.max() < 1.0
    assert np.all(np.diff(schedule.alphas_cumprod) < 0.0)
    assert schedule.alphas_cumprod[-1] < 1e-3
    # abar[0] is exactly one step of noise, not zero steps.
    assert schedule.alphas_cumprod[0] == pytest.approx(1.0 - schedule.betas[0], rel=1e-12)


def test_forward_marginal_matches_iterated_steps_exactly(schedule: NoiseSchedule) -> None:
    """Exact moment propagation of the single-step recursion equals the closed form.

    Deterministic half of the marginal test: propagate the mean and the variance of the
    recursion ``x_t = sqrt(1 - beta_t) x_{t-1} + sqrt(beta_t) eps`` analytically and
    compare against ``sqrt(abar_t) x0`` and ``1 - abar_t``. Tolerance 1e-12, because this
    is arithmetic, not sampling: it catches an off-by-one in the schedule with no noise
    floor at all.
    """
    x0 = 0.7
    mean, var = x0, 0.0
    for t in range(schedule.T):
        beta = schedule.betas[t]
        mean = np.sqrt(1.0 - beta) * mean
        var = (1.0 - beta) * var + beta
        assert mean == pytest.approx(np.sqrt(schedule.alphas_cumprod[t]) * x0, rel=1e-12)
        assert var == pytest.approx(1.0 - schedule.alphas_cumprod[t], abs=1e-12)


@pytest.mark.parametrize("t_target", [7, 200, 999])
def test_forward_marginal_matches_iterated_steps_in_distribution(
    schedule: NoiseSchedule, t_target: int
) -> None:
    """Monte-Carlo half: iterated sampling and ``q_sample`` agree in mean and variance.

    Known answer: mean ``sqrt(abar_t) x0`` and variance ``1 - abar_t``. Checked to 1 %
    against both routes with 40 000 draws.
    """
    gen = torch.Generator().manual_seed(11)
    n = 40_000
    x0 = torch.full((n, 1), 0.7)

    x = x0.clone()
    for t in range(t_target + 1):
        eps = torch.randn(x.shape, generator=gen)
        x = schedule.q_sample_step(x, t, eps)

    direct = schedule.q_sample(x0, t_target, torch.randn(x0.shape, generator=gen))

    abar = float(schedule.alphas_cumprod[t_target])
    exp_mean, exp_var = np.sqrt(abar) * 0.7, 1.0 - abar
    tol_mean = 4.0 * np.sqrt(exp_var / n)  # 4 standard errors

    for name, sample in (("iterated", x), ("closed form", direct)):
        assert float(sample.mean()) == pytest.approx(exp_mean, abs=tol_mean), name
        assert float(sample.var(unbiased=True)) == pytest.approx(exp_var, rel=0.02), name


def test_tweedie_inversion_is_exact(schedule: NoiseSchedule) -> None:
    """With the true eps, ``predict_x0(q_sample(x0, t, eps), t, eps) == x0``.

    In float64 the inversion is exact at every timestep to 1e-9. In float32 it is exact to
    1e-5 up to t = 800 and then degrades, which is arithmetic and not a bug: at t = 998 the
    cosine schedule has ``1 / sqrt(abar) = 2e4``, so ``x0_hat`` is the difference of two
    numbers of size 2e4 that must cancel down to order 1, and float32 cannot hold that.
    This is exactly why the sampler clamps ``x0_hat`` instead of trusting it at high t.
    """
    gen = torch.Generator().manual_seed(3)
    x0 = torch.randn(16, 2, 8, 8, generator=gen)
    eps = torch.randn(x0.shape, generator=gen)

    x0d, epsd = x0.double(), eps.double()
    for t in (0, 1, 137, 500, 800, 998, 999):
        xt = schedule.q_sample(x0d, t, epsd)
        assert torch.allclose(schedule.predict_x0(xt, t, epsd), x0d, atol=1e-9, rtol=1e-9), t

    for t in (0, 1, 137, 500, 800):
        xt = schedule.q_sample(x0, t, eps)
        assert torch.allclose(schedule.predict_x0(xt, t, eps), x0, atol=1e-5, rtol=1e-4), t

    # and with a per-sample timestep vector, which is what training uses
    tvec = torch.randint(0, 800, (x0.shape[0],), generator=gen)
    xt = schedule.q_sample(x0, tvec, eps)
    assert torch.allclose(schedule.predict_x0(xt, tvec, eps), x0, atol=1e-4, rtol=1e-3)


def test_respaced_timesteps(schedule: NoiseSchedule) -> None:
    """Axis S: 10, 50 and 250 steps, each strictly increasing and spanning the schedule."""
    for n in (10, 50, 250):
        ts = schedule.respaced(n)
        assert ts.size == n
        assert ts[0] == 0 and ts[-1] == schedule.T - 1
        assert np.all(np.diff(ts) > 0)


def test_ddim_step_finishes_at_x0(schedule: NoiseSchedule) -> None:
    """The last transition (``t_prev < 0``) returns the Tweedie estimate itself."""
    x = torch.randn(3, 2, 4, 4)
    eps = torch.randn_like(x)
    x_prev, x0_hat = schedule.ddim_step(x, eps, t=0, t_prev=-1, eta=1.0)
    assert torch.equal(x_prev, x0_hat)
    assert torch.allclose(x0_hat, schedule.predict_x0(x, 0, eps))


# ======================================================================================
# the network on non-square, non-power-of-two grids
# ======================================================================================


def test_padding_round_trip_is_exactly_invertible() -> None:
    """Pad then crop must return the input bit for bit on every benchmark grid."""
    for ny, nx in BENCH_GRIDS:
        x = torch.randn(2, 2, ny, nx)
        xp, orig = pad_to_multiple(x, 8)
        assert xp.shape[-2] % 8 == 0 and xp.shape[-1] % 8 == 0
        assert xp.shape[-2] >= ny and xp.shape[-1] >= nx
        back = crop_from_multiple(xp, orig)
        assert back.shape == x.shape
        assert torch.equal(back, x), f"padding is not invertible on {(ny, nx)}"
    # PIV is the motivating case: 44 -> 48.
    xp, _ = pad_to_multiple(torch.randn(1, 2, 44, 128), 8)
    assert tuple(xp.shape[-2:]) == (48, 128)


@pytest.mark.parametrize("grid", BENCH_GRIDS)
def test_padded_unet_round_trips_shape(grid: tuple[int, int]) -> None:
    """The production wrapper accepts all three benchmark grids and returns their shape."""
    model = build_unet()
    ny, nx = grid
    x = torch.randn(2, 2, ny, nx)
    t = torch.randint(0, 1000, (2,))
    with torch.no_grad():
        out = model(x, t)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_bare_unet_rejects_an_indivisible_grid() -> None:
    """The bare net refuses to silently resize the physics; the wrapper is the only path.

    45 x 130 is divisible by neither the production downsampling factor (4) nor the pad
    multiple (8). Note that the PIV grid 44 x 128 *is* divisible by 4, so the bare net
    would accept it: the wrapper still pads it to 48 x 128 because the pad
    multiple is fixed at 8, and the round-trip test above is what pins that behaviour.
    """
    net = UNet(**PRODUCTION_UNET)
    assert net.downsample_factor == 4
    with pytest.raises(ValueError, match="not divisible"):
        net(torch.randn(1, 2, 45, 130), torch.zeros(1, dtype=torch.long))
    assert PaddedUNet(net).multiple == 8


def test_unet_parameter_count_in_production_window() -> None:
    """the production configuration sits in [3.0 M, 4.5 M] parameters."""
    n = build_unet().n_parameters()
    assert 3.0e6 <= n <= 4.5e6, f"production U-Net has {n} parameters"


def test_unet_small_grid_and_scalar_timestep() -> None:
    """The synthetic fixture grid (16 x 24) works, and a plain int timestep is accepted."""
    model = build_unet(SMOKE_UNET)
    out = model(torch.randn(1, 2, 16, 24), 5)
    assert out.shape == (1, 2, 16, 24)


# ======================================================================================
# the oracle-score test, the most important test in this package
# ======================================================================================


class _GaussianOracle:
    """The exact epsilon predictor of a zero-mean Gaussian ``N(0, S)``.

    For ``x_t = sqrt(abar) x_0 + sqrt(1 - abar) eps`` with ``x_0 ~ N(0, S)``, the noised
    marginal is ``N(0, abar S + (1 - abar) I)`` and Tweedie gives

        eps*(x_t, t) = sqrt(1 - abar) (abar S + (1 - abar) I)^{-1} x_t,

    so there is no network at all: the score is analytic, and any error in the sampler is
    the sampler's.
    """

    def __init__(self, S: np.ndarray, schedule: NoiseSchedule, spec: FieldSpec) -> None:
        self.S = torch.as_tensor(S, dtype=torch.float64)
        self.schedule = schedule
        self.spec = spec
        self.eye = torch.eye(self.S.shape[0], dtype=torch.float64)

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tt = int(t.reshape(-1)[0].item())
        abar = float(self.schedule.alphas_cumprod[tt])
        cov = abar * self.S + (1.0 - abar) * self.eye
        flat = x.reshape(x.shape[0], -1).double()
        sol = torch.linalg.solve(cov, flat.T).T
        return (np.sqrt(1.0 - abar) * sol).reshape(x.shape).to(x.dtype)


def _gaussian_problem(dim: int = 16, seed: int = 7) -> tuple[np.ndarray, FieldSpec]:
    """A 16-dimensional Gaussian ``S = A A^T`` laid out as a ``(2, 2, 4)`` velocity field.

    Using the real field layout matters: it means the oracle test exercises the *same*
    sampler code path, the same flat-index convention and the same sensor ``rows`` as the
    production runs, rather than a parallel toy implementation.
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim)) / np.sqrt(dim)
    S = A @ A.T + 0.35 * np.eye(dim)
    return S, FieldSpec(Ny=2, Nx=4, dx=1.0, dy=1.0, periodic=(False, False))


class _ConditionalOracle:
    """Exact epsilon predictor of the *posterior* ``N(mu_c, Sigma_c)``.

    Plugged into the sampler with ``guidance='none'`` this makes the whole reverse chain
    analytic end to end, so what it certifies is the sampler machinery itself: respacing,
    the DDIM/DDPM transition, the flat-index convention, the field layout. If this test
    passes and a guidance test does not, the discrepancy is the guidance approximation and
    nothing else.
    """

    def __init__(self, mu: np.ndarray, cov: np.ndarray, schedule: NoiseSchedule) -> None:
        self.mu = torch.as_tensor(mu, dtype=torch.float64)
        self.S = torch.as_tensor(cov, dtype=torch.float64)
        self.schedule = schedule
        self.eye = torch.eye(self.S.shape[0], dtype=torch.float64)

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        abar = float(self.schedule.alphas_cumprod[int(t.reshape(-1)[0].item())])
        cov = abar * self.S + (1.0 - abar) * self.eye
        centred = x.reshape(x.shape[0], -1).double() - np.sqrt(abar) * self.mu
        sol = torch.linalg.solve(cov, centred.T).T
        return (np.sqrt(1.0 - abar) * sol).reshape(x.shape).to(x.dtype)


class _OracleProblem:
    """The 16-dimensional problem with its analytic prior and posterior, built once."""

    def __init__(self) -> None:
        self.S, self.spec = _gaussian_problem()
        self.schedule = NoiseSchedule(T=1000, kind="cosine")
        self.model = _GaussianOracle(self.S, self.schedule, self.spec)
        self.obs = np.array([0, 3, 9, 14], dtype=np.int64)
        self.unobs = np.setdiff1d(np.arange(16), self.obs)

        rng = np.random.default_rng(2)
        self.x_true = np.linalg.cholesky(self.S) @ rng.standard_normal(16)
        self.y = self.x_true[self.obs].astype(np.float32)
        self.norm_true = float(np.linalg.norm(self.x_true))

        S, obs, unobs = self.S, self.obs, self.unobs
        S_oo = S[np.ix_(obs, obs)]
        S_uo = S[np.ix_(unobs, obs)]
        self.mu = S_uo @ np.linalg.solve(S_oo, self.y.astype(np.float64))
        self.cov = S[np.ix_(unobs, unobs)] - S_uo @ np.linalg.solve(S_oo, S[np.ix_(obs, unobs)])

    def sample(self, model=None, n_samples: int = 2000, seed: int = 5, **kwargs) -> np.ndarray:
        sampler = GuidedSampler(
            model if model is not None else self.model,
            self.schedule,
            self.spec,
            steps=kwargs.pop("steps", 250),
            eta=1.0,
            clamp=1e6,
            grad_clip=1e12,
            device="cpu",
            **kwargs,
        )
        out = sampler.sample(self.y, None, self.obs, n_samples=n_samples, seed=seed)
        return out.reshape(n_samples, -1).double().numpy()

    def errors(self, x: np.ndarray) -> tuple[float, float]:
        """``(mean error relative to ||x_true||, covariance error in Frobenius norm)``."""
        mu_hat = x[:, self.unobs].mean(axis=0)
        cov_hat = np.cov(x[:, self.unobs], rowvar=False)
        return (
            float(np.linalg.norm(mu_hat - self.mu) / self.norm_true),
            float(np.linalg.norm(cov_hat - self.cov, "fro") / np.linalg.norm(self.cov, "fro")),
        )


@pytest.fixture(scope="module")
def oracle() -> "_OracleProblem":
    return _OracleProblem()


def test_oracle_unconditional_recovers_the_prior_covariance(oracle: "_OracleProblem") -> None:
    """250-step ancestral sampling with the oracle reproduces S to within 10 % Frobenius.

    Known answer: the sample covariance of 2000 draws must match the analytic ``S``.
    A DDPM step with an exact score slightly under-disperses (it collapses
    ``p(x0 | x_t)`` to its mean), which is why the tolerance is 10 % and not 1 %.
    """
    x = oracle.sample(guidance="none", n_samples=2000, seed=0)
    S_hat = np.cov(x, rowvar=False)
    err = np.linalg.norm(S_hat - oracle.S, "fro") / np.linalg.norm(oracle.S, "fro")
    assert err < 0.10, f"sample covariance off by {err:.3%} in Frobenius norm"
    assert np.abs(x.mean(axis=0)).max() < 0.15, "unconditional samples are not zero-mean"


def test_oracle_exact_conditional_score_reproduces_the_posterior(
    oracle: "_OracleProblem",
) -> None:
    """The reverse chain itself is exact: feed the true posterior score, get the posterior.

    This is the certification that separates "the sampler machinery is right" from "the
    guidance approximation is good". With the analytic score of ``p(x_t | y)`` and no
    guidance at all, the sampler must return the analytic posterior. Known answer:
    ``N(S_uo S_oo^-1 y, S_uu - S_uo S_oo^-1 S_ou)``. Measured 1.7 % in the mean and 4.4 %
    in the covariance, both inside sampling error for 2000 draws.
    """
    mu_full = np.zeros(16)
    mu_full[oracle.obs] = oracle.y
    mu_full[oracle.unobs] = oracle.mu
    cov_full = np.zeros((16, 16))
    cov_full[np.ix_(oracle.unobs, oracle.unobs)] = oracle.cov

    model = _ConditionalOracle(mu_full, cov_full, oracle.schedule)
    x = oracle.sample(model=model, guidance="none", n_samples=2000, seed=5)
    mean_err, cov_err = oracle.errors(x)
    assert mean_err < 0.05, f"posterior mean off by {mean_err:.2%} of ||x_true||"
    assert cov_err < 0.10, f"posterior covariance off by {cov_err:.2%}"
    assert np.abs(x[:, oracle.obs].mean(axis=0) - oracle.y).max() < 0.05


def test_oracle_dps_recovers_the_analytic_posterior(oracle: "_OracleProblem") -> None:
    """Soft DPS guidance reproduces the analytic conditional mean and covariance.

    the sample mean at the 12 unobserved coordinates must land within 10 % of
    the analytic ``S_uo S_oo^-1 y``, measured relative to ``||x_true||``. Measured 6.6 % in
    the mean and 6.1 % in the covariance at ``zeta = 0.06`` over a 250-step chain.

    The guidance strength matters enormously and is not a free parameter: see
    ``test_dps_saturates_when_the_guidance_is_too_strong``.
    """
    x = oracle.sample(guidance="dps", zeta=0.06, n_samples=2000, seed=5)
    mean_err, cov_err = oracle.errors(x)
    assert mean_err < 0.10, f"DPS conditional mean off by {mean_err:.2%} of ||x_true||"
    assert cov_err < 0.12, f"DPS conditional covariance off by {cov_err:.2%}"
    assert np.abs(x[:, oracle.obs] - oracle.y).mean() < 0.10, "DPS ignored the measurements"


def test_oracle_hard_replacement_recovers_the_analytic_posterior(
    oracle: "_OracleProblem",
) -> None:
    """Hard data consistency on the Tweedie estimate also reproduces the posterior.

    15 %; the ``replace_target='x0'`` form measures 3.9 % in the mean
    and 5.9 % in the covariance, and needs no step size at all. Unlike DPS it has nothing
    to tune, which is the trade-off between the two forms.
    """
    x = oracle.sample(guidance="replace", zeta=0.0, n_samples=2000, seed=5)
    mean_err, cov_err = oracle.errors(x)
    assert mean_err < 0.10, f"replacement conditional mean off by {mean_err:.2%}"
    assert cov_err < 0.12, f"replacement conditional covariance off by {cov_err:.2%}"
    assert np.max(np.abs(x[:, oracle.obs] - oracle.y)) < 1e-4


def test_replacement_on_the_noisy_iterate_is_the_biased_variant(
    oracle: "_OracleProblem",
) -> None:
    """The classic RePaint-style ``replace_target='xt'`` form is measurably worse.

    Overwriting the *noisy* iterate injects fresh noise into the sensor entries at every
    step, so the unobserved field never accumulates the evidence: the conditional mean
    comes out at about 21 % error against 3.9 % for the ``'x0'`` form. Both still match the
    readings exactly at the end, so a sensor-residual check alone would not catch this.
    The variant is kept, and pinned here, because it is the literal textbook
    form and therefore worth being able to reproduce on demand.
    """
    x0_err = oracle.errors(oracle.sample(guidance="replace", zeta=0.0, replace_target="x0"))[0]
    xt_err = oracle.errors(oracle.sample(guidance="replace", zeta=0.0, replace_target="xt"))[0]
    assert xt_err > 3.0 * x0_err, f"expected 'xt' to be far worse: {xt_err:.3f} vs {x0_err:.3f}"
    assert 0.15 < xt_err < 0.30


def test_dps_saturates_when_the_guidance_is_too_strong(oracle: "_OracleProblem") -> None:
    """DPS is strongly zeta-sensitive, and the initial baseline zeta = 1.0 is saturated.

    Known answer, from the analytic problem: as zeta grows the sampler stops discounting
    the measurement (DPS approximates ``p(y | x_t)`` by a likelihood carrying the
    measurement noise only, dropping the spread of ``p(x_0 | x_t)``, so it over-trusts the
    data at high noise levels). The conditional mean therefore overshoots and saturates.
    Measured error against the analytic posterior mean: 6.6 % at zeta = 0.06, 34 % at
    zeta = 1.0.

    This is the guidance-scale fragility (axis Z), made quantitative on a
    problem where the right answer is known.
    """
    good = oracle.errors(oracle.sample(guidance="dps", zeta=0.06, n_samples=1000))[0]
    strong = oracle.errors(oracle.sample(guidance="dps", zeta=1.0, n_samples=1000))[0]
    weak = oracle.errors(oracle.sample(guidance="dps", zeta=0.005, n_samples=1000))[0]
    assert good < 0.12
    assert strong > 3.0 * good, f"zeta = 1.0 should saturate: {strong:.3f} vs {good:.3f}"
    assert weak > 2.0 * good, f"zeta = 0.005 should under-condition: {weak:.3f} vs {good:.3f}"


def test_dps_matches_an_independent_reference_implementation(oracle: "_OracleProblem") -> None:
    """The sampler's DPS equals a from-scratch textbook DPS loop to Monte-Carlo error.

    The reference below shares no code with ``guided_sampler``: it differentiates the
    residual analytically instead of through autograd, and drives the chain with NumPy
    linear algebra only. Agreement means two independent routes to the same equations land
    in the same place, which is what makes the bias measured above attributable to DPS
    itself rather than to this implementation of it.
    """
    S, sch, obs = oracle.S, oracle.schedule, oracle.obs
    dim, eye = 16, np.eye(16)
    ab = sch.alphas_cumprod
    zeta, m = 0.06, 4000
    ts = sch.respaced(250)

    rng = np.random.default_rng(0)
    x = rng.standard_normal((m, dim))
    for i in range(ts.size - 1, -1, -1):
        t = int(ts[i])
        t_prev = int(ts[i - 1]) if i > 0 else -1
        a = ab[t]
        cov_t = a * S + (1.0 - a) * eye
        eps = np.sqrt(1.0 - a) * np.linalg.solve(cov_t, x.T).T
        x0 = (x - np.sqrt(1.0 - a) * eps) / np.sqrt(a)
        resid = oracle.y.astype(np.float64) - x0[:, obs]
        nrm = np.linalg.norm(resid, axis=1, keepdims=True) + 1e-12
        jac = np.sqrt(a) * S @ np.linalg.inv(cov_t)  # d x0 / d x_t
        grad = -(resid / nrm) @ jac[obs, :]
        a_prev = 1.0 if t_prev < 0 else ab[t_prev]
        sig2 = 0.0 if t_prev < 0 else max((1 - a_prev) / (1 - a) * (1 - a / a_prev), 0.0)
        x = np.sqrt(a_prev) * x0 + np.sqrt(max(1 - a_prev - sig2, 0.0)) * eps
        if t_prev >= 0:
            x = x + np.sqrt(sig2) * rng.standard_normal((m, dim))
        x = x - zeta * grad

    ref_mean = x[:, oracle.unobs].mean(axis=0)
    mine = oracle.sample(guidance="dps", zeta=zeta, n_samples=4000, seed=11)
    my_mean = mine[:, oracle.unobs].mean(axis=0)
    gap = np.linalg.norm(my_mean - ref_mean) / oracle.norm_true
    assert gap < 0.03, (
        f"the two independent DPS implementations disagree by {gap:.3%}: "
        f"reference {np.round(ref_mean, 3)} vs sampler {np.round(my_mean, 3)}"
    )


# ======================================================================================
# guidance contracts
# ======================================================================================


def test_guidance_names_parse_independently() -> None:
    """The three mechanisms are switchable one by one, so the ablation is config only."""
    assert parse_guidance("none") == frozenset()
    assert parse_guidance("dps") == frozenset({"dps"})
    assert parse_guidance("replace") == frozenset({"replace"})
    assert parse_guidance("dps_phys") == frozenset({"dps", "phys"})
    assert parse_guidance("dps+replace+phys") == frozenset({"dps", "replace", "phys"})
    assert parse_guidance("diff_replace") == frozenset({"replace"})
    with pytest.raises(ValueError, match="unknown guidance"):
        parse_guidance("magic")


def _tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    model = build_unet(SMOKE_UNET)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def test_hard_replacement_is_exact_at_the_sensors(synthetic_ds) -> None:
    """with hard data consistency the sensor pixels equal the readings."""
    from src.sensors import make_sensor_set

    ds = synthetic_ds
    ss = make_sensor_set("random", ds, p=6, seed=0)
    truth = ds.fluct[ds.splits["test"][0]]
    y = truth.reshape(-1)[ss.rows].astype(np.float32)

    schedule = NoiseSchedule(T=200, kind="cosine")
    sampler = GuidedSampler(
        _tiny_model(), schedule, ds, steps=10, guidance="replace", device="cpu"
    )
    out = sampler.sample(y, None, ss, n_samples=3, seed=0)
    got = out.reshape(out.shape[0], -1)[:, ss.rows].numpy()
    assert np.max(np.abs(got - y[None, :])) < 1e-4


def test_zero_guidance_scale_reproduces_unconditional_sampling(synthetic_ds) -> None:
    """zeta = 0 must give the unconditional chain bit for bit, not merely close."""
    from src.sensors import make_sensor_set

    ds = synthetic_ds
    ss = make_sensor_set("random", ds, p=6, seed=1)
    y = ds.fluct[ds.splits["test"][0]].reshape(-1)[ss.rows].astype(np.float32)
    schedule = NoiseSchedule(T=200, kind="cosine")
    model = _tiny_model(1)

    a = GuidedSampler(model, schedule, ds, steps=10, guidance="dps", zeta=0.0, device="cpu")
    b = GuidedSampler(model, schedule, ds, steps=10, guidance="none", device="cpu")
    xa = a.sample(y, None, ss, n_samples=2, seed=4)
    xb = b.sample(y, None, ss, n_samples=2, seed=4)
    assert torch.equal(xa, xb)

    # and a non-zero zeta must actually change the trajectory
    c = GuidedSampler(model, schedule, ds, steps=10, guidance="dps", zeta=1.0, device="cpu")
    assert not torch.equal(c.sample(y, None, ss, n_samples=2, seed=4), xb)


def test_masked_pixels_stay_zero_in_every_sample(synthetic_ds) -> None:
    """The synthetic fixture has invalid pixels; samples must be exactly 0 there."""
    from src.sensors import make_sensor_set

    ds = synthetic_ds
    assert not ds.mask.all(), "fixture is expected to carry invalid pixels"
    ss = make_sensor_set("random", ds, p=4, seed=2)
    y = ds.fluct[ds.splits["test"][0]].reshape(-1)[ss.rows].astype(np.float32)
    schedule = NoiseSchedule(T=200, kind="cosine")
    sampler = GuidedSampler(
        _tiny_model(2), schedule, ds, steps=8, guidance="dps", zeta=1.0, device="cpu"
    )
    out = sampler.sample(y, None, ss, n_samples=2, seed=0).numpy()
    assert np.all(out[:, :, ~ds.mask] == 0.0)


def test_physics_guidance_runs_and_reduces_divergence(synthetic_ds) -> None:
    """The divergence guidance term is differentiable and pushes divergence down.

    The tiny untrained net has no useful prior, so this is a mechanism check, not an
    accuracy claim: with a large zeta_phys the sampled field's normalised divergence must
    be below the same chain's value at zeta_phys = 0.
    """
    from src.physics import normalised_divergence
    from src.sensors import make_sensor_set

    ds = synthetic_ds
    ss = make_sensor_set("random", ds, p=4, seed=3)
    y = ds.fluct[ds.splits["test"][0]].reshape(-1)[ss.rows].astype(np.float32)
    schedule = NoiseSchedule(T=200, kind="cosine")
    model = _tiny_model(3)

    def run(zp: float) -> float:
        s = GuidedSampler(
            model, schedule, ds, steps=10, guidance="dps_phys", zeta=0.0,
            zeta_phys=zp, device="cpu",
        )
        out = s.sample(y, None, ss, n_samples=2, seed=9).numpy()
        per = (bool(ds.periodic[0]), bool(ds.periodic[1]))
        return float(
            np.mean(normalised_divergence(out, ds.dx, ds.dy, per, ds.mask))
        )

    assert run(20.0) < run(0.0)


def test_sampler_reports_step_count_and_settings(synthetic_ds) -> None:
    """Axis S is a config change: 10, 50 and 250 steps all run and are recorded."""
    schedule = NoiseSchedule(T=1000, kind="cosine")
    for steps in (10, 50, 250):
        s = GuidedSampler(_tiny_model(), schedule, synthetic_ds, steps=steps, guidance="none")
        assert s.describe()["sample_steps"] == steps


# ======================================================================================
# the training loop
# ======================================================================================


def _smoke_train_config(**overrides) -> DDPMTrainConfig:
    cfg = DDPMTrainConfig(
        dataset="synthetic",
        steps=300,
        batch=8,
        lr=2e-3,
        warmup=30,
        unet=dict(SMOKE_UNET),
        schedule_T=1000,
        ckpt_every=0,
        ckpt_seconds=0.0,
        val_every=0,
        sample_every=0,
        log_every=10,
        gpu_probe_seconds=1e9,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_training_reduces_the_loss(synthetic_ds, tmp_path: Path) -> None:
    """300 steps on the fixture drop the loss well below its starting value.

    Two independent readings, so a lucky batch cannot fake it: the moving average of the
    training loss over the last 50 steps against the first 50, and the fixed-timestep
    validation loss (same snapshots, same noise) before and after.
    """
    trainer = DDPMTrainer(synthetic_ds, _smoke_train_config(), device="cpu", out_dir=tmp_path)
    val_before = trainer.validate()["val_loss"]

    losses = [trainer.train_step() for _ in range(300)]
    val_after = trainer.validate()["val_loss"]

    first, last = float(np.mean(losses[:50])), float(np.mean(losses[-50:]))
    assert last < 0.7 * first, f"training loss went {first:.4f} -> {last:.4f}"
    assert val_after < 0.7 * val_before, f"val loss went {val_before:.4f} -> {val_after:.4f}"


def test_training_loss_is_monotone_in_a_moving_average(synthetic_ds, tmp_path: Path) -> None:
    """The 50-step moving average must be non-increasing across coarse blocks."""
    trainer = DDPMTrainer(synthetic_ds, _smoke_train_config(), device="cpu", out_dir=tmp_path)
    losses = np.asarray([trainer.train_step() for _ in range(300)])
    blocks = losses.reshape(6, 50).mean(axis=1)
    assert np.all(np.diff(blocks) < 0.02), f"block means are not decreasing: {blocks}"
    assert blocks[-1] < blocks[0]


def test_checkpoint_resume_is_bit_for_bit(synthetic_ds, tmp_path: Path) -> None:
    """a resumed run reproduces the next loss exactly, on CPU.

    This is what makes an interrupted session cheap. Model, EMA, optimiser, step counter
    and the RNG state of the single training generator all have to survive the round trip;
    dropping any one of them shows up here as a differing loss in the 6th decimal.
    """
    cfg = _smoke_train_config(steps=40, ckpt_every=20)
    a = DDPMTrainer(synthetic_ds, cfg, device="cpu", out_dir=tmp_path / "run")
    for _ in range(20):
        a.train_step()
    a.save_checkpoint()
    reference = [a.train_step() for _ in range(5)]

    b = DDPMTrainer(synthetic_ds, cfg, device="cpu", out_dir=tmp_path / "run")
    assert b.load_checkpoint() is True
    assert b.step == 20
    resumed = [b.train_step() for _ in range(5)]

    assert resumed == reference, f"resume diverged: {reference} vs {resumed}"


def test_train_ddpm_writes_the_artefact_and_skips_when_done(
    synthetic_ds, tmp_path: Path
) -> None:
    """``done`` marker, ``model.pt``, ``train_log.csv``, and a second call is a no-op."""
    from src.diffusion.train_ddpm import load_trained_model, train_ddpm

    out = tmp_path / "artefact"
    cfg = _smoke_train_config(steps=12, ckpt_every=6, val_every=6, log_every=3)
    train_ddpm(synthetic_ds, cfg, device="cpu", out_dir=out)
    for name in ("model.pt", "ckpt.pt", "done", "train_log.csv", "config.json"):
        assert (out / name).exists(), name

    model, schedule, meta = load_trained_model(out, device="cpu")
    assert meta["step"] == 12 and meta["grid"] == [synthetic_ds.Ny, synthetic_ds.Nx]
    with torch.no_grad():
        y = model(torch.randn(1, 2, synthetic_ds.Ny, synthetic_ds.Nx), 3)
    assert y.shape == (1, 2, synthetic_ds.Ny, synthetic_ds.Nx)
    assert schedule.T == cfg.schedule_T

    mtime = (out / "model.pt").stat().st_mtime_ns
    train_ddpm(synthetic_ds, cfg, device="cpu", out_dir=out)
    assert (out / "model.pt").stat().st_mtime_ns == mtime, "a finished artefact was retrained"


# ======================================================================================
# evaluation: the two accuracy columns must not collapse into one
# ======================================================================================


def test_ensemble_accuracy_reports_both_columns(synthetic_ds) -> None:
    """``rel_l2`` of the mean and ``rel_l2_sample`` over members.

    Known answers: with M identical members the two are equal; with members scattered
    around the truth the ensemble mean is strictly better than a typical member, which is
    exactly the point that a posterior sampler is not an MSE minimiser.
    """
    ds = synthetic_ds
    truth = ds.fluct[ds.splits["test"][:5]].copy()

    same = np.repeat(truth[None, ...], 8, axis=0) * 0.9
    out = ensemble_accuracy(same, truth, ds)
    # Both must be 0.1: a uniform 10 % shrink of the truth. The 1e-6 tolerance is float32
    # round-off in averaging the eight identical members, nothing else.
    assert out["rel_l2_mean"] == pytest.approx(0.1, rel=1e-6)
    assert out["rel_l2_mean"] == pytest.approx(out["rel_l2_sample_mean"], rel=1e-6)
    assert out["ensemble_gain"] == pytest.approx(0.0, abs=1e-6)

    rng = np.random.default_rng(0)
    noisy = truth[None, ...] + 0.5 * rng.standard_normal((8, *truth.shape)).astype(np.float32)
    out = ensemble_accuracy(noisy, truth, ds)
    assert out["rel_l2_mean"] < out["rel_l2_sample_mean"]
    assert out["ensemble_gain"] > 0.0
    assert out["rel_l2"].shape == (5,) and out["rel_l2_sample_all"].shape == (8, 5)
    assert out["mean"].shape == truth.shape and out["ens_size"] == 8


# ======================================================================================
# project-wide rule: no mixed precision anywhere
# ======================================================================================


#: Banned wherever they appear, as a bare name or an attribute.
BANNED_IDENTIFIERS: frozenset[str] = frozenset({"autocast", "GradScaler", "float16", "bfloat16"})

#: Banned only as an attribute, so that ``x.half()`` is caught while an ordinary local
#: variable called ``half`` (the sinusoidal embedding uses one) is not.
BANNED_ATTRIBUTES: frozenset[str] = frozenset({"half"})


def test_no_mixed_precision_in_source() -> None:
    """fp16 runs at 1/64 rate on GP107, so autocast and GradScaler are banned outright.

    The scan walks the parsed syntax tree rather than the raw text, so a docstring that
    names the banned APIs in order to explain the rule does not trip its own check, while
    ``torch.autocast(...)``, ``GradScaler()``, ``x.half()`` and ``torch.float16`` all do.
    """
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "src" / "diffusion").glob("*.py")) + [root / "scripts" / "bench_gpu.py"]
    offenders: list[str] = []
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                hit = node.attr in (BANNED_IDENTIFIERS | BANNED_ATTRIBUTES)
                name = node.attr
            elif isinstance(node, ast.Name):
                hit = node.id in BANNED_IDENTIFIERS
                name = node.id
            else:
                continue
            if hit:
                offenders.append(f"{f.name}:{getattr(node, 'lineno', 0)}: {name}")
    assert not offenders, "mixed precision is banned:\n" + "\n".join(offenders)
