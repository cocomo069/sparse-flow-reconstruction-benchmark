"""Tests for src/metrics.py, each with a known answer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.metrics import (
    aggregate,
    crps_ensemble,
    crps_gaussian,
    ensemble_to_gaussian,
    miscalibration_area,
    picp,
    pod_coef_error,
    rel_l2,
    rel_l2_per_component,
    reliability_curve,
)


# ============================================================================================
# relative L2
# ============================================================================================


def test_rel_l2_self_is_zero_and_zero_prediction_is_one():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 2, 10, 14))
    mask = np.ones((10, 14), dtype=bool)
    mask[0, 0] = False

    assert np.allclose(rel_l2(x, x, mask), 0.0, atol=1e-12)
    assert np.allclose(rel_l2(np.zeros_like(x), x, mask), 1.0, atol=1e-12)

    per_c = rel_l2_per_component(x, x, mask)
    assert per_c.shape == (6, 2)
    assert np.allclose(per_c, 0.0, atol=1e-12)
    assert np.allclose(rel_l2_per_component(np.zeros_like(x), x, mask), 1.0, atol=1e-12)


def test_rel_l2_supports_ensemble_leading_axis_for_rel_l2_sample():
    #: rel_l2_sample = mean over members of rel_l2(sample_m, x); a
    # deterministic method's single "member" must equal rel_l2 of the mean exactly.
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 2, 8, 8))
    mask = np.ones((8, 8), dtype=bool)

    mean_err = rel_l2(x, x, mask)
    samples = x[None, ...]  # M=1
    sample_err = rel_l2(samples, x, mask).mean(axis=0)
    np.testing.assert_allclose(sample_err, mean_err, atol=1e-12)

    samples_m = np.stack([x, x + 0.1, x - 0.1], axis=0)  # M=3
    per_member = rel_l2(samples_m, x, mask)
    assert per_member.shape == (3, 5)


# ============================================================================================
# POD coefficient error
# ============================================================================================


def _orthonormal_pod(n: int, r_max: int, seed: int, n_train: int = 500):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, r_max))
    psi, _ = np.linalg.qr(a)  # orthonormal columns
    sigma = np.sort(rng.uniform(1.0, 10.0, size=r_max))[::-1]
    return SimpleNamespace(psi=psi, sigma=sigma, n_train=n_train)


def test_pod_coef_error_of_truth_is_zero():
    Ny, Nx = 6, 8
    n = 2 * Ny * Nx
    pod = _orthonormal_pod(n, r_max=12, seed=0)
    rng = np.random.default_rng(2)
    a_true = rng.normal(size=12)
    x_flat = pod.psi @ a_true
    x = x_flat.reshape(2, Ny, Nx)

    err = pod_coef_error(x, x, pod, n_modes=10)
    assert err.shape == (10,)
    assert np.allclose(err, 0.0, atol=1e-10)


def test_pod_coef_error_ignores_orthogonal_mode_11_perturbation():
    Ny, Nx = 6, 8
    n = 2 * Ny * Nx
    pod = _orthonormal_pod(n, r_max=12, seed=3)
    rng = np.random.default_rng(4)
    a_true = rng.normal(size=12)
    x_flat = pod.psi @ a_true
    x = x_flat.reshape(2, Ny, Nx)

    # perturb ONLY along mode index 10 (the 11th mode, zero-based), orthogonal to modes 0..9
    perturbed_flat = x_flat + 5.0 * pod.psi[:, 10]
    xhat = perturbed_flat.reshape(2, Ny, Nx)

    err = pod_coef_error(xhat, x, pod, n_modes=10)
    assert np.allclose(err, 0.0, atol=1e-8)


# ============================================================================================
# CRPS
# ============================================================================================


def test_crps_ensemble_deterministic_equals_mae_exactly():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(4, 2, 12, 16))
    xhat = rng.normal(size=(4, 2, 12, 16))
    mask = np.ones((12, 16), dtype=bool)

    samples = xhat[None, ...]  # M = 1: a deterministic "ensemble"
    crps = crps_ensemble(samples, x, mask)
    mae = np.mean(np.abs(xhat - x), axis=(-3, -2, -1))
    np.testing.assert_allclose(crps, mae, atol=1e-12, rtol=1e-12)


def test_crps_ensemble_identical_members_equals_mae():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(3, 2, 10, 10))
    xhat = rng.normal(size=(3, 2, 10, 10))
    mask = np.ones((10, 10), dtype=bool)

    samples = np.broadcast_to(xhat[None, ...], (8, 3, 2, 10, 10)).copy()  # M = 8, all equal
    crps = crps_ensemble(samples, x, mask)
    mae = np.mean(np.abs(xhat - x), axis=(-3, -2, -1))
    np.testing.assert_allclose(crps, mae, atol=1e-11, rtol=1e-11)


def test_crps_ensemble_matches_gaussian_closed_form_for_large_ensemble():
    rng = np.random.default_rng(7)
    Ny, Nx = 6, 6
    mu = rng.normal(size=(1, 2, Ny, Nx))
    sigma = rng.uniform(0.5, 2.0, size=(1, 2, Ny, Nx))
    x = mu + sigma * rng.normal(size=(1, 2, Ny, Nx))
    mask = np.ones((Ny, Nx), dtype=bool)

    M = 4000
    samples = mu + sigma * rng.normal(size=(M, 1, 2, Ny, Nx))
    crps_emp = crps_ensemble(samples, x, mask)
    crps_closed = crps_gaussian(mu, sigma, x, mask)

    rel = np.abs(crps_emp - crps_closed) / crps_closed
    assert np.all(rel < 0.02), f"rel={rel}"


def test_crps_is_minimised_by_the_true_distribution():
    rng = np.random.default_rng(8)
    N, Ny, Nx, M = 5, 40, 40, 100
    mu, s = 0.0, 1.0
    mask = np.ones((Ny, Nx), dtype=bool)

    truth = rng.normal(mu, s, size=(N, 2, Ny, Nx))
    ens_correct = rng.normal(mu, s, size=(M, N, 2, Ny, Nx))
    ens_biased = rng.normal(mu + 1.0, s, size=(M, N, 2, Ny, Nx))
    ens_overdispersed = rng.normal(mu, s * 3.0, size=(M, N, 2, Ny, Nx))

    crps_correct = crps_ensemble(ens_correct, truth, mask).mean()
    crps_biased = crps_ensemble(ens_biased, truth, mask).mean()
    crps_over = crps_ensemble(ens_overdispersed, truth, mask).mean()

    assert crps_correct < crps_biased, f"{crps_correct} vs biased {crps_biased}"
    assert crps_correct < crps_over, f"{crps_correct} vs overdispersed {crps_over}"


# ============================================================================================
# PICP / reliability
# ============================================================================================


def test_picp_well_calibrated_gaussian_matches_nominal():
    rng = np.random.default_rng(9)
    Ny, Nx = 250, 200  # 1e5 pixel-components
    mask = np.ones((Ny, Nx), dtype=bool)
    mu = np.zeros((1, 2, Ny, Nx))
    sigma = np.ones((1, 2, Ny, Nx))
    x = mu + sigma * rng.normal(size=(1, 2, Ny, Nx))

    levels = (0.5, 0.8, 0.95)
    cov = picp(mu, sigma, x, mask, levels=levels)[0]
    for p, c in zip(levels, cov):
        assert abs(c - p) < 0.015, f"level {p}: empirical {c}"

    nominal, empirical = reliability_curve(mu, sigma, x, mask)
    area = miscalibration_area(nominal, empirical)
    assert area < 0.01, f"area={area}"


def test_picp_halved_sigma_matches_analytic_underdispersion():
    rng = np.random.default_rng(10)
    Ny, Nx = 250, 200
    mask = np.ones((Ny, Nx), dtype=bool)
    mu = np.zeros((1, 2, Ny, Nx))
    true_sigma = np.ones((1, 2, Ny, Nx))
    x = mu + true_sigma * rng.normal(size=(1, 2, Ny, Nx))

    halved_sigma = true_sigma / 2.0
    cov95 = picp(mu, halved_sigma, x, mask, levels=(0.95,))[0, 0]
    assert 0.65 <= cov95 <= 0.72, f"picp95={cov95}"


def test_picp_underdispersed_ensemble_is_below_nominal():
    rng = np.random.default_rng(11)
    Ny, Nx = 250, 200
    mask = np.ones((Ny, Nx), dtype=bool)
    M = 8

    true_sigma = 1.0
    under_sigma = 0.5
    x = rng.normal(0.0, true_sigma, size=(1, 2, Ny, Nx))
    samples = rng.normal(0.0, under_sigma, size=(M, 1, 2, Ny, Nx))

    mu_hat, sigma_hat = ensemble_to_gaussian(samples)
    levels = (0.5, 0.8, 0.95)
    cov = picp(mu_hat, sigma_hat, x, mask, levels=levels)[0]
    for p, c in zip(levels, cov):
        assert c < p - 0.05, f"level {p}: empirical {c} not clearly below nominal"


# ============================================================================================
# aggregate
# ============================================================================================


def test_aggregate_basic():
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = aggregate(arr)
    assert out["mean"] == pytest.approx(3.0)
    assert out["std"] == pytest.approx(np.std(arr, ddof=1))
    assert out["ci95"] == pytest.approx(1.96 * out["std"] / np.sqrt(5))
