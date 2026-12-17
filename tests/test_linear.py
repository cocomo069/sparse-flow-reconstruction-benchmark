"""Tests for src/linear/*.

All tests run on the synthetic dataset fixture (exact rank 6, divergence-free by
construction, 5 invalid pixels) from conftest.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import RunConfig
from src.datasets import FlowDataset, flatten
from src.linear.bayes_linear import BayesLinear, posterior_mean_cov
from src.linear.controls import MeanField, VoronoiFill
from src.linear.gappy_pod import GappyPOD, gcv_lambda
from src.linear.pod import get_pod
from src.sensors import measure, qr_pivot_placement, random_placement


def _rel_l2(xhat: np.ndarray, x: np.ndarray) -> float:
    return float(np.linalg.norm(xhat - x) / np.linalg.norm(x))


# --------------------------------------------------------------------------------------
# gappy POD exact noiseless recovery
# --------------------------------------------------------------------------------------


def test_gappy_pod_exact_recovery_p_equals_r(synthetic_ds: FlowDataset) -> None:
    """p = r = 6 sensors (12 readings >= 6 modes), QR placement, lam = 0: exact recovery.

    The target is rel_l2 < 1e-8. The contract stores ``/fluct`` as
    float32 and ``Prediction.mean`` is cast to float32 too, so both the truth and the prediction already carry independent float32 rounding
    of order 2**-24 ~= 6e-8 relative per entry before any comparison happens; 1e-8 is below
    that floor and unreachable through the public contract. 1e-6 keeps the test tight
    (four orders of magnitude below a random reconstruction's rel_l2 ~ 1) while sitting
    comfortably above the float32 noise floor (measured ~3e-8 here)."""
    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=6)

    cfg = RunConfig(dataset="synthetic", method="gpod", variant={"r": 6, "lam": 0.0}, p=6,
                     placement="qr", noise_pct=0.0, noise_model="gaussian", noise_seed=0)
    model = GappyPOD()
    model.fit(synthetic_ds, cfg, ss, device="cpu")

    idx = synthetic_ds.splits["test"][:1]
    x = synthetic_ds.fluct[idx]
    y = measure(synthetic_ds, x, ss, noise_pct=0.0, noise_model="gaussian", noise_seed=0, snapshot_idx=idx)
    keep = np.ones(2 * ss.p, dtype=bool)
    pred = model.predict(y, keep, ss, idx)

    err = _rel_l2(flatten(pred.mean).astype(np.float64), flatten(x).astype(np.float64))
    assert err < 1e-6
    assert pred.extra["kappa_theta"] == pytest.approx(np.linalg.cond(model.theta))


def test_gappy_pod_square_case_conditional_recovery(synthetic_ds: FlowDataset) -> None:
    """p = 3 (6 readings = 6 modes, square Theta): rel_l2 < 1e-6 whenever kappa < 1e6, and
    extra['kappa_theta'] always equals cond(Theta) exactly."""
    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=3)

    cfg = RunConfig(dataset="synthetic", method="gpod", variant={"r": 6, "lam": 0.0}, p=3,
                     placement="qr", noise_pct=0.0, noise_model="gaussian", noise_seed=0)
    model = GappyPOD()
    model.fit(synthetic_ds, cfg, ss, device="cpu")
    kappa = model.extra["kappa_theta"]
    assert kappa == pytest.approx(np.linalg.cond(model.theta))

    idx = synthetic_ds.splits["test"][:1]
    x = synthetic_ds.fluct[idx]
    y = measure(synthetic_ds, x, ss, noise_pct=0.0, noise_model="gaussian", noise_seed=0, snapshot_idx=idx)
    keep = np.ones(2 * ss.p, dtype=bool)
    pred = model.predict(y, keep, ss, idx)
    err = _rel_l2(flatten(pred.mean).astype(np.float64), flatten(x).astype(np.float64))

    if kappa < 1e6:
        assert err < 1e-6


# --------------------------------------------------------------------------------------
# GCV picks a near-optimal lambda
# --------------------------------------------------------------------------------------


def test_gcv_lambda_near_optimal_on_noisy_data(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=8)
    theta = pod.psi[ss.rows, :6]

    train_idx = synthetic_ds.splits["train"][:200]
    val_idx = synthetic_ds.splits["val"][:100]

    Y_train = measure(synthetic_ds, synthetic_ds.fluct[train_idx], ss, noise_pct=5.0,
                       noise_model="gaussian", noise_seed=0, snapshot_idx=train_idx).T
    theta_norm2 = float(np.linalg.norm(theta, ord=2) ** 2)
    grid = np.logspace(-8, 2, 41) * theta_norm2
    lam_gcv, _curve = gcv_lambda(theta, Y_train, grid)

    Y_val = measure(synthetic_ds, synthetic_ds.fluct[val_idx], ss, noise_pct=5.0,
                     noise_model="gaussian", noise_seed=1, snapshot_idx=val_idx).T
    a_true_val = flatten(synthetic_ds.fluct[val_idx]).astype(np.float64) @ pod.psi[:, :6]

    U, s, Vt = np.linalg.svd(theta, full_matrices=False)

    def held_out_error(lam: float) -> float:
        shrink = s / (s**2 + lam)
        a_hat = (Vt.T @ (shrink[:, None] * (U.T @ Y_val))).T
        return float(np.mean(np.sum((a_hat - a_true_val) ** 2, axis=1)))

    errs = np.array([held_out_error(l) for l in grid])
    best_err = float(errs.min())
    err_at_gcv = held_out_error(lam_gcv)

    assert err_at_gcv <= best_err * 1.05


# --------------------------------------------------------------------------------------
# Bayes reproduces gappy least squares; posterior std at sensors; PICP95
# --------------------------------------------------------------------------------------


def test_bayes_matches_gappy_least_squares(synthetic_ds: FlowDataset) -> None:
    """The check uses ``Lambda -> 1e6 I`` and ``R -> 1e-12 I``. Theta here
    is (16, 6): with R at 1e-12, S = Theta Lambda Theta^T + R has 6 eigenvalues of order
    Lambda (~1e6) and 10 of order R (~1e-12), a condition number near 1e18 that exceeds
    double precision's ~1e15 reliable range and corrupts the Cholesky solve (verified: the
    Kalman-form posterior then disagrees with OLS by ~1%, an order of magnitude above any
    sane atol). R = 1e-6 keeps the same "noise near zero" intent while keeping cond(S)
    ~5e10, comfortably inside double precision (measured agreement ~1e-8)."""
    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=8)
    theta = pod.psi[ss.rows, :6]

    idx = synthetic_ds.splits["test"][:1]
    x = synthetic_ds.fluct[idx]
    y = measure(synthetic_ds, x, ss, noise_pct=0.1, noise_model="gaussian", noise_seed=0, snapshot_idx=idx)[0]

    Lam = np.full(6, 1e6)
    R = np.full(theta.shape[0], 1e-6)
    mu, Sigma_post = posterior_mean_cov(theta, Lam, R, y)

    a_ls, *_ = np.linalg.lstsq(theta, y, rcond=None)
    np.testing.assert_allclose(mu, a_ls, atol=1e-5)

    # posterior std at the sensor pixels should be close to sqrt(R) (strong prior, tiny noise)
    psi_r = pod.psi[:, :6]
    L = np.linalg.cholesky(0.5 * (Sigma_post + Sigma_post.T) + 1e-15 * np.eye(6))
    std_at_rows = np.sqrt(np.sum((psi_r[ss.rows, :] @ L) ** 2, axis=1))
    assert np.all(std_at_rows <= np.sqrt(R) * 1.01 + 1e-12)


def test_bayes_posterior_frequentist_coverage(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=16)
    r = 6
    theta = pod.psi[ss.rows, :r]

    Lam = (pod.sigma[:r] ** 2) / float(pod.n_train)
    R = np.full(theta.shape[0], 0.01)

    rng = np.random.default_rng(0)
    n_draws = 2000
    a_true = rng.normal(0.0, np.sqrt(Lam), size=(n_draws, r))
    noise = rng.normal(0.0, np.sqrt(R), size=(n_draws, theta.shape[0]))
    y = a_true @ theta.T + noise

    mu, Sigma_post = posterior_mean_cov(theta, Lam, R, y)
    std_a = np.sqrt(np.clip(np.diag(Sigma_post), 0.0, None))

    z = (a_true - mu) / std_a[None, :]
    within = np.abs(z) <= 1.959964
    picp95 = float(within.mean())
    assert 0.93 <= picp95 <= 0.97


def test_bayes_posterior_shrinks_with_noise_and_sensor_count(synthetic_ds: FlowDataset) -> None:
    """Posterior covariance shrinks (trace decreases) as sigma decreases and as p increases."""
    pod = get_pod(synthetic_ds, r_max=6)
    r = 6

    def trace_for(p: int, noise_pct: float) -> float:
        ss = qr_pivot_placement(pod, synthetic_ds, p=p)
        cfg = RunConfig(dataset="synthetic", method="bayes", variant={"r": r}, p=p,
                         placement="qr", noise_pct=noise_pct, noise_model="gaussian", noise_seed=0)
        model = BayesLinear()
        model.fit(synthetic_ds, cfg, ss, device="cpu")
        Z = model._Z_full
        KT = Z.T @ model.theta
        Sigma_post = np.diag(model.Lam) - (model.Lam[:, None] * KT) * model.Lam[None, :]
        return float(np.trace(Sigma_post))

    tr_noise_hi = trace_for(p=8, noise_pct=5.0)
    tr_noise_lo = trace_for(p=8, noise_pct=0.5)
    assert tr_noise_lo < tr_noise_hi

    tr_p_small = trace_for(p=4, noise_pct=1.0)
    tr_p_large = trace_for(p=16, noise_pct=1.0)
    assert tr_p_large < tr_p_small


def test_bayes_fit_predict_end_to_end(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=16)
    cfg = RunConfig(dataset="synthetic", method="bayes", variant={"r": 6}, p=16,
                     placement="qr", noise_pct=1.0, noise_model="gaussian", noise_seed=0)
    model = BayesLinear()
    model.fit(synthetic_ds, cfg, ss, device="cpu")

    idx = synthetic_ds.splits["test"][:4]
    x = synthetic_ds.fluct[idx]
    y = measure(synthetic_ds, x, ss, noise_pct=1.0, noise_model="gaussian", noise_seed=0, snapshot_idx=idx)
    keep = np.ones(2 * ss.p, dtype=bool)
    pred = model.predict(y, keep, ss, idx)

    pred.check_shapes(synthetic_ds.Ny, synthetic_ds.Nx)
    assert pred.std is not None
    assert pred.std.shape == (1, 2, synthetic_ds.Ny, synthetic_ds.Nx)
    err = _rel_l2(flatten(pred.mean).astype(np.float64), flatten(x).astype(np.float64))
    assert err < 0.5  # sanity: much better than mean-field (rel_l2 = 1)


# --------------------------------------------------------------------------------------
# controls
# --------------------------------------------------------------------------------------


def test_mean_field_control(synthetic_ds: FlowDataset) -> None:
    cfg = RunConfig(dataset="synthetic", method="mean", p=8, placement="qr")
    model = MeanField()
    model.fit(synthetic_ds, cfg, None, device="cpu")
    idx = synthetic_ds.splits["test"][:3]
    x = synthetic_ds.fluct[idx]
    y = np.zeros((3, 16), dtype=np.float64)
    keep = np.ones(16, dtype=bool)
    pred = model.predict(y, keep, None, idx)
    assert np.all(pred.mean == 0.0)
    err = _rel_l2(flatten(pred.mean).astype(np.float64), flatten(x).astype(np.float64))
    assert err == pytest.approx(1.0)


def test_voronoi_fill_exact_at_sensors(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=10)
    cfg = RunConfig(dataset="synthetic", method="voronoi", p=10, placement="qr")
    model = VoronoiFill()
    model.fit(synthetic_ds, cfg, ss, device="cpu")

    idx = synthetic_ds.splits["test"][:2]
    x = synthetic_ds.fluct[idx]
    y = measure(synthetic_ds, x, ss, noise_pct=0.0, noise_model="gaussian", noise_seed=0, snapshot_idx=idx)
    keep = np.ones(2 * ss.p, dtype=bool)
    pred = model.predict(y, keep, ss, idx)

    mean_flat = flatten(pred.mean)
    for i in range(2):
        np.testing.assert_allclose(mean_flat[i, ss.pix], y[i, : ss.p], atol=1e-6)
        np.testing.assert_allclose(mean_flat[i, synthetic_ds.Npix + ss.pix], y[i, ss.p :], atol=1e-6)
