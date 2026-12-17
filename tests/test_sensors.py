"""Tests for src/sensors.py, plus the QR-vs-random condition-number claim.

All tests run on the synthetic dataset fixture from conftest.py (exact rank 6, 5 invalid
pixels, divergence-free modes by construction).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.datasets import FlowDataset
from src.linear.pod import POD, get_pod
from src.sensors import (
    SensorSet,
    dropout_mask,
    make_sensor_set,
    measure,
    moving_sensor_sets,
    qr_pivot_placement,
    random_placement,
    selection_matrix,
    uniform_placement,
    wall_placement,
)


# --------------------------------------------------------------------------------------
# QR pivoting recovers exactly known unit-vector pixels
# --------------------------------------------------------------------------------------


def test_qr_pivot_placement_unit_vectors(synthetic_ds: FlowDataset) -> None:
    """A POD whose modes are unit vectors at pixels {3, 17, 42} (u component) must make
    QR-pivot placement select exactly those three pixels."""
    npix = synthetic_ds.Npix
    n = synthetic_ds.n
    assert synthetic_ds.mask.reshape(-1)[[3, 17, 42]].all(), "fixture assumption: pixels valid"

    psi = np.zeros((n, 3), dtype=np.float64)
    psi[3, 0] = 1.0
    psi[17, 1] = 1.0
    psi[42, 2] = 1.0
    pod = POD(psi=psi, sigma=np.array([3.0, 2.0, 1.0]), n_train=100, r_max=3, energy_frac=np.array([0.5, 0.8, 1.0]))

    ss = qr_pivot_placement(pod, synthetic_ds, p=3)
    assert ss.p == 3
    np.testing.assert_array_equal(np.sort(ss.pix), [3, 17, 42])
    assert np.unique(ss.pix).size == 3


# --------------------------------------------------------------------------------------
# uniqueness, wall band, random reproducibility
# --------------------------------------------------------------------------------------


def test_placements_return_unique_valid_pixels(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    valid = synthetic_ds.mask.reshape(-1)
    for ss in [
        qr_pivot_placement(pod, synthetic_ds, p=16),
        random_placement(synthetic_ds, p=16, seed=0),
        uniform_placement(synthetic_ds, p=16),
    ]:
        assert ss.pix.size == 16
        assert np.unique(ss.pix).size == 16
        assert valid[ss.pix].all()
        np.testing.assert_array_equal(ss.rows, np.concatenate([ss.pix, synthetic_ds.Npix + ss.pix]))


def test_wall_placement_stays_in_band(synthetic_ds: FlowDataset) -> None:
    # synthetic fixture has no physical wall; set one for this test only.
    synthetic_ds.wall_row = 0
    pod = get_pod(synthetic_ds, r_max=6)
    band_rows = 3
    ss = wall_placement(pod, synthetic_ds, p=6, band_rows=band_rows)
    assert ss.kind == "wall"
    assert np.all(ss.iy < band_rows)
    assert np.all(ss.iy >= 0)
    assert synthetic_ds.mask.reshape(-1)[ss.pix].all()


def test_wall_placement_requires_wall_row(synthetic_ds: FlowDataset) -> None:
    assert synthetic_ds.wall_row is None
    pod = get_pod(synthetic_ds, r_max=6)
    with pytest.raises(ValueError):
        wall_placement(pod, synthetic_ds, p=6)


def test_random_placement_reproducible_and_differs_across_seeds(synthetic_ds: FlowDataset) -> None:
    a = random_placement(synthetic_ds, p=10, seed=42)
    b = random_placement(synthetic_ds, p=10, seed=42)
    np.testing.assert_array_equal(a.pix, b.pix)

    c = random_placement(synthetic_ds, p=10, seed=43)
    assert not np.array_equal(a.pix, c.pix)


def test_make_sensor_set_dispatch(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    for kind in ("qr", "random", "uniform"):
        ss = make_sensor_set(kind, synthetic_ds, p=8, seed=0, pod=pod)
        assert ss.p == 8
        assert ss.kind == kind
    with pytest.raises(ValueError):
        make_sensor_set("bogus", synthetic_ds, p=8, seed=0, pod=pod)


# --------------------------------------------------------------------------------------
# noise model
# --------------------------------------------------------------------------------------


def test_measure_zero_noise_exact(synthetic_ds: FlowDataset) -> None:
    from src.datasets import flatten

    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=8)
    idx = synthetic_ds.splits["test"][:5]
    x = synthetic_ds.fluct[idx]
    y = measure(synthetic_ds, x, ss, noise_pct=0.0, noise_model="gaussian", noise_seed=0, snapshot_idx=idx)
    xf = flatten(x).astype(np.float64)
    np.testing.assert_allclose(y, xf[:, ss.rows], atol=1e-10)


def test_measure_gaussian_std_matches_formula(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=4)
    n_draws = 20000
    x_zero = np.zeros((n_draws, 2, synthetic_ds.Ny, synthetic_ds.Nx), dtype=np.float32)
    snapshot_idx = np.arange(n_draws)
    pct = 5.0
    y = measure(synthetic_ds, x_zero, ss, noise_pct=pct, noise_model="gaussian", noise_seed=0, snapshot_idx=snapshot_idx)

    empirical_std = y.std(axis=0)
    # expected sigma per reading column
    Npix = synthetic_ds.Npix
    comp = (ss.rows >= Npix).astype(np.int64)
    pix = ss.rows % Npix
    iy = pix // synthetic_ds.Nx
    ix = pix % synthetic_ds.Nx
    expected = (pct / 100.0) * synthetic_ds.local_rms[comp, iy, ix] / synthetic_ds.scale[comp]

    rel_err = np.abs(empirical_std - expected) / expected
    assert np.max(rel_err) < 0.02


def test_measure_outlier2_replaces_expected_fraction(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=8)
    idx = synthetic_ds.splits["test"][:20]
    x = synthetic_ds.fluct[idx]
    y_gauss = measure(synthetic_ds, x, ss, noise_pct=1.0, noise_model="gaussian", noise_seed=0, snapshot_idx=idx)
    y_out = measure(synthetic_ds, x, ss, noise_pct=1.0, noise_model="outlier2", noise_seed=0, snapshot_idx=idx)

    two_p = 2 * ss.p
    expected_n_out = max(1, round(0.02 * two_p))
    n_diff = np.sum(~np.isclose(y_gauss, y_out), axis=1)
    np.testing.assert_array_equal(n_diff, expected_n_out)


def test_measure_rejects_unknown_noise_model(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=4)
    idx = synthetic_ds.splits["test"][:2]
    x = synthetic_ds.fluct[idx]
    with pytest.raises(ValueError):
        measure(synthetic_ds, x, ss, noise_pct=1.0, noise_model="bogus", noise_seed=0, snapshot_idx=idx)


# --------------------------------------------------------------------------------------
# dropout
# --------------------------------------------------------------------------------------


def test_dropout_mask_drops_exact_count_both_components() -> None:
    p = 20
    frac = 0.25
    snapshot_idx = np.arange(50)
    keep = dropout_mask(p, frac, dropout_seed=7, snapshot_idx=snapshot_idx)
    assert keep.shape == (50, 2 * p)
    n_expected = round(frac * p)
    for i in range(50):
        dropped_u = np.flatnonzero(~keep[i, :p])
        dropped_v = np.flatnonzero(~keep[i, p:])
        assert dropped_u.size == n_expected
        np.testing.assert_array_equal(dropped_u, dropped_v)


def test_dropout_mask_reproducible() -> None:
    snapshot_idx = np.arange(10)
    a = dropout_mask(16, 0.25, dropout_seed=3, snapshot_idx=snapshot_idx)
    b = dropout_mask(16, 0.25, dropout_seed=3, snapshot_idx=snapshot_idx)
    np.testing.assert_array_equal(a, b)


def test_dropout_mask_zero_frac_keeps_all() -> None:
    keep = dropout_mask(10, 0.0, dropout_seed=0, snapshot_idx=np.arange(5))
    assert keep.all()


# --------------------------------------------------------------------------------------
# moving sensors
# --------------------------------------------------------------------------------------


def test_moving_sensor_sets_stay_valid_and_move_at_most_one(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    base = qr_pivot_placement(pod, synthetic_ds, p=8)
    frames = moving_sensor_sets(base, synthetic_ds, n_frames=30, seed=11)
    assert len(frames) == 30
    assert frames[0] is base

    mask_flat = synthetic_ds.mask.reshape(-1)
    prev_iy, prev_ix = base.iy, base.ix
    for f in frames[1:]:
        assert mask_flat[f.pix].all()
        assert np.max(np.abs(f.iy - prev_iy)) <= 1
        assert np.max(np.abs(f.ix - prev_ix)) <= 1
        prev_iy, prev_ix = f.iy, f.ix


def test_moving_sensor_sets_reproducible(synthetic_ds: FlowDataset) -> None:
    pod = get_pod(synthetic_ds, r_max=6)
    base = qr_pivot_placement(pod, synthetic_ds, p=8)
    a = moving_sensor_sets(base, synthetic_ds, n_frames=15, seed=5)
    b = moving_sensor_sets(base, synthetic_ds, n_frames=15, seed=5)
    for fa, fb in zip(a, b):
        np.testing.assert_array_equal(fa.pix, fb.pix)


# --------------------------------------------------------------------------------------
# selection_matrix
# --------------------------------------------------------------------------------------


def test_selection_matrix_matches_indexing(synthetic_ds: FlowDataset) -> None:
    from src.datasets import flatten

    pod = get_pod(synthetic_ds, r_max=6)
    ss = qr_pivot_placement(pod, synthetic_ds, p=8)
    idx = synthetic_ds.splits["test"][:3]
    xf = flatten(synthetic_ds.fluct[idx]).astype(np.float64)
    C = selection_matrix(ss, synthetic_ds.n)
    np.testing.assert_allclose((C @ xf.T).T, xf[:, ss.rows])


# --------------------------------------------------------------------------------------
# The headline claim: QR beats random on conditioning
# --------------------------------------------------------------------------------------


def test_qr_placement_beats_random_conditioning(synthetic_ds: FlowDataset) -> None:
    """QR pivoting must give a lower condition number kappa(Theta) than random placement,
    averaged over draws, on the synthetic POD basis. This is the entire empirical claim of
    the QR-pivot sensor-placement method (Manohar et al.), so it is tested directly."""
    p = 16
    pod = get_pod(synthetic_ds, r_max=p)
    r = min(p, pod.r_max)

    ss_qr = qr_pivot_placement(pod, synthetic_ds, p=p)
    theta_qr = pod.psi[ss_qr.rows, :r]
    kappa_qr = np.linalg.cond(theta_qr)

    n_draws = 20
    kappas_random = []
    for seed in range(n_draws):
        ss_r = random_placement(synthetic_ds, p=p, seed=seed)
        theta_r = pod.psi[ss_r.rows, :r]
        kappas_random.append(np.linalg.cond(theta_r))
    mean_kappa_random = float(np.mean(kappas_random))

    assert kappa_qr < mean_kappa_random
