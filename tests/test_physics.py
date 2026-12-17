"""Tests for src/physics.py, each with a known answer."""

from __future__ import annotations

import numpy as np
import pytest

from src.physics import (
    divergence,
    divergence_torch,
    gradient_norm,
    leray_project,
    leray_project_torch,
    normalised_divergence,
    radial_spectrum,
    wall_residual,
)

torch = pytest.importorskip("torch")


# --------------------------------------------------------------------------------------
# Helpers: analytic fields
# --------------------------------------------------------------------------------------


def _periodic_grid(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    d = 2.0 * np.pi / n
    coord = np.arange(n) * d
    return coord, coord, d


def _divergence_free_periodic_field(n: int) -> tuple[np.ndarray, float, float]:
    """u = sin(x) cos(y), v = -cos(x) sin(y): div == 0 everywhere, analytically."""
    x, y, d = _periodic_grid(n)
    X, Y = np.meshgrid(x, y, indexing="xy")  # (Ny, Nx) with X varying along axis 1
    u = np.sin(X) * np.cos(Y)
    v = -np.cos(X) * np.sin(Y)
    uv = np.stack([u, v], axis=0)
    return uv, d, d


def _streamfunction_field(kx: float, ky: float, Ny: int, Nx: int, dx: float, dy: float, phase: float = 0.3):
    """Any streamfunction gives an analytically divergence-free field, periodic or not."""
    x = np.arange(Nx) * dx
    y = np.arange(Ny) * dy
    X, Y = np.meshgrid(x, y, indexing="xy")
    arg = kx * X + ky * Y + phase
    s = np.sin(arg)
    u = -ky * s  # d(cos(arg))/dy
    v = kx * s  # -d(cos(arg))/dx
    return np.stack([u, v], axis=0)


def _compact_streamfunction_field(
    kx: float, ky: float, Ny: int, Nx: int, dx: float, dy: float, sigma_frac: float = 0.15, phase: float = 0.4
) -> np.ndarray:
    """A divergence-free field from a Gaussian-enveloped streamfunction, decaying to ~0 at
    the domain edges.

    The plain sinusoidal streamfunction of :func:`_streamfunction_field` is exactly
    divergence-free everywhere, but on a *finite, non-periodic* window it has nonzero value
    and slope right at the edges; the mirror extension then stitches in a
    genuine kink there (a smooth field mirrored about a point is continuous but not
    differentiable at that point unless its derivative already vanishes there), and the
    resulting Gibbs-type ringing is a real property of the naive-mirror Leray projector on
    non-periodic data (an artefact to *report*, not to
    hide). Enveloping the streamfunction so the field and its gradient are negligible at
    the boundary removes that confound and isolates what the test actually wants to check: that
    the projector, in the regime where the mirror assumption is reasonable, does not
    disturb an already divergence-free interior structure.
    """
    x = np.arange(Nx) * dx
    y = np.arange(Ny) * dy
    X, Y = np.meshgrid(x, y, indexing="xy")
    x0, y0 = x.mean(), y.mean()
    sx, sy = sigma_frac * (x[-1] - x[0]), sigma_frac * (y[-1] - y[0])
    env = np.exp(-((X - x0) ** 2 / (2 * sx**2) + (Y - y0) ** 2 / (2 * sy**2)))
    arg = kx * (X - x0) + ky * (Y - y0) + phase
    denv_dx = env * (-(X - x0) / sx**2)
    denv_dy = env * (-(Y - y0) / sy**2)
    dpsi_dx = denv_dx * np.sin(arg) + env * np.cos(arg) * kx
    dpsi_dy = denv_dy * np.sin(arg) + env * np.cos(arg) * ky
    u, v = dpsi_dy, -dpsi_dx  # u = d(psi)/dy, v = -d(psi)/dx: div == 0 analytically
    return np.stack([u, v], axis=0)


# ============================================================================================
# divergence closed form
# ============================================================================================


def test_divergence_spectral_matches_closed_form():
    uv, dx, dy = _divergence_free_periodic_field(64)
    div = divergence(uv, dx, dy, periodic=(True, True))
    assert np.abs(div).max() < 1e-12


def test_divergence_fd_second_order_convergence():
    # u(x) = sin(2*pi*x) on a NON-periodic interval [0,1): analytic div = 2*pi*cos(2*pi*x).
    def make(n):
        dx = 1.0 / n
        x = np.arange(n) * dx
        u = np.sin(2.0 * np.pi * x)
        v = np.zeros_like(u)
        uv = np.stack([np.tile(u, (4, 1)), np.tile(v, (4, 1))], axis=0)  # (2, Ny=4, Nx=n)
        analytic = 2.0 * np.pi * np.cos(2.0 * np.pi * x)
        return uv, dx, np.tile(analytic, (4, 1))

    uv32, dx32, ana32 = make(32)
    uv64, dx64, ana64 = make(64)
    div32 = divergence(uv32, dx32, dx32, periodic=(False, False))
    div64 = divergence(uv64, dx64, dx64, periodic=(False, False))
    err32 = np.abs(div32 - ana32).max()
    err64 = np.abs(div64 - ana64).max()
    ratio = err32 / err64
    assert 3.5 <= ratio <= 4.5, f"ratio={ratio}"


# ============================================================================================
# Leray periodic
# ============================================================================================


def test_leray_periodic_idempotent():
    rng = np.random.default_rng(0)
    Ny, Nx = 16, 24
    uv = rng.normal(size=(5, 2, Ny, Nx))
    dx = dy = 2.0 * np.pi / Nx
    p1 = leray_project(uv, dx, dy, periodic=(True, True))
    p2 = leray_project(p1, dx, dy, periodic=(True, True))
    rel = np.abs(p2 - p1).max() / max(np.abs(p1).max(), 1e-30)
    assert rel < 1e-10, f"rel={rel}"


def test_leray_periodic_leaves_divergence_free_field_unchanged():
    uv, dx, dy = _divergence_free_periodic_field(64)
    proj = leray_project(uv, dx, dy, periodic=(True, True))
    rel = np.abs(proj - uv).max() / np.abs(uv).max()
    assert rel < 1e-10, f"rel={rel}"


def test_leray_periodic_kills_pure_gradient_field():
    # phi = cos(2x) sin(3y); (u, v) = grad(phi) is a pure irrotational field with zero mean.
    n = 32
    x, y, d = _periodic_grid(n)
    X, Y = np.meshgrid(x, y, indexing="xy")
    u = -2.0 * np.sin(2.0 * X) * np.sin(3.0 * Y)  # d(phi)/dx
    v = 3.0 * np.cos(2.0 * X) * np.cos(3.0 * Y)  # d(phi)/dy
    uv = np.stack([u, v], axis=0)
    proj = leray_project(uv, d, d, periodic=(True, True))
    assert np.abs(proj).max() < 1e-10, f"max={np.abs(proj).max()}"


def test_leray_uses_synthetic_fixture_analytic_field(synthetic_ds, synthetic_truth):
    """The strongest single test of the projector: leaves the fixture's exact div-free field
    unchanged."""
    ds = synthetic_ds
    uv = synthetic_truth["modes_unmasked_phys"][0]  # (2, Ny, Nx), analytically divergence-free
    assert ds.periodic == (True, True)
    proj = leray_project(uv, ds.dx, ds.dy, periodic=ds.periodic)
    rel = np.abs(proj - uv).max() / np.abs(uv).max()
    assert rel < 1e-8, f"rel={rel}"


# ============================================================================================
# Leray non-periodic (mirror)
# ============================================================================================


def test_leray_mirror_idempotent():
    rng = np.random.default_rng(1)
    Ny, Nx = 18, 26
    uv = rng.normal(size=(2, Ny, Nx))
    dx = dy = 0.1
    p1 = leray_project(uv, dx, dy, periodic=(False, False), edge_treatment="mirror")
    p2 = leray_project(p1, dx, dy, periodic=(False, False), edge_treatment="mirror")
    rel = np.abs(p2 - p1).max() / max(np.abs(p1).max(), 1e-30)
    assert rel < 1e-4, f"rel={rel}"


def test_leray_mirror_divergence_free_field_mostly_unchanged_interior():
    Ny, Nx = 32, 48
    dx = dy = 0.1
    uv = _compact_streamfunction_field(kx=6.0, ky=8.0, Ny=Ny, Nx=Nx, dx=dx, dy=dy)
    proj = leray_project(uv, dx, dy, periodic=(False, False), edge_treatment="mirror")

    border = 2
    interior = np.ones((Ny, Nx), dtype=bool)
    interior[:border, :] = interior[-border:, :] = False
    interior[:, :border] = interior[:, -border:] = False

    num = np.abs(proj - uv)[:, interior]
    denom = np.abs(uv)[:, interior]
    rel = num.max() / denom.max()
    assert rel < 1e-3, f"rel={rel}"


def test_leray_mirror_reduces_divergence_on_compressible_field():
    Ny, Nx = 40, 40
    dx = dy = 0.15
    x = np.arange(Nx) * dx
    y = np.arange(Ny) * dy
    X, Y = np.meshgrid(x, y, indexing="xy")
    x0, y0 = x.mean(), y.mean()
    sx, sy = 0.15 * (x[-1] - x[0]), 0.15 * (y[-1] - y[0])
    env = np.exp(-((X - x0) ** 2 / (2 * sx**2) + (Y - y0) ** 2 / (2 * sy**2)))
    u = env * np.sin(1.3 * (X - x0))  # compact support, NOT divergence-free
    v = env * np.sin(0.9 * (Y - y0))
    uv = np.stack([u, v], axis=0)
    mask = np.ones((Ny, Nx), dtype=bool)

    before = normalised_divergence(uv, dx, dy, periodic=(False, False), mask=mask, border=2)
    proj = leray_project(uv, dx, dy, periodic=(False, False), edge_treatment="mirror")
    after = normalised_divergence(proj, dx, dy, periodic=(False, False), mask=mask, border=2)

    assert after <= before * 0.10, f"before={before}, after={after}"


def test_leray_orthogonal_projection_does_not_increase_error_vs_dftruth():
    # Orthogonal-projector property: ||P(a) - b|| <= ||a - b|| whenever b == P(b).
    Ny, Nx = 32, 32
    d = 2.0 * np.pi / Nx
    truth = _streamfunction_field(kx=1.0, ky=2.0, Ny=Ny, Nx=Nx, dx=d, dy=d)
    rng = np.random.default_rng(2)
    noisy_compressible = truth + 0.3 * rng.normal(size=truth.shape)

    err_before = np.linalg.norm(noisy_compressible - truth)
    proj = leray_project(noisy_compressible, d, d, periodic=(True, True))
    err_after = np.linalg.norm(proj - truth)
    assert err_after <= err_before + 1e-8, f"before={err_before}, after={err_after}"


# ============================================================================================
# radial spectrum
# ============================================================================================


def test_radial_spectrum_single_mode_and_parseval():
    Ny = Nx = 64
    d = 2.0 * np.pi / Nx
    uv = _streamfunction_field(kx=3.0, ky=4.0, Ny=Ny, Nx=Nx, dx=d, dy=d)
    k, E = radial_spectrum(uv, d, d, periodic=(True, True))

    k0 = round(float(np.hypot(3.0, 4.0)))
    frac_in_bin = E[k0] / E.sum()
    assert frac_in_bin >= 0.99, f"frac={frac_in_bin}"

    u, v = uv[0], uv[1]
    parseval_lhs = E.sum()
    parseval_rhs = 0.5 * np.mean(u**2 + v**2)
    rel = abs(parseval_lhs - parseval_rhs) / parseval_rhs
    assert rel < 0.01, f"rel={rel}"


def test_wall_residual_truth_and_reconstruction():
    Ny, Nx = 10, 20
    uv = np.zeros((2, Ny, Nx))
    uv[0, 0, :] = 0.5  # nonzero truth at the wall row, as PIV's real first row is
    uv[1, 0, :] = 0.0
    wr = wall_residual(uv, wall_row=0, u_ref=25.0)
    assert wr == pytest.approx(0.5 / 25.0)

    recon = uv.copy()
    recon[0, 0, :] = 0.0  # a method enforcing exact no-slip
    wr_recon = wall_residual(recon, wall_row=0, u_ref=25.0)
    assert wr_recon == pytest.approx(0.0)


# ============================================================================================
# torch/NumPy agreement and gradient
# ============================================================================================


@pytest.mark.parametrize("periodic", [(True, True), (False, False)])
def test_divergence_torch_matches_numpy(periodic):
    rng = np.random.default_rng(3)
    Ny, Nx = 12, 16
    uv = rng.normal(size=(3, 2, Ny, Nx))
    dx = dy = 0.2
    div_np = divergence(uv, dx, dy, periodic=periodic)
    div_torch = divergence_torch(torch.from_numpy(uv), dx, dy, periodic=periodic).numpy()
    np.testing.assert_allclose(div_torch, div_np, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("periodic", [(True, True), (False, False)])
def test_leray_project_torch_matches_numpy(periodic):
    rng = np.random.default_rng(4)
    Ny, Nx = 12, 16
    uv = rng.normal(size=(2, Ny, Nx))
    dx = dy = 0.2
    proj_np = leray_project(uv, dx, dy, periodic=periodic)
    proj_torch = leray_project_torch(torch.from_numpy(uv), dx, dy, periodic=periodic).numpy()
    np.testing.assert_allclose(proj_torch, proj_np, atol=1e-8, rtol=1e-5)


@pytest.mark.parametrize("periodic", [(True, True), (False, False)])
def test_divergence_torch_gradcheck(periodic):
    rng = np.random.default_rng(5)
    uv = torch.tensor(
        rng.normal(size=(2, 6, 8)), dtype=torch.float64, requires_grad=True
    )

    def f(x):
        return divergence_torch(x, dx=0.3, dy=0.4, periodic=periodic).sum()

    assert torch.autograd.gradcheck(f, (uv,), eps=1e-6, atol=1e-4)


def test_leray_project_torch_gradient_matches_finite_difference():
    rng = np.random.default_rng(6)
    uv_np = rng.normal(size=(2, 8, 8))
    dx = dy = 0.25
    uv = torch.tensor(uv_np, dtype=torch.float64, requires_grad=True)

    out = leray_project_torch(uv, dx, dy, periodic=(True, True))
    loss = (out**2).sum()
    loss.backward()
    grad_analytic = uv.grad.detach().numpy()

    eps = 1e-6
    grad_fd = np.zeros_like(uv_np)
    flat = uv_np.reshape(-1)
    grad_fd_flat = grad_fd.reshape(-1)
    for i in range(flat.size):
        plus = flat.copy()
        plus[i] += eps
        minus = flat.copy()
        minus[i] -= eps
        f_plus = np.sum(leray_project(plus.reshape(uv_np.shape), dx, dy, periodic=(True, True)) ** 2)
        f_minus = np.sum(leray_project(minus.reshape(uv_np.shape), dx, dy, periodic=(True, True)) ** 2)
        grad_fd_flat[i] = (f_plus - f_minus) / (2 * eps)

    assert np.all(np.isfinite(grad_analytic))
    np.testing.assert_allclose(grad_analytic, grad_fd, atol=1e-4, rtol=1e-3)


def test_gradient_norm_and_normalised_divergence_shapes():
    rng = np.random.default_rng(7)
    Ny, Nx = 10, 14
    uv = rng.normal(size=(4, 2, Ny, Nx))
    mask = np.ones((Ny, Nx), dtype=bool)
    mask[0, :] = False
    grad = gradient_norm(uv, 0.1, 0.1, periodic=(False, False))
    assert grad.shape == (4, Ny, Nx)
    nd = normalised_divergence(uv, 0.1, 0.1, periodic=(False, False), mask=mask, border=1)
    assert nd.shape == (4,)
    assert np.all(nd >= 0)
