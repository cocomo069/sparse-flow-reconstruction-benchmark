"""Evaluation metrics: error, spectral, calibration to 4.8, 5.5).

Domain conventions: unless a function's docstring says otherwise, every
metric here is computed on the fluctuation field, in physical units, over valid pixels,
with both velocity components stacked. Converting normalised predictions to physical units
(``src.datasets.to_physical``) is the caller's job, not this module's.

The one exception is :func:`pod_coef_error`: the POD basis (``src.linear.pod.POD``) is
built from ``ds.fluct`` (normalised units), so ``xhat`` and ``x`` passed to it must be in
that same normalised space, not physical units. This is noted again on the function.

Uncertainty conventions: with an ensemble of ``M`` members (diffusion
``M=8``, deep ensemble ``M=10``), CRPS is computed directly from the members (the ensemble
"energy form"). Coverage (:func:`picp`) and the reliability curve instead
use the **Gaussian fit** ``N(mean, std)`` of those same members, never raw empirical
quantiles: ``M`` is far too small (8 to 40) to resolve a 95 percent interval empirically
(the tail needs on the order of hundreds of draws to pin down), whereas fitting a Gaussian
uses every member to estimate two numbers and is stable at ``M=8``. This also makes the
Bayesian linear posterior, which is Gaussian by construction, directly comparable to the
sampler ensembles on the same reliability curve, which is the point of Claim 3. Deterministic methods get ``CRPS = MAE`` (exactly, see the ``crps_ensemble``
docstring) and no coverage numbers at all.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import norm as _norm

from src.datasets import flatten as _flatten
from src.physics import Periodic, radial_spectrum

if TYPE_CHECKING:  # pragma: no cover - type-checking only
    from src.linear.pod import POD

log = logging.getLogger(__name__)

EPS: float = 1e-30
"""Denominator guard, small enough to never perturb a real physical ratio."""

_TRAPEZOID = getattr(np, "trapezoid", None)
if _TRAPEZOID is None:  # pragma: no cover - only on very old NumPy
    _TRAPEZOID = np.trapz  # type: ignore[attr-defined]


# ============================================================================================
# Pointwise error
# ============================================================================================


def _valid_count(mask: np.ndarray, n_components: int = 2) -> float:
    return float(np.asarray(mask, dtype=bool).sum()) * n_components


def rel_l2(xhat: np.ndarray, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Relative L2 error ``||xhat - x|| / ||x||`` over valid pixels, both components stacked.

    ``xhat`` and ``x`` are ``(..., 2, Ny, Nx)``; ``mask`` is ``(Ny, Nx)`` bool and broadcasts.
    Returns one scalar per leading batch entry, so ``(N,)`` for a plain snapshot batch and
    ``(M, N)`` if ``xhat`` carries a leading ensemble-member axis too (used to compute
    ``rel_l2_sample``, by averaging the result over the ``M`` axis).
    """
    xhat = np.asarray(xhat)
    x = np.asarray(x)
    m = np.asarray(mask, dtype=bool)
    diff2 = np.sum(((xhat - x) ** 2) * m, axis=(-2, -1)).sum(axis=-1)
    x2 = np.sum((x**2) * m, axis=(-2, -1)).sum(axis=-1)
    return np.sqrt(diff2) / np.sqrt(np.maximum(x2, EPS))


def rel_l2_per_component(xhat: np.ndarray, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Relative L2 error per velocity component: ``(..., 2)``."""
    xhat = np.asarray(xhat)
    x = np.asarray(x)
    m = np.asarray(mask, dtype=bool)
    diff2 = np.sum(((xhat - x) ** 2) * m, axis=(-2, -1))
    x2 = np.sum((x**2) * m, axis=(-2, -1))
    return np.sqrt(diff2) / np.sqrt(np.maximum(x2, EPS))


def pod_coef_error(xhat: np.ndarray, x: np.ndarray, pod: "POD", n_modes: int = 10) -> np.ndarray:
    """``|a_hat_i - a_i| / rms_train(a_i)`` for the first ``n_modes`` POD coefficients.

    every method is judged against the *same* first 10 modes of the
    dataset's cached POD, regardless of what basis (if any) the method itself used.

    ``pod.psi`` has orthonormal columns of the flattened snapshot vector (``src.datasets
    .flatten`` convention), so the coefficient is a plain projection ``a = psi.T @ x_flat``.
    ``rms_train(a_i)`` is the RMS of coefficient ``i`` over the POD's training block; for
    the method-of-snapshots SVD that POD is built from, this is exactly
    ``sigma_i / sqrt(n_train)`` (coefficients are ``sigma_i`` times a unit-norm time series
    of length ``n_train``), so no separate training-coefficient array needs to be stored.

    ``xhat`` and ``x`` must be in the same units the POD basis was computed in, i.e.
    normalised fluctuation units (``ds.fluct``), **not** the physical units most other
    metrics in this module use exception, noted in the module docstring).
    """
    psi = np.asarray(pod.psi, dtype=np.float64)[:, :n_modes]
    xhat_flat = _flatten(np.asarray(xhat, dtype=np.float64))
    x_flat = _flatten(np.asarray(x, dtype=np.float64))
    a_hat = xhat_flat @ psi
    a = x_flat @ psi
    sigma = np.asarray(pod.sigma, dtype=np.float64)[:n_modes]
    rms_train = np.maximum(sigma / np.sqrt(max(float(pod.n_train), 1.0)), EPS)
    return np.abs(a_hat - a) / rms_train


def spectrum_error(
    xhat: np.ndarray, x: np.ndarray, dx: float, dy: float, periodic: Periodic
) -> np.ndarray:
    """``integral |E_hat(k) - E(k)| dk / integral E(k) dk``.

    Uses :func:`src.physics.radial_spectrum`, whose bins have width 1, so the integral is
    just a sum over bins.
    """
    _, E = radial_spectrum(x, dx, dy, periodic)
    return spectrum_error_vs(xhat, E, dx, dy, periodic)


def spectrum_error_vs(
    xhat: np.ndarray, E: np.ndarray, dx: float, dy: float, periodic: Periodic
) -> np.ndarray:
    """:func:`spectrum_error` against a precomputed truth spectrum ``E`` (same bins).

    The evaluation scores many predictions against the same truth, so the truth spectrum is
    computed once and reused (``evaluate._truth_metrics``); the formula lives only here.
    """
    _, E_hat = radial_spectrum(xhat, dx, dy, periodic)
    num = np.sum(np.abs(E_hat - E), axis=-1)
    den = np.sum(E, axis=-1)
    return num / np.maximum(den, EPS)


# ============================================================================================
# Uncertainty: CRPS, coverage, reliability
# ============================================================================================


def crps_ensemble(samples: np.ndarray, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Ensemble (energy-form) CRPS, pixel- and component-averaged, per snapshot.

    ``samples`` is ``(M, N, 2, Ny, Nx)``, ``x`` is ``(N, 2, Ny, Nx)``, ``mask`` is
    ``(Ny, Nx)``. The formula is

        ``CRPS = mean_i |x_i - x| - 1/(2 M^2) sum_{i,j} |x_i - x_j|``

    The second (double-sum) term is computed in ``O(M log M)`` per pixel by sorting along
    the ensemble axis rather than looping over all ``M**2`` pairs: for sorted values
    ``x_(1) <= ... <= x_(M)``,

        ``sum_{i,j} |x_i - x_j| = 2 * sum_{k=1}^{M} (2k - M - 1) * x_(k)``,

    a standard identity for the sum of absolute pairwise differences. This is exact (not
    an approximation) and turns the naive O(M^2) loop over grid points
    into one sort plus one weighted sum per pixel, vectorised over every pixel and
    snapshot at once.

    With ``M = 1`` (a deterministic method's single-member "ensemble") the second term is
    identically zero (weights sum to zero when all samples are equal), so
    ``crps_ensemble`` reduces exactly to the mean absolute error: the canonical CRPS sanity
    check, verified in ``test_metrics.py``.
    """
    samples = np.asarray(samples, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    M = samples.shape[0]

    term1 = np.mean(np.abs(samples - x[None, ...]), axis=0)  # (N, 2, Ny, Nx)

    sorted_s = np.sort(samples, axis=0)
    k = np.arange(1, M + 1, dtype=np.float64)
    weights = 2.0 * k - M - 1.0  # (M,)
    term2 = np.tensordot(weights, sorted_s, axes=(0, 0)) / (M * M)  # (N, 2, Ny, Nx)

    crps_field = term1 - term2
    num = np.sum(crps_field * m, axis=(-2, -1)).sum(axis=-1)
    return num / _valid_count(m)


def crps_gaussian(mu: np.ndarray, sigma: np.ndarray, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Closed-form CRPS of ``N(mu, sigma**2)`` against ``x`` (Gneiting and Raftery 2007).

    ``CRPS = sigma * (z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi))``, ``z = (x - mu) / sigma``.
    Used for the Bayesian linear estimator, whose posterior is Gaussian analytically
    rather than by ensemble fit.
    """
    x = np.asarray(x, dtype=np.float64)
    mu = np.broadcast_to(np.asarray(mu, dtype=np.float64), x.shape)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float64), x.shape)
    m = np.asarray(mask, dtype=bool)

    sigma_safe = np.maximum(sigma, EPS)
    z = (x - mu) / sigma_safe
    Phi = _norm.cdf(z)
    phi = _norm.pdf(z)
    crps_field = sigma_safe * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))

    num = np.sum(crps_field * m, axis=(-2, -1)).sum(axis=-1)
    return num / _valid_count(m)


def ensemble_to_gaussian(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and (``ddof=1``) std of ``samples`` over its leading ``M`` axis."""
    samples = np.asarray(samples, dtype=np.float64)
    mean = samples.mean(axis=0)
    std = samples.std(axis=0, ddof=1) if samples.shape[0] > 1 else np.zeros_like(mean)
    return mean, std


def picp(
    mu: np.ndarray,
    sigma: np.ndarray,
    x: np.ndarray,
    mask: np.ndarray,
    levels: tuple[float, ...] = (0.5, 0.8, 0.95),
) -> np.ndarray:
    """Prediction-interval coverage probability at each nominal ``levels``, per snapshot.

    Central Gaussian interval of nominal probability ``p`` is ``mu +/- z_p * sigma`` with
    ``z_p = Phi^-1((1+p)/2)``: the Gaussian fit of the ensemble, or the
    analytic Bayesian posterior, never raw empirical quantiles). Returns ``(..., len(levels))``.
    """
    x = np.asarray(x, dtype=np.float64)
    mu = np.broadcast_to(np.asarray(mu, dtype=np.float64), x.shape)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float64), x.shape)
    m = np.asarray(mask, dtype=bool)
    sigma_safe = np.maximum(sigma, EPS)
    resid = np.abs(x - mu) / sigma_safe

    out = np.empty(x.shape[:-3] + (len(levels),), dtype=np.float64)
    denom = _valid_count(m)
    for j, p in enumerate(levels):
        z_p = _norm.ppf((1.0 + p) / 2.0)
        covered = (resid <= z_p) & m
        out[..., j] = covered.sum(axis=(-3, -2, -1)) / denom
    return out


def reliability_curve(
    mu: np.ndarray,
    sigma: np.ndarray,
    x: np.ndarray,
    mask: np.ndarray,
    nominal: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Empirical against nominal coverage, pooled over every snapshot and valid pixel.

    Same Gaussian-fit convention as :func:`picp`. Returns ``(nominal, empirical)``, each
    ``(len(nominal),)``.
    """
    if nominal is None:
        nominal = np.linspace(0.05, 0.95, 19)
    nominal = np.asarray(nominal, dtype=np.float64)

    x = np.asarray(x, dtype=np.float64)
    mu = np.broadcast_to(np.asarray(mu, dtype=np.float64), x.shape)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float64), x.shape)
    m = np.broadcast_to(np.asarray(mask, dtype=bool), x.shape)
    sigma_safe = np.maximum(sigma, EPS)
    resid = (np.abs(x - mu) / sigma_safe)[m]

    empirical = np.empty(nominal.shape, dtype=np.float64)
    for j, p in enumerate(nominal):
        z_p = _norm.ppf((1.0 + p) / 2.0)
        empirical[j] = np.mean(resid <= z_p)
    return nominal, empirical


def miscalibration_area(nominal: np.ndarray, empirical: np.ndarray) -> float:
    """Trapezoidal area between the reliability curve and the ``empirical == nominal`` diagonal."""
    nominal = np.asarray(nominal, dtype=np.float64)
    empirical = np.asarray(empirical, dtype=np.float64)
    order = np.argsort(nominal)
    return float(_TRAPEZOID(np.abs(empirical[order] - nominal[order]), x=nominal[order]))


# ============================================================================================
# Aggregation
# ============================================================================================


def aggregate(per_snapshot: np.ndarray) -> dict:
    """``{'mean', 'std', 'ci95'}`` of a per-snapshot metric array.

    ``ci95 = 1.96 * std / sqrt(N)`` with ``N`` the number of evaluated snapshots
    (``per_snapshot.shape[0]``); any trailing axes (for example the 10 POD modes) are
    folded into the mean and std along with the snapshot axis.
    """
    arr = np.asarray(per_snapshot, dtype=np.float64)
    n = int(arr.shape[0]) if arr.ndim >= 1 and arr.shape else int(arr.size)
    n = max(n, 1)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": float(1.96 * std / np.sqrt(n))}
