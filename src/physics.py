"""Physics-consistency utilities: divergence, Leray projection, wall residual, spectra.

Every function operates on the
fluctuation field (temporal mean already removed: the last two axes are
always ``(Ny, Nx)`` and any number of leading batch axes ("...", typically a snapshot axis)
are supported. Callers pass physical units unless a docstring says otherwise; the caller
(``metrics.py``, ``evaluate.py``) is responsible for converting with
``src.datasets.to_physical`` first.

Divergence and Leray projection each come in a NumPy/SciPy path (used by every metric) and
a differentiable PyTorch path (``divergence_torch``, ``leray_project_torch``), used only
inside the diffusion guidance term, the ``dps_phys`` variant). torch is
imported lazily inside those two functions and their private helpers so that importing this
module, or using any other function in it, never requires torch to be installed (NumPy/SciPy for the main path, torch only
where a gradient is needed).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.ndimage import binary_erosion

if TYPE_CHECKING:  # pragma: no cover - type-checking only, no runtime torch dependency
    import torch

log = logging.getLogger(__name__)

# 2-D transforms stay on numpy.fft on purpose. scipy.fft is about 2.4x faster here, but it was
# tried on 2026-10-03 and changed the Kolmogorov truth divergence from 6.29e-7 to 1.24e-6
# (float32 kept in complex64) or 5.66e-7 (upcast to double). That quantity sits at about ten
# float32 epsilons, so its value depends on the FFT implementation's rounding, and switching
# would have made new rows differ from the 19,000 already written. Exact reproducibility of
# existing rows was judged worth more than the speed.
_fft2 = np.fft.fft2
_ifft2 = np.fft.ifft2

Periodic = tuple[bool, bool]
"""``(periodic_y, periodic_x)``."""

EPS: float = 1e-30
"""Denominator guard, small enough to never perturb a real physical ratio."""

_TRAPEZOID = getattr(np, "trapezoid", None)
if _TRAPEZOID is None:  # pragma: no cover - only on very old NumPy
    _TRAPEZOID = np.trapz  # type: ignore[attr-defined]


# ============================================================================================
# NumPy path: finite differences and spectral helpers shared by every function below
# ============================================================================================


def _fd_derivative(f: np.ndarray, axis: int, h: float, periodic_axis: bool) -> np.ndarray:
    """Second-order finite-difference derivative of ``f`` along ``axis``.

    Central differences in the interior. If ``periodic_axis`` the stencil wraps around
    (still second order, and exact for band-limited periodic data up to aliasing). If not,
    the two boundary rows use one-sided second-order stencils (``-3 f0 + 4 f1 - f2`` and its
    mirror) so the scheme is second order everywhere, not just in the interior (this is
    what checks: the error should scale as ``dx**2``, not degrade to first order
    at the edges).
    """
    n = f.shape[axis]
    if n < 2:
        return np.zeros_like(f)
    if periodic_axis:
        return (np.roll(f, -1, axis=axis) - np.roll(f, 1, axis=axis)) / (2.0 * h)

    def sl(i: int) -> tuple:
        idx = [slice(None)] * f.ndim
        idx[axis] = slice(i, i + 1)
        return tuple(idx)

    if n < 3:
        one = (f[sl(1)] - f[sl(0)]) / h
        return np.concatenate([one, one], axis=axis)

    fwd1 = np.take(f, range(2, n), axis=axis)
    bwd1 = np.take(f, range(0, n - 2), axis=axis)
    interior = (fwd1 - bwd1) / (2.0 * h)

    f0, f1, f2 = f[sl(0)], f[sl(1)], f[sl(2)]
    left = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h)
    g0, g1, g2 = f[sl(n - 1)], f[sl(n - 2)], f[sl(n - 3)]
    right = (3.0 * g0 - 4.0 * g1 + g2) / (2.0 * h)
    return np.concatenate([left, interior, right], axis=axis)


def _zero_nyquist(k: np.ndarray) -> np.ndarray:
    """Zero the self-paired Nyquist bin of a 1D ``fftfreq`` array (even length only).

    ``numpy.fft.fftfreq`` represents the Nyquist frequency of an even-length axis as a
    single bin at index ``N/2`` with a nonzero (negative) value, even though that bin is
    its own mirror partner (``N - N/2 == N/2``). Every derivation used here (the spectral
    derivative and the Leray projector) relies on the antisymmetry ``k[N-i] == -k[i]`` to
    keep the transformed field exactly Hermitian-symmetric, i.e. to guarantee the inverse
    FFT is exactly real; at a self-paired bin that antisymmetry can only hold if the value
    is zero. Zeroing it is the standard pseudospectral convention (the Nyquist mode has no
    well-defined direction to differentiate or project along) and is what keeps
    :func:`leray_project` idempotent and :func:`divergence` consistent under a
    real-to-real FFT round trip on even-sized grids (every grid in this project is even).
    """
    n = k.shape[0]
    if n % 2 == 0:
        k = k.copy()
        k[n // 2] = 0.0
    return k


def _wavenumbers(Ny: int, Nx: int, dy: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Angular wavenumber grids ``(KY, KX)``, each ``(Ny, Nx)``, matching ``(y, x)`` axes."""
    ky = _zero_nyquist(2.0 * np.pi * np.fft.fftfreq(Ny, d=dy))
    kx = _zero_nyquist(2.0 * np.pi * np.fft.fftfreq(Nx, d=dx))
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    return KY, KX


def _spectral_divergence(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    Ny, Nx = u.shape[-2:]
    KY, KX = _wavenumbers(Ny, Nx, dy, dx)
    uh = _fft2(u, axes=(-2, -1))
    vh = _fft2(v, axes=(-2, -1))
    div_h = 1j * KX * uh + 1j * KY * vh
    return _ifft2(div_h, axes=(-2, -1)).real


def divergence(uv: np.ndarray, dx: float, dy: float, periodic: Periodic) -> np.ndarray:
    """Divergence ``du/dx + dv/dy`` of ``uv`` shaped ``(..., 2, Ny, Nx)``.

    Spectral (exact to machine precision for band-limited data) when both axes are
    periodic (Kolmogorov flow). Otherwise a second-order finite-difference stencil, per
    axis: an axis flagged periodic still wraps around, a non-periodic axis uses one-sided
    stencils at its two edges.
    """
    uv = np.asarray(uv)
    if uv.shape[-3] != 2:
        raise ValueError(f"expected (..., 2, Ny, Nx), got {uv.shape}")
    periodic_y, periodic_x = periodic
    u, v = uv[..., 0, :, :], uv[..., 1, :, :]

    if periodic_y and periodic_x:
        return _spectral_divergence(u, v, dx, dy)

    du_dx = _fd_derivative(u, axis=-1, h=dx, periodic_axis=periodic_x)
    dv_dy = _fd_derivative(v, axis=-2, h=dy, periodic_axis=periodic_y)
    return du_dx + dv_dy


def gradient_norm(uv: np.ndarray, dx: float, dy: float, periodic: Periodic) -> np.ndarray:
    """``sqrt(ux**2 + uy**2 + vx**2 + vy**2)``, same stencil choice as :func:`divergence`."""
    uv = np.asarray(uv)
    if uv.shape[-3] != 2:
        raise ValueError(f"expected (..., 2, Ny, Nx), got {uv.shape}")
    periodic_y, periodic_x = periodic
    u, v = uv[..., 0, :, :], uv[..., 1, :, :]

    if periodic_y and periodic_x:
        Ny, Nx = u.shape[-2:]
        KY, KX = _wavenumbers(Ny, Nx, dy, dx)
        uh = _fft2(u, axes=(-2, -1))
        vh = _fft2(v, axes=(-2, -1))
        ux = _ifft2(1j * KX * uh, axes=(-2, -1)).real
        uy = _ifft2(1j * KY * uh, axes=(-2, -1)).real
        vx = _ifft2(1j * KX * vh, axes=(-2, -1)).real
        vy = _ifft2(1j * KY * vh, axes=(-2, -1)).real
    else:
        ux = _fd_derivative(u, axis=-1, h=dx, periodic_axis=periodic_x)
        uy = _fd_derivative(u, axis=-2, h=dy, periodic_axis=periodic_y)
        vx = _fd_derivative(v, axis=-1, h=dx, periodic_axis=periodic_x)
        vy = _fd_derivative(v, axis=-2, h=dy, periodic_axis=periodic_y)
    return np.sqrt(ux**2 + uy**2 + vx**2 + vy**2)


def _erode_mask(mask: np.ndarray, border: int) -> np.ndarray:
    """Shrink a boolean valid mask by ``border`` pixels on every side (edges count as invalid)."""
    if border <= 0:
        return np.asarray(mask, dtype=bool)
    return binary_erosion(np.asarray(mask, dtype=bool), iterations=border, border_value=0)


def normalised_divergence(
    uv: np.ndarray,
    dx: float,
    dy: float,
    periodic: Periodic,
    mask: np.ndarray,
    border: int = 1,
) -> np.ndarray:
    """``||div(uv)|| / ||grad(uv)||`` over the valid interior.

    ``mask`` is eroded by ``border`` pixels first (:func:`scipy.ndimage.binary_erosion`,
    domain edge treated as invalid) so that the boundary rows, where a non-periodic
    stencil is least accurate, never dominate the ratio. The norm is an RMS over the
    remaining valid pixels, one scalar per leading batch entry.
    """
    div = divergence(uv, dx, dy, periodic)
    grad = gradient_norm(uv, dx, dy, periodic)
    interior = _erode_mask(mask, border)
    if not interior.any():
        raise ValueError("eroded mask has no valid interior pixels; reduce `border`")
    div_rms = np.sqrt(np.mean(div[..., interior] ** 2, axis=-1))
    grad_rms = np.sqrt(np.mean(grad[..., interior] ** 2, axis=-1))
    return div_rms / np.maximum(grad_rms, EPS)


# ============================================================================================
# Leray projection (NumPy)
# ============================================================================================


def _leray_apply_periodic(
    u: np.ndarray, v: np.ndarray, dx: float, dy: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(I - k k^T / |k|^2)`` applied directly by FFT; the true projector on a periodic grid."""
    Ny, Nx = u.shape[-2:]
    KY, KX = _wavenumbers(Ny, Nx, dy, dx)
    K2 = KX**2 + KY**2
    K2_safe = np.where(K2 == 0.0, 1.0, K2)
    uh = _fft2(u, axes=(-2, -1))
    vh = _fft2(v, axes=(-2, -1))
    kdotu = KX * uh + KY * vh
    factor = kdotu / K2_safe
    uh_p = uh - KX * factor
    vh_p = vh - KY * factor
    u_p = _ifft2(uh_p, axes=(-2, -1)).real
    v_p = _ifft2(vh_p, axes=(-2, -1)).real
    return u_p, v_p


def _mirror_extend(f: np.ndarray, axis: int, sign: float = 1.0) -> np.ndarray:
    """Mirror extension to twice the length along ``axis``: ``[f, sign * flip(f)]``.

    ``sign=+1`` is the even mirror; ``sign=-1`` is the odd mirror used for whichever
    velocity component is *normal* to the mirrored axis (see :func:`_leray_mirror`).
    """
    return np.concatenate([f, sign * np.flip(f, axis=axis)], axis=axis)


def _leray_mirror(
    u: np.ndarray, v: np.ndarray, dx: float, dy: float, periodic_y: bool, periodic_x: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror-extend a non-periodic axis using the divergence-preserving reflection.

    A plain even mirror extension, applied naively (flipping *both*
    velocity components with the same sign), does does not preserve
    ``div(u, v) == 0`` across the seam, because reflecting a vector field is not the same
    as reflecting a scalar. The correct, standard construction (the method of images used
    for a free-slip / symmetry-plane boundary, matching this project's own cylinder solver
    convention: free-slip, v = 0, du/dy = 0) mirrors the component
    *tangential* to the mirrored axis with even symmetry and the component *normal* to it
    with odd symmetry:

    * mirroring the y axis (rows): ``u`` (tangential) even, ``v`` (normal) odd;
    * mirroring the x axis (columns): ``v`` (tangential) even, ``u`` (normal) odd.

    This keeps the extended field exactly divergence-free wherever the original field was
    (a short calculation with the chain rule at the reflection line confirms it), which is
    what makes the projector's idempotence and its near-no-op on an already divergence-free
    field hold to the stated tolerances instead of merely to "some" tolerance.
    """
    Ny, Nx = u.shape[-2:]
    if not periodic_y:
        u, v = _mirror_extend(u, axis=-2, sign=1.0), _mirror_extend(v, axis=-2, sign=-1.0)
    if not periodic_x:
        u, v = _mirror_extend(u, axis=-1, sign=-1.0), _mirror_extend(v, axis=-1, sign=1.0)
    u_p, v_p = _leray_apply_periodic(u, v, dx, dy)
    return u_p[..., :Ny, :Nx], v_p[..., :Ny, :Nx]


def _hann1d(n: int) -> np.ndarray:
    return np.ones(n) if n <= 1 else np.hanning(n)


def _edge_window(Ny: int, Nx: int, periodic_y: bool, periodic_x: bool) -> np.ndarray:
    """Outer product of a Hann taper on each non-periodic axis, ones on a periodic one."""
    wy = _hann1d(Ny) if not periodic_y else np.ones(Ny)
    wx = _hann1d(Nx) if not periodic_x else np.ones(Nx)
    return np.outer(wy, wx)


def _leray_window(
    u: np.ndarray, v: np.ndarray, dx: float, dy: float, periodic_y: bool, periodic_x: bool
) -> tuple[np.ndarray, np.ndarray]:
    Ny, Nx = u.shape[-2:]
    w = _edge_window(Ny, Nx, periodic_y, periodic_x)
    guard = w > (1e-3 * w.max())
    safe_w = np.where(guard, w, 1.0)
    u_p_w, v_p_w = _leray_apply_periodic(u * w, v * w, dx, dy)
    u_p = np.where(guard, u_p_w / safe_w, u)
    v_p = np.where(guard, v_p_w / safe_w, v)
    return u_p, v_p


#: Snapshots per Leray chunk. Mirroring doubles both axes, so the FFT temporaries scale
#: as 4x the input; 64 snapshots keeps one call under about 50 MB on the cylinder grid.
_LERAY_CHUNK: int = 64


def leray_project(
    uv: np.ndarray,
    dx: float,
    dy: float,
    periodic: Periodic,
    mask: np.ndarray | None = None,
    edge_treatment: Literal["mirror", "window"] = "mirror",
) -> np.ndarray:
    """Leray (divergence-free) projection ``(I - k k^T / |k|^2)`` in Fourier space.

    When ``periodic == (True, True)`` (Kolmogorov flow) this is the textbook FFT projector
    and is exact to machine precision. On a non-periodic domain (PIV, cylinder wake) a
    naive FFT projection is corrupted by edge artefacts, because the field does not
    actually repeat across the domain boundary; the projection is applied
    after mirroring or windowing to reduce edge artefacts). ``edge_treatment``
    makes that choice an explicit, documented parameter rather than a hidden default:

    * ``"mirror"`` (the default): every non-periodic axis is extended
      by an even mirror to twice its length (``[f, flip(f)]``), which makes the extended
      array exactly periodic for the DFT; the FFT projector runs on the doubled grid and
      the result is cropped back to the original ``(Ny, Nx)``.
    * ``"window"``: a Hann taper is applied along each non-periodic axis before the FFT
      projector and divided back out afterwards (a small guard band near zero, where the
      taper is not safely invertible, keeps the un-tapered value instead). Cheaper than
      mirroring (no grid doubling) at the cost of distorting the projected field more
      strongly near the edges; offered as the "windowing" alternative.

    ``mask``, if given, is applied to ``uv`` before projecting and to the result
    afterwards, so masked pixels are exactly zero on both sides of the call.
    """
    uv = np.asarray(uv, dtype=np.float64)
    if uv.shape[-3] != 2:
        raise ValueError(f"expected (..., 2, Ny, Nx), got {uv.shape}")

    # Process long snapshot stacks in chunks. Mirroring doubles each non-periodic axis, so
    # a (540, 64, 192) cylinder test block becomes a (540, 128, 384) complex128 FFT array,
    # 405 MiB for one temporary and several times that for the transform's own workspace.
    # With several sweep workers running concurrently that exhausted memory and produced
    # 14 failed cells. Chunking bounds the peak at a fixed cost per call, independent of
    # how many snapshots are handed in, and the result is bit-identical because the
    # projection acts on each snapshot independently.
    if uv.ndim == 4 and uv.shape[0] > _LERAY_CHUNK:
        return np.concatenate(
            [
                leray_project(uv[i : i + _LERAY_CHUNK], dx, dy, periodic, mask, edge_treatment)
                for i in range(0, uv.shape[0], _LERAY_CHUNK)
            ],
            axis=0,
        )

    periodic_y, periodic_x = periodic
    u, v = uv[..., 0, :, :].copy(), uv[..., 1, :, :].copy()

    m = None
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        u = np.where(m, u, 0.0)
        v = np.where(m, v, 0.0)

    if periodic_y and periodic_x:
        u_p, v_p = _leray_apply_periodic(u, v, dx, dy)
    elif edge_treatment == "mirror":
        u_p, v_p = _leray_mirror(u, v, dx, dy, periodic_y, periodic_x)
    elif edge_treatment == "window":
        u_p, v_p = _leray_window(u, v, dx, dy, periodic_y, periodic_x)
    else:
        raise ValueError(f"unknown edge_treatment {edge_treatment!r}, want 'mirror' or 'window'")

    out = np.stack([u_p, v_p], axis=-3)
    if m is not None:
        out = out * m
    return out


# ============================================================================================
# Radial spectrum and wall residual (NumPy)
# ============================================================================================


def radial_spectrum(
    uv: np.ndarray, dx: float, dy: float, periodic: Periodic
) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged kinetic-energy spectrum ``E(k)``.

    A Hann taper is applied along each non-periodic axis before the FFT (a periodic axis
    is left unwindowed) to control edge leakage; with both axes periodic no window is
    applied at all, which is what the Parseval check relies on.

    Wavenumber bins are width 1 in integer units of the domain's *shorter* physical axis:
    both axes' angular wavenumbers are divided by the fundamental wavenumber
    ``2*pi / min(Ny*dy, Nx*dx)`` before the radial magnitude is rounded to the nearest
    integer bin. On a square periodic grid (``Ny*dy == Nx*dx``) this is exactly the
    ordinary integer FFT wavenumber, so a single Fourier mode lands in exactly one bin.

    Returns
    -------
    k : (K,) float64
        Bin centres ``0, 1, 2, ..., kmax``.
    E : (..., K) float64
        Energy per bin. With both axes periodic and no window, ``E.sum(-1)`` equals
        ``0.5 * mean(u**2 + v**2)`` (Parseval), to floating-point precision.
    """
    uv = np.asarray(uv, dtype=np.float64)
    if uv.shape[-3] != 2:
        raise ValueError(f"expected (..., 2, Ny, Nx), got {uv.shape}")
    periodic_y, periodic_x = periodic
    Ny, Nx = uv.shape[-2:]
    u, v = uv[..., 0, :, :], uv[..., 1, :, :]

    w = _edge_window(Ny, Nx, periodic_y, periodic_x)
    u_w, v_w = u * w, v * w

    Ly, Lx = Ny * dy, Nx * dx
    k1 = 2.0 * np.pi / min(Ly, Lx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)
    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    K = np.sqrt(KX**2 + KY**2) / k1
    bin_idx = np.round(K).astype(np.int64)
    kmax = int(bin_idx.max())

    uh = _fft2(u_w, axes=(-2, -1))
    vh = _fft2(v_w, axes=(-2, -1))
    N = Ny * Nx
    energy_density = 0.5 * (np.abs(uh) ** 2 + np.abs(vh) ** 2) / (N * N)

    flat_bins = bin_idx.reshape(-1)
    n_bins = kmax + 1
    weights = np.zeros((n_bins, flat_bins.size), dtype=np.float64)
    weights[flat_bins, np.arange(flat_bins.size)] = 1.0

    batch_shape = energy_density.shape[:-2]
    e_flat = energy_density.reshape(*batch_shape, N)
    E = np.einsum("...n,kn->...k", e_flat, weights)
    k_vals = np.arange(n_bins, dtype=np.float64)
    return k_vals, E


def wall_residual(uv_phys: np.ndarray, wall_row: int, u_ref: float) -> np.ndarray:
    """RMS of ``|velocity|`` along the wall row, normalised by ``u_ref``.

    Computed identically for a truth snapshot and for a reconstruction: the first vector
    row of the PIV grid sits an unknown small offset above the physical wall, so the
    truth's own value is nonzero. Both are reported, plus the excess
    ``wall_residual(recon) - wall_residual(truth)``, never a "fixed" zero floor.
    """
    uv_phys = np.asarray(uv_phys)
    if uv_phys.shape[-3] != 2:
        raise ValueError(f"expected (..., 2, Ny, Nx), got {uv_phys.shape}")
    row = uv_phys[..., :, wall_row, :]  # (..., 2, Nx)
    mag2 = row[..., 0, :] ** 2 + row[..., 1, :] ** 2
    rms = np.sqrt(np.mean(mag2, axis=-1))
    return rms / u_ref


# ============================================================================================
# Torch path: differentiable divergence and Leray projection
# ============================================================================================


def _fd_derivative_torch(f: "torch.Tensor", axis: int, h: float, periodic_axis: bool):
    import torch

    n = f.shape[axis]
    if n < 2:
        return torch.zeros_like(f)
    if periodic_axis:
        return (torch.roll(f, -1, dims=axis) - torch.roll(f, 1, dims=axis)) / (2.0 * h)

    def sl(i: int):
        idx = [slice(None)] * f.dim()
        idx[axis] = slice(i, i + 1)
        return f[tuple(idx)]

    if n < 3:
        one = (sl(1) - sl(0)) / h
        return torch.cat([one, one], dim=axis)

    fwd1 = f.narrow(axis, 2, n - 2)
    bwd1 = f.narrow(axis, 0, n - 2)
    interior = (fwd1 - bwd1) / (2.0 * h)

    f0, f1, f2 = sl(0), sl(1), sl(2)
    left = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h)
    g0, g1, g2 = sl(n - 1), sl(n - 2), sl(n - 3)
    right = (3.0 * g0 - 4.0 * g1 + g2) / (2.0 * h)
    return torch.cat([left, interior, right], dim=axis)


def _zero_nyquist_torch(k: "torch.Tensor") -> "torch.Tensor":
    """Torch counterpart of :func:`_zero_nyquist` (see its docstring for why)."""
    n = k.shape[0]
    if n % 2 == 0:
        k = k.clone()
        k[n // 2] = 0.0
    return k


def _wavenumbers_torch(Ny: int, Nx: int, dy: float, dx: float, device, dtype):
    import torch

    ky = _zero_nyquist_torch(2.0 * torch.pi * torch.fft.fftfreq(Ny, d=dy, device=device, dtype=dtype))
    kx = _zero_nyquist_torch(2.0 * torch.pi * torch.fft.fftfreq(Nx, d=dx, device=device, dtype=dtype))
    KY, KX = torch.meshgrid(ky, kx, indexing="ij")
    return KY, KX


def divergence_torch(
    uv: "torch.Tensor", dx: float, dy: float, periodic: Periodic
) -> "torch.Tensor":
    """Differentiable divergence, numerically identical to :func:`divergence` .

    torch is imported lazily; this is one of only two functions in the module (with
    :func:`leray_project_torch`) that ever needs it, .
    """
    import torch

    if uv.shape[-3] != 2:
        raise ValueError(f"expected (..., 2, Ny, Nx), got {tuple(uv.shape)}")
    periodic_y, periodic_x = periodic
    u, v = uv[..., 0, :, :], uv[..., 1, :, :]

    if periodic_y and periodic_x:
        Ny, Nx = u.shape[-2:]
        real_dtype = u.dtype if u.is_floating_point() else torch.float32
        KY, KX = _wavenumbers_torch(Ny, Nx, dy, dx, u.device, real_dtype)
        uh = torch.fft.fft2(u, dim=(-2, -1))
        vh = torch.fft.fft2(v, dim=(-2, -1))
        div_h = 1j * KX.to(uh.dtype) * uh + 1j * KY.to(uh.dtype) * vh
        return torch.fft.ifft2(div_h, dim=(-2, -1)).real

    du_dx = _fd_derivative_torch(u, axis=-1, h=dx, periodic_axis=periodic_x)
    dv_dy = _fd_derivative_torch(v, axis=-2, h=dy, periodic_axis=periodic_y)
    return du_dx + dv_dy


def _leray_apply_periodic_torch(u: "torch.Tensor", v: "torch.Tensor", dx: float, dy: float):
    import torch

    Ny, Nx = u.shape[-2:]
    real_dtype = u.dtype if u.is_floating_point() else torch.float32
    KY, KX = _wavenumbers_torch(Ny, Nx, dy, dx, u.device, real_dtype)
    K2 = KX**2 + KY**2
    K2_safe = torch.where(K2 == 0, torch.ones_like(K2), K2)
    uh = torch.fft.fft2(u, dim=(-2, -1))
    vh = torch.fft.fft2(v, dim=(-2, -1))
    KXc, KYc, K2c = KX.to(uh.dtype), KY.to(uh.dtype), K2_safe.to(uh.dtype)
    kdotu = KXc * uh + KYc * vh
    factor = kdotu / K2c
    uh_p = uh - KXc * factor
    vh_p = vh - KYc * factor
    u_p = torch.fft.ifft2(uh_p, dim=(-2, -1)).real
    v_p = torch.fft.ifft2(vh_p, dim=(-2, -1)).real
    return u_p, v_p


def _mirror_extend_torch(f: "torch.Tensor", axis: int, sign: float = 1.0):
    import torch

    return torch.cat([f, sign * torch.flip(f, dims=(axis,))], dim=axis)


def _leray_mirror_torch(
    u: "torch.Tensor", v: "torch.Tensor", dx: float, dy: float, periodic_y: bool, periodic_x: bool
):
    """Torch counterpart of :func:`_leray_mirror` (same divergence-preserving reflection)."""
    Ny, Nx = u.shape[-2:]
    if not periodic_y:
        u, v = _mirror_extend_torch(u, axis=-2, sign=1.0), _mirror_extend_torch(v, axis=-2, sign=-1.0)
    if not periodic_x:
        u, v = _mirror_extend_torch(u, axis=-1, sign=-1.0), _mirror_extend_torch(v, axis=-1, sign=1.0)
    u_p, v_p = _leray_apply_periodic_torch(u, v, dx, dy)
    return u_p[..., :Ny, :Nx], v_p[..., :Ny, :Nx]


def _hann1d_torch(n: int, device, dtype):
    import torch

    if n <= 1:
        return torch.ones(n, device=device, dtype=dtype)
    return torch.hann_window(n, periodic=False, device=device, dtype=dtype)


def _edge_window_torch(Ny: int, Nx: int, periodic_y: bool, periodic_x: bool, device, dtype):
    import torch

    wy = _hann1d_torch(Ny, device, dtype) if not periodic_y else torch.ones(Ny, device=device, dtype=dtype)
    wx = _hann1d_torch(Nx, device, dtype) if not periodic_x else torch.ones(Nx, device=device, dtype=dtype)
    return torch.outer(wy, wx)


def _leray_window_torch(
    u: "torch.Tensor", v: "torch.Tensor", dx: float, dy: float, periodic_y: bool, periodic_x: bool
):
    import torch

    Ny, Nx = u.shape[-2:]
    real_dtype = u.dtype if u.is_floating_point() else torch.float32
    w = _edge_window_torch(Ny, Nx, periodic_y, periodic_x, u.device, real_dtype)
    guard = w > (1e-3 * w.max())
    safe_w = torch.where(guard, w, torch.ones_like(w))
    u_p_w, v_p_w = _leray_apply_periodic_torch(u * w, v * w, dx, dy)
    u_p = torch.where(guard, u_p_w / safe_w, u)
    v_p = torch.where(guard, v_p_w / safe_w, v)
    return u_p, v_p


def leray_project_torch(
    uv: "torch.Tensor",
    dx: float,
    dy: float,
    periodic: Periodic,
    mask: "torch.Tensor | None" = None,
    edge_treatment: Literal["mirror", "window"] = "mirror",
) -> "torch.Tensor":
    """Differentiable Leray projection, numerically identical to :func:`leray_project`.

    Same maths and same ``edge_treatment`` choice as the NumPy version (see its
    docstring); used inside the diffusion guidance term where the
    projector must sit inside the autograd graph. torch is imported lazily.
    """
    import torch

    if uv.shape[-3] != 2:
        raise ValueError(f"expected (..., 2, Ny, Nx), got {tuple(uv.shape)}")
    periodic_y, periodic_x = periodic
    u, v = uv[..., 0, :, :], uv[..., 1, :, :]

    m = None
    if mask is not None:
        m = mask.to(dtype=torch.bool)
        zero = torch.zeros((), dtype=u.dtype, device=u.device)
        u = torch.where(m, u, zero)
        v = torch.where(m, v, zero)

    if periodic_y and periodic_x:
        u_p, v_p = _leray_apply_periodic_torch(u, v, dx, dy)
    elif edge_treatment == "mirror":
        u_p, v_p = _leray_mirror_torch(u, v, dx, dy, periodic_y, periodic_x)
    elif edge_treatment == "window":
        u_p, v_p = _leray_window_torch(u, v, dx, dy, periodic_y, periodic_x)
    else:
        raise ValueError(f"unknown edge_treatment {edge_treatment!r}, want 'mirror' or 'window'")

    out = torch.stack([u_p, v_p], dim=-3)
    if m is not None:
        out = out * m.to(dtype=out.dtype)
    return out
