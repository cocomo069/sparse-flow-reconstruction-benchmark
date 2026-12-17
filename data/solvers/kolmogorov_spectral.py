"""
2D Kolmogorov flow, pseudo-spectral vorticity solver (Dataset C, kolm_re40).

Governing equation, doubly periodic square [0, 2*pi]^2:

    d(omega)/dt + u . grad(omega) = nu * lap(omega) - n * cos(n*y)

with forcing sin(n*y) x_hat (the "-n cos(n y)" term is the curl of that body
force, amplitude kappa = 1), omega = dv/dx - du/dy, n = 4.

Reynolds number convention, IMPORTANT
--------------------------------------
This solver is parameterised directly by the kinematic viscosity `nu`, not by
a single "Re" number, because there are two different, both commonly used,
Reynolds-number conventions for this exact forced problem and they differ by
a factor of n^1.5:

    Re_naive = 1 / nu                          (the "obvious" convention)
    Re_ck    = sqrt(kappa) * n**(-1.5) / nu     (Chandler and Kerswell 2013)

At n = 4, Re_ck = Re_naive / 8. A first implementation of this dataset used
Re_naive = 40 (nu = 0.025) under the mistaken belief that it matched the
Chandler and Kerswell Re = 40 quoted in the literature; empirically that run was
firmly laminar (chaos test: a 1e-8 perturbation decayed to exactly zero
instead of separating). The correct nu for Chandler-Kerswell Re = 40 at n = 4
is nu = 1/(40 * 4**1.5) = 1/320 = 0.003125. See
`docs/solver_kolmogorov_notes.md` for the full incident writeup and the
empirical viscosity sweep that picked the nu actually used for the dataset.
Both Re_naive and Re_ck are computed as properties below and both are
recorded in the dataset metadata so a reader can use either convention.

Numerics
--------
* Pseudo-spectral, rfft2 on an N x N grid (real input), float64 internally,
  index order (iy, ix) so a physical array has shape (N, N) with axis 0 = y.
* Velocity recovered from vorticity through the streamfunction:
  psi_hat = omega_hat / |k|^2 (zero mean mode), u = d(psi)/dy, v = -d(psi)/dx.
  This is exactly divergence-free in the spectral sense by construction; see
  the module docstring test in generate_kolmogorov.py for the measured number.
* 2/3 dealiasing mask applied to the nonlinear term (and to the forcing,
  which lives at a single low wavenumber and is unaffected).
* Time stepping: classic explicit RK4, applied directly in Fourier space to
  d(omega_hat)/dt = -nu*|k|^2*omega_hat - (u.grad(omega))_hat + forcing_hat.
  No ETD is used: at Re = 40 the viscous RK4 stability limit is dt < 0.5 and
  the advective CFL (dt ~ 0.004 for u_max ~ 3, dx ~ 0.049) is the binding
  constraint, so plain RK4 is both simpler and sufficient.

Run `generate_kolmogorov.py` to produce the dataset; this module only holds
the solver and a couple of standalone spectral-truncation helpers.
"""

from __future__ import annotations

import numpy as np

try:  # scipy's pocketfft is noticeably faster than numpy's on this size
    from scipy import fft as _fft

    def _rfft2(a):
        return _fft.rfft2(a, workers=1)

    def _irfft2(a, n):
        return _fft.irfft2(a, s=(n, n), workers=1)

    def _fft2(a):
        return _fft.fft2(a, workers=1)

    def _ifft2(a):
        return _fft.ifft2(a, workers=1)

except ImportError:  # pragma: no cover
    def _rfft2(a):
        return np.fft.rfft2(a)

    def _irfft2(a, n):
        return np.fft.irfft2(a, s=(n, n))

    def _fft2(a):
        return np.fft.fft2(a)

    def _ifft2(a):
        return np.fft.ifft2(a)


TWO_PI = 2.0 * np.pi


class KolmogorovSolver:
    """Pseudo-spectral 2D Kolmogorov flow solver, vorticity formulation, RK4."""

    def __init__(self, N=128, nu=1.0 / 320.0, n_forcing=4, dt=0.004, nonlinear=True):
        self.N = int(N)
        self.nu = float(nu)
        self.n = int(n_forcing)
        self.dt = float(dt)
        self.nonlinear = bool(nonlinear)
        self.t = 0.0

        # ---- grid, index order (iy, ix) -----------------------------------
        self.x = np.arange(self.N) * (TWO_PI / self.N)
        self.y = np.arange(self.N) * (TWO_PI / self.N)
        Xg, Yg = np.meshgrid(self.x, self.y, indexing="xy")  # shape (N, N)
        self.X = Xg
        self.Y = Yg
        self.dx = TWO_PI / self.N
        self.dy = TWO_PI / self.N

        # ---- wavenumbers for rfft2 over axes (0 = y, 1 = x) ----------------
        ky = np.fft.fftfreq(self.N, d=1.0 / self.N)
        kx = np.fft.rfftfreq(self.N, d=1.0 / self.N)
        self.KY = ky[:, None] * np.ones((1, kx.size))
        self.KX = np.ones((self.N, 1)) * kx[None, :]
        self.K2 = self.KX ** 2 + self.KY ** 2
        self.K2_inv = np.zeros_like(self.K2)
        nz = self.K2 > 0
        self.K2_inv[nz] = 1.0 / self.K2[nz]

        # ---- 2/3 dealiasing mask -------------------------------------------
        kcut = (2.0 / 3.0) * (self.N / 2.0)
        self.kcut = kcut
        self.mask = ((np.abs(self.KX) < kcut) & (np.abs(self.KY) < kcut)).astype(np.float64)

        # ---- spectral derivative / streamfunction operators ----------------
        self.iKX = 1j * self.KX
        self.iKY = 1j * self.KY
        self.OP_U = 1j * self.KY * self.K2_inv    # u_hat  =  OP_U * omega_hat
        self.OP_V = -1j * self.KX * self.K2_inv   # v_hat  =  OP_V * omega_hat

        # ---- forcing: curl of kappa*sin(n y) x_hat, kappa = 1 --------------
        self.forcing_phys = -self.n * np.cos(self.n * self.Y)
        self.forcing_hat = _rfft2(self.forcing_phys) * self.mask
        self.fx_phys = np.sin(self.n * self.Y)  # body force x-component (kappa=1)

        self.w_hat = np.zeros_like(self.forcing_hat)

    # --------------------------------------------------------- Re conventions
    @property
    def Re_naive(self):
        """The 'obvious' Re = 1/nu convention."""
        return 1.0 / self.nu

    @property
    def Re_ck(self):
        """Chandler and Kerswell (2013) convention: Re = kappa^0.5 * n^-1.5 / nu, kappa=1."""
        return (self.n ** -1.5) / self.nu

    # ------------------------------------------------------------- IC setup
    def analytic_laminar_omega(self):
        """Exact steady vorticity of the forced Stokes (no advection) problem.

        Independent of Re convention: derived directly from nu, kappa=1, n.
        """
        return -(1.0 / (self.nu * self.n)) * np.cos(self.n * self.Y)

    def analytic_laminar_u(self):
        """Exact steady velocity of the forced Stokes (no advection) problem."""
        return (1.0 / (self.nu * self.n ** 2)) * np.sin(self.n * self.Y)

    def set_rest(self):
        self.w_hat = np.zeros_like(self.forcing_hat)
        self.t = 0.0

    def set_laminar(self):
        self.w_hat = _rfft2(self.analytic_laminar_omega()) * self.mask
        self.t = 0.0

    def set_laminar_plus_noise(self, seed=0, k_noise_max=8, noise_amplitude=0.1):
        """Laminar profile plus random vorticity noise confined to |k| <= k_noise_max.

        This is a divergence-free initial condition by construction (velocity is
        always recovered from omega through the streamfunction), matching a
        fixed-seed random IC as required, while starting near the forced base
        state so spin-up is short.
        """
        rng = np.random.default_rng(seed)
        noise_phys = rng.standard_normal((self.N, self.N))
        noise_hat = _rfft2(noise_phys)
        k = np.sqrt(self.K2)
        band = (k <= k_noise_max)
        noise_hat = noise_hat * band
        noise_phys_filtered = _irfft2(noise_hat, self.N)
        rms = np.sqrt(np.mean(noise_phys_filtered ** 2))
        if rms > 0:
            noise_phys_filtered = noise_phys_filtered * (noise_amplitude / rms)
        omega0 = self.analytic_laminar_omega() + noise_phys_filtered
        self.w_hat = _rfft2(omega0) * self.mask
        self.t = 0.0

    def set_vorticity(self, omega_phys):
        self.w_hat = _rfft2(np.asarray(omega_phys, dtype=np.float64)) * self.mask
        self.t = 0.0

    def set_state_hat(self, w_hat, t=0.0):
        self.w_hat = np.asarray(w_hat, dtype=np.complex128).copy()
        self.t = float(t)

    # -------------------------------------------------------------- kinematics
    def velocity_hat(self, w_hat=None):
        if w_hat is None:
            w_hat = self.w_hat
        return self.OP_U * w_hat, self.OP_V * w_hat

    def velocity(self, w_hat=None):
        u_hat, v_hat = self.velocity_hat(w_hat)
        return _irfft2(u_hat, self.N), _irfft2(v_hat, self.N)

    def vorticity(self, w_hat=None):
        if w_hat is None:
            w_hat = self.w_hat
        return _irfft2(w_hat, self.N)

    # ----------------------------------------------------------------- rhs
    def _rhs(self, w_hat):
        """RHS of d(omega_hat)/dt = rhs, in Fourier space, dealiased."""
        lin = -self.nu * self.K2 * w_hat
        out = lin + self.forcing_hat
        if self.nonlinear:
            u = _irfft2(self.OP_U * w_hat, self.N)
            v = _irfft2(self.OP_V * w_hat, self.N)
            wx = _irfft2(self.iKX * w_hat, self.N)
            wy = _irfft2(self.iKY * w_hat, self.N)
            adv_phys = u * wx + v * wy
            out = out - _rfft2(adv_phys) * self.mask
        return out

    def step(self):
        """One classic explicit RK4 step, in Fourier space."""
        w = self.w_hat
        dt = self.dt
        k1 = self._rhs(w)
        k2 = self._rhs(w + 0.5 * dt * k1)
        k3 = self._rhs(w + 0.5 * dt * k2)
        k4 = self._rhs(w + dt * k3)
        self.w_hat = w + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.t += dt

    def advance(self, nsteps):
        for _ in range(int(nsteps)):
            self.step()

    # ------------------------------------------------------------ diagnostics
    def kinetic_energy(self, w_hat=None):
        """Domain-averaged kinetic energy 0.5*<u^2 + v^2>."""
        u, v = self.velocity(w_hat)
        return 0.5 * float(np.mean(u ** 2 + v ** 2))

    def enstrophy(self, w_hat=None):
        w = self.vorticity(w_hat)
        return 0.5 * float(np.mean(w ** 2))

    def energy_input(self, w_hat=None):
        """Domain-averaged power input <f . u>, f = sin(n y) x_hat (kappa = 1)."""
        u, _ = self.velocity(w_hat)
        return float(np.mean(self.fx_phys * u))

    def dissipation(self, w_hat=None):
        """Domain-averaged dissipation (1/Re)*<|grad u|^2> == (1/Re)*<omega^2> in 2D."""
        return self.nu * 2.0 * self.enstrophy(w_hat)

    def divergence_ratio(self, u=None, v=None, w_hat=None):
        """Spectral ||div u||_2 / ||grad u||_2."""
        if u is None or v is None:
            u, v = self.velocity(w_hat)
        u_hat = _rfft2(u)
        v_hat = _rfft2(v)
        div = _irfft2(self.iKX * u_hat + self.iKY * v_hat, self.N)
        ux = _irfft2(self.iKX * u_hat, self.N)
        uy = _irfft2(self.iKY * u_hat, self.N)
        vx = _irfft2(self.iKX * v_hat, self.N)
        vy = _irfft2(self.iKY * v_hat, self.N)
        grad_norm = np.sqrt(np.sum(ux ** 2 + uy ** 2 + vx ** 2 + vy ** 2))
        if grad_norm == 0:
            return 0.0
        return float(np.sqrt(np.sum(div ** 2)) / grad_norm)

    def cfl(self, w_hat=None):
        u, v = self.velocity(w_hat)
        return float(np.max(np.abs(u) + np.abs(v)) * self.dt / self.dx)

    def energy_spectrum(self, w_hat=None):
        """Shell-averaged E(k) from the velocity. Returns (k, E)."""
        u, v = self.velocity(w_hat)
        return energy_spectrum_from_velocity(u, v)


def energy_spectrum_from_velocity(u, v):
    """Shell-averaged kinetic-energy spectrum of a periodic velocity field.

    Returns (k, E) with k integer wavenumber bins and E such that
    sum(E) == 0.5*mean(u^2+v^2) (Parseval, no window, full periodic domain).
    """
    N = u.shape[-1]
    uf = _fft2(u) / (N * N)
    vf = _fft2(v) / (N * N)
    e = 0.5 * (np.abs(uf) ** 2 + np.abs(vf) ** 2)
    kv = np.fft.fftfreq(N, d=1.0 / N)
    kk = np.sqrt(kv[:, None] ** 2 + kv[None, :] ** 2)
    kbin = np.rint(kk).astype(int)
    nb = N // 2 + 1
    E = np.bincount(kbin.ravel(), weights=e.ravel(), minlength=nb)[:nb]
    return np.arange(nb), E


def spectral_truncate_hat_full(field_hat_full, M, N):
    """Truncate a full (complex, un-normalised numpy-fft) (N,N) spectrum to (M,M).

    Keeps exactly the wavenumbers |kx|,|ky| < M/2 (strict), i.e. -(M/2-1) ..
    +(M/2-1) in each direction, an exact spectral projection rather than an
    interpolation. The M-grid Nyquist bin (frequency -M/2, index M/2 in numpy
    fftfreq order) is left exactly zero: including it would copy a generally
    complex coefficient from a non-Nyquist location of the fine grid into a
    bin that must be real for a real-valued (M,M) ifft2, which breaks the
    Hermitian symmetry that guarantees the exact spectral relations (this was
    verified: including it degrades the truncated field's divergence from
    machine precision to about 1e-7). `field_hat_full` must be the
    *unnormalised* output of `np.fft.fft2` (or scipy equivalent). Returns the
    (M,M) unnormalised spectrum on the coarse grid (same normalisation
    convention as `np.fft.fft2` on an (M,M) array would use, i.e. ready for
    `np.fft.ifft2`).
    """
    assert M % 2 == 0 and N % 2 == 0 and M <= N
    half = M // 2  # keep frequencies 0..half-1 and -(half-1)..-1; bin -half (Nyquist) stays 0
    out = np.zeros(field_hat_full.shape[:-2] + (M, M), dtype=complex)
    scale = (M * M) / (N * N)
    lo = half - 1  # number of negative frequencies kept
    out[..., :half, :half] = field_hat_full[..., :half, :half]
    out[..., :half, M - lo:] = field_hat_full[..., :half, N - lo:]
    out[..., M - lo:, :half] = field_hat_full[..., N - lo:, :half]
    out[..., M - lo:, M - lo:] = field_hat_full[..., N - lo:, N - lo:]
    return out * scale


def truncate_field(field_phys, M):
    """Spectrally truncate a real periodic (..., N, N) field to (..., M, M)."""
    N = field_phys.shape[-1]
    if M == N:
        return np.array(field_phys, dtype=np.float64, copy=True)
    F = _fft2(field_phys)
    G = spectral_truncate_hat_full(F, M, N)
    return np.real(_ifft2(G))


def truncate_velocity_via_streamfunction(omega_phys_N, M):
    """Truncate vorticity from an N x N grid to M x M, then recover (u, v) at
    M x M through the streamfunction on the coarse grid's own wavenumbers.

    This is the "exact projection" construction: because the
    velocity operators (OP_U, OP_V) act mode-by-mode in Fourier space, this is
    algebraically identical to truncating u and v directly, and it keeps the
    coarse-grid velocity exactly divergence-free in the spectral sense (same
    guarantee as at the native resolution).

    Returns (u_M, v_M, omega_M), all real (M, M) arrays.
    """
    N = omega_phys_N.shape[-1]
    F = _fft2(omega_phys_N)
    omega_hat_M = spectral_truncate_hat_full(F, M, N)

    kyM = np.fft.fftfreq(M, d=1.0 / M)
    kxM = np.fft.fftfreq(M, d=1.0 / M)
    KY = kyM[:, None] * np.ones((1, M))
    KX = np.ones((M, 1)) * kxM[None, :]
    K2 = KX ** 2 + KY ** 2
    K2_inv = np.zeros_like(K2)
    nz = K2 > 0
    K2_inv[nz] = 1.0 / K2[nz]

    u_hat_M = 1j * KY * K2_inv * omega_hat_M
    v_hat_M = -1j * KX * K2_inv * omega_hat_M

    u_M = np.real(_ifft2(u_hat_M))
    v_M = np.real(_ifft2(v_hat_M))
    omega_M = np.real(_ifft2(omega_hat_M))
    return u_M, v_M, omega_M
