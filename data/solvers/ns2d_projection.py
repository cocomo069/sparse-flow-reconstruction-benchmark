"""2D incompressible Navier-Stokes on a uniform MAC staggered grid.

Fractional-step (projection) method, Adams-Bashforth 2 in time, second-order
central differences in space, Brinkman volume penalisation for immersed solid
bodies, and a direct Poisson solve by discrete cosine transform (all-Neumann
pressure) or by FFT (doubly periodic).

Two boundary configurations are provided:

``NS2DChannel``
    Dirichlet inflow on the left, free-slip (v = 0, du/dy = 0) on top and
    bottom, and on the right either a convective outflow with a global flux
    correction (production cylinder runs) or a prescribed Dirichlet profile
    (used by the Taylor-Green convergence test, which exercises the same
    Poisson solve and the same free-slip walls as the production path).

``NS2DPeriodic``
    Doubly periodic, FFT Poisson. Used only by the Taylor-Green unit test.

Grid layout (channel):
    cell centres   xc[i] = xmin + (i + 1/2) dx,  i = 0 .. nx-1
                   yc[j] = ymin + (j + 1/2) dy,  j = 0 .. ny-1
    u  at x-faces  shape (ny, nx+1), located at (xmin + i dx, yc[j])
    v  at y-faces  shape (ny+1, nx), located at (xc[i], ymin + j dy)
    p  at centres  shape (ny, nx)

Everything is float64. Nothing here imports torch.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.fft import dctn, idctn, irfftn, rfftn

logger = logging.getLogger(__name__)

__all__ = [
    "NeumannPoisson",
    "PeriodicPoisson",
    "NS2DChannel",
    "NS2DPeriodic",
    "taylor_green_fields",
    "taylor_green_error_periodic",
    "taylor_green_error_slipbox",
]


# --------------------------------------------------------------------------
# Poisson solvers
# --------------------------------------------------------------------------
class NeumannPoisson:
    """Solve lap(phi) = rhs on a cell-centred grid with homogeneous Neumann BCs.

    The discrete operator is the standard 5-point Laplacian whose one-sided
    boundary rows correspond exactly to a zero normal derivative at the
    boundary faces, which is what the MAC projection needs (the pressure
    gradient is never applied to boundary faces). Its eigenvectors are the
    DCT-II basis functions with eigenvalues
    ``(2 cos(pi k / N) - 2) / h^2``.
    """

    def __init__(self, ny: int, nx: int, dy: float, dx: float, workers: int = 4) -> None:
        kx = np.arange(nx)
        ky = np.arange(ny)
        lx = (2.0 * np.cos(np.pi * kx / nx) - 2.0) / dx**2
        ly = (2.0 * np.cos(np.pi * ky / ny) - 2.0) / dy**2
        lam = ly[:, None] + lx[None, :]
        lam[0, 0] = 1.0  # placeholder, the mean mode is set to zero explicitly
        self.lam = lam
        self.workers = workers

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        rh = dctn(rhs, type=2, norm="ortho", workers=self.workers)
        rh /= self.lam
        rh[0, 0] = 0.0
        return idctn(rh, type=2, norm="ortho", workers=self.workers)


class PeriodicPoisson:
    """Solve lap(phi) = rhs on a doubly periodic cell-centred grid by FFT."""

    def __init__(self, ny: int, nx: int, dy: float, dx: float, workers: int = 4) -> None:
        ky = np.arange(ny)
        kx = np.arange(nx // 2 + 1)
        ly = (2.0 * np.cos(2.0 * np.pi * ky / ny) - 2.0) / dy**2
        lx = (2.0 * np.cos(2.0 * np.pi * kx / nx) - 2.0) / dx**2
        lam = ly[:, None] + lx[None, :]
        lam[0, 0] = 1.0
        self.lam = lam
        self.shape = (ny, nx)
        self.workers = workers

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        rh = rfftn(rhs, workers=self.workers)
        rh /= self.lam
        rh[0, 0] = 0.0
        return irfftn(rh, s=self.shape, workers=self.workers)


# --------------------------------------------------------------------------
# Channel / box solver
# --------------------------------------------------------------------------
class NS2DChannel:
    """Fractional-step solver with inflow / outflow and free-slip side walls.

    Parameters
    ----------
    nx, ny
        Number of cells in x and y.
    xmin, xmax, ymin, ymax
        Domain extent.
    nu
        Kinematic viscosity (1/Re with D = U_inf = 1).
    dt
        Time step.
    body_radius, body_center
        Penalised circular body. ``body_radius <= 0`` disables the body.
    eta
        Brinkman penalisation parameter.
    outflow
        ``"convective"`` (production) or ``"dirichlet"`` (analytic profile).
    inflow_u
        ``f(y_centres, t) -> (ny,)`` giving the streamwise velocity on the
        inflow face. Default: uniform ``U_inf``.
    inflow_v
        ``f(y_faces, t) -> (ny+1,)`` giving the transverse velocity used for
        the inflow ghost column. Default: zero.
    outflow_u
        ``f(y_centres, t) -> (ny,)``, required when ``outflow="dirichlet"``.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        nu: float,
        dt: float,
        body_radius: float = 0.5,
        body_center: Tuple[float, float] = (0.0, 0.0),
        eta: float = 1e-3,
        U_inf: float = 1.0,
        outflow: str = "convective",
        inflow_u: Optional[Callable[[np.ndarray, float], np.ndarray]] = None,
        inflow_v: Optional[Callable[[np.ndarray, float], np.ndarray]] = None,
        outflow_u: Optional[Callable[[np.ndarray, float], np.ndarray]] = None,
        u_conv: float = 1.0,
        pressure_scheme: str = "rotational",
        workers: int = 4,
    ) -> None:
        if outflow not in ("convective", "dirichlet"):
            raise ValueError("outflow must be 'convective' or 'dirichlet'")
        if pressure_scheme not in ("chorin", "incremental", "rotational"):
            raise ValueError("pressure_scheme must be chorin|incremental|rotational")
        self.pressure_scheme = pressure_scheme
        self.nx = int(nx)
        self.ny = int(ny)
        self.xmin, self.xmax = float(xmin), float(xmax)
        self.ymin, self.ymax = float(ymin), float(ymax)
        self.dx = (self.xmax - self.xmin) / self.nx
        self.dy = (self.ymax - self.ymin) / self.ny
        self.nu = float(nu)
        self.dt = float(dt)
        self.eta = float(eta)
        self.U_inf = float(U_inf)
        self.outflow = outflow
        self.u_conv = float(u_conv)
        self.workers = int(workers)

        self.xc = self.xmin + (np.arange(self.nx) + 0.5) * self.dx
        self.yc = self.ymin + (np.arange(self.ny) + 0.5) * self.dy
        self.xf = self.xmin + np.arange(self.nx + 1) * self.dx
        self.yf = self.ymin + np.arange(self.ny + 1) * self.dy

        self.inflow_u = inflow_u
        self.inflow_v = inflow_v
        self.outflow_u = outflow_u

        # penalisation masks at the staggered locations
        self.body_radius = float(body_radius)
        self.body_center = (float(body_center[0]), float(body_center[1]))
        if self.body_radius > 0.0:
            cx, cy = self.body_center
            Xu, Yu = np.meshgrid(self.xf, self.yc, indexing="xy")
            Xv, Yv = np.meshgrid(self.xc, self.yf, indexing="xy")
            self.chi_u = (((Xu - cx) ** 2 + (Yu - cy) ** 2) < self.body_radius**2).astype(np.float64)
            self.chi_v = (((Xv - cx) ** 2 + (Yv - cy) ** 2) < self.body_radius**2).astype(np.float64)
        else:
            self.chi_u = np.zeros((self.ny, self.nx + 1))
            self.chi_v = np.zeros((self.ny + 1, self.nx))
        self.has_body = self.body_radius > 0.0
        # implicit diagonal penalisation multiplier, constant in time
        cpen = self.dt / self.eta
        self.pen_u = 1.0 / (1.0 + cpen * self.chi_u)
        self.pen_v = 1.0 / (1.0 + cpen * self.chi_v)
        self.wpen_u = self.pen_u - 1.0
        self.wpen_v = self.pen_v - 1.0
        if self.has_body:
            jj, ii = np.nonzero(self.chi_u > 0)
            self._bu = (slice(max(jj.min() - 1, 0), jj.max() + 2),
                        slice(max(ii.min() - 1, 0), ii.max() + 2))
            jj, ii = np.nonzero(self.chi_v > 0)
            self._bv = (slice(max(jj.min() - 1, 0), jj.max() + 2),
                        slice(max(ii.min() - 1, 0), ii.max() + 2))
        else:
            self._bu = (slice(0, 0), slice(0, 0))
            self._bv = (slice(0, 0), slice(0, 0))

        self.poisson = NeumannPoisson(self.ny, self.nx, self.dy, self.dx, workers=self.workers)

        # preallocated work buffers (the step is memory-bandwidth bound)
        ny, nx = self.ny, self.nx
        self._uc = np.empty((ny, nx))
        self._vc = np.empty((ny, nx))
        self._up = np.empty((ny + 2, nx + 1))
        self._vp = np.empty((ny + 1, nx + 2))
        self._cor = np.empty((ny + 1, nx + 1))
        self._uv = np.empty((ny + 1, nx + 1))
        self._ru = np.empty((ny, nx - 1))
        self._rut = np.empty((ny, nx - 1))
        self._rv = np.empty((ny - 1, nx))
        self._rvt = np.empty((ny - 1, nx))
        self._au = np.empty((ny, nx - 1))
        self._av = np.empty((ny - 1, nx))
        self._div = np.empty((ny, nx))

        # state
        self.u = np.zeros((self.ny, self.nx + 1))
        self.v = np.zeros((self.ny + 1, self.nx))
        self.p = np.zeros((self.ny, self.nx))
        self.rhs_u_prev: Optional[np.ndarray] = None
        self.rhs_v_prev: Optional[np.ndarray] = None
        self.t = 0.0
        self.nstep = 0
        self.last_div_max = 0.0

    # -- boundary data -----------------------------------------------------
    def _u_in(self, t: float) -> np.ndarray:
        if self.inflow_u is None:
            return np.full(self.ny, self.U_inf)
        return np.asarray(self.inflow_u(self.yc, t), dtype=np.float64)

    def _u_out(self, t: float) -> np.ndarray:
        if self.outflow_u is None:
            raise ValueError("outflow='dirichlet' requires outflow_u")
        return np.asarray(self.outflow_u(self.yc, t), dtype=np.float64)

    def _v_in(self, t: float) -> np.ndarray:
        if self.inflow_v is None:
            return np.zeros(self.ny + 1)
        val = self.inflow_v(self.yf, t)
        return np.broadcast_to(np.asarray(val, dtype=np.float64), (self.ny + 1,))

    # -- initial condition -------------------------------------------------
    def set_uniform_flow(self) -> None:
        """Uniform streamwise flow, zero transverse velocity."""
        self.u[:] = self.U_inf
        self.v[:] = 0.0

    def set_fields(self, u: np.ndarray, v: np.ndarray) -> None:
        if u.shape != self.u.shape or v.shape != self.v.shape:
            raise ValueError("shape mismatch in set_fields")
        self.u[:] = u
        self.v[:] = v

    # -- right hand side ---------------------------------------------------
    def _rhs(self, u: np.ndarray, v: np.ndarray, v_in: np.ndarray):
        """Explicit RHS (viscous minus convective) on interior faces.

        Writes into preallocated buffers and returns views of them: the caller
        must not hold on to the result across a call.
        """
        dx, dy, nu = self.dx, self.dy, self.nu
        idx2, idy2 = 1.0 / dx**2, 1.0 / dy**2

        uc, vc = self._uc, self._vc
        np.add(u[:, :-1], u[:, 1:], out=uc)
        uc *= 0.5
        np.add(v[:-1, :], v[1:, :], out=vc)
        vc *= 0.5

        # ghost extension in y for u (free slip: du/dy = 0)
        up = self._up
        up[1:-1] = u
        up[0] = u[0]
        up[-1] = u[-1]
        # ghost extension in x for v (inflow Dirichlet, outflow dv/dx = 0).
        # The inflow ghost uses quadratic (three-point) extrapolation: the
        # cheaper linear form 2 v_b - v_0 leaves the viscous term at the first
        # cell only O(1) accurate and destroys global second-order convergence.
        vp = self._vp
        vp[:, 1:-1] = v
        vp[:, 0] = (8.0 / 3.0) * v_in - 2.0 * v[:, 0] + (1.0 / 3.0) * v[:, 1]
        vp[:, -1] = v[:, -1]

        cor, uv = self._cor, self._uv
        np.add(up[:-1], up[1:], out=cor)            # 2 * u at cell corners
        np.add(vp[:, :-1], vp[:, 1:], out=uv)       # 2 * v at cell corners
        uv[:, 0] = 2.0 * v_in                       # exact value on the inflow face
        uv *= cor
        uv *= 0.25                                  # uv product at cell corners

        # -- u momentum on interior faces i = 1 .. nx-1
        uc *= uc                                    # uc now holds u_centre^2
        ru, rut = self._ru, self._rut
        np.subtract(uc[:, 1:], uc[:, :-1], out=ru)
        ru *= -1.0 / dx
        np.subtract(uv[1:, 1:-1], uv[:-1, 1:-1], out=rut)
        rut *= 1.0 / dy
        ru -= rut
        # viscous, x
        np.add(u[:, :-2], u[:, 2:], out=rut)
        rut -= 2.0 * u[:, 1:-1]
        rut *= nu * idx2
        ru += rut
        # viscous, y
        np.add(up[:-2, 1:-1], up[2:, 1:-1], out=rut)
        rut -= 2.0 * up[1:-1, 1:-1]
        rut *= nu * idy2
        ru += rut

        # -- v momentum on interior faces j = 1 .. ny-1
        vc *= vc
        rv, rvt = self._rv, self._rvt
        np.subtract(vc[1:, :], vc[:-1, :], out=rv)
        rv *= -1.0 / dy
        np.subtract(uv[1:-1, 1:], uv[1:-1, :-1], out=rvt)
        rvt *= 1.0 / dx
        rv -= rvt
        np.add(vp[1:-1, :-2], vp[1:-1, 2:], out=rvt)
        rvt -= 2.0 * vp[1:-1, 1:-1]
        rvt *= nu * idx2
        rv += rvt
        np.add(v[:-2, :], v[2:, :], out=rvt)
        rvt -= 2.0 * v[1:-1, :]
        rvt *= nu * idy2
        rv += rvt
        return ru, rv

    # -- one time step -----------------------------------------------------
    def step(self) -> Tuple[float, float]:
        """Advance one step. Returns (Cd, Cl) of the penalised body."""
        dt, dx, dy = self.dt, self.dx, self.dy
        t = self.t
        v_in = self._v_in(t)

        ru, rv = self._rhs(self.u, self.v, v_in)
        au, av = self._au, self._av
        if self.rhs_u_prev is None:
            self.rhs_u_prev = np.empty_like(ru)
            self.rhs_v_prev = np.empty_like(rv)
            au[:] = ru
            av[:] = rv
        else:
            np.multiply(ru, 1.5, out=au)
            np.multiply(self.rhs_u_prev, -0.5, out=self.rhs_u_prev)
            au += self.rhs_u_prev
            np.multiply(rv, 1.5, out=av)
            np.multiply(self.rhs_v_prev, -0.5, out=self.rhs_v_prev)
            av += self.rhs_v_prev
        self.rhs_u_prev[:] = ru
        self.rhs_v_prev[:] = rv

        us, vs = self.u, self.v          # updated in place
        au *= dt
        av *= dt
        us[:, 1:-1] += au
        vs[1:-1, :] += av
        if self.pressure_scheme != "chorin":
            p = self.p
            us[:, 1:-1] -= (dt / dx) * (p[:, 1:] - p[:, :-1])
            vs[1:-1, :] -= (dt / dy) * (p[1:, :] - p[:-1, :])

        # boundary faces
        if self.outflow == "convective":
            uo = us[:, -1]
            uo -= (dt * self.u_conv / dx) * (uo - us[:, -2])
        else:
            us[:, -1] = self._u_out(t + dt)
        us[:, 0] = self._u_in(t + dt)
        vs[0, :] = 0.0
        vs[-1, :] = 0.0

        # Brinkman penalisation, implicit and diagonal, u_body = 0.
        # Only the body bounding box is touched (the multiplier is 1 elsewhere).
        if self.has_body:
            bu, bv = self._bu, self._bv
            fx = -float(np.sum(us[bu] * self.wpen_u[bu])) / dt * dx * dy
            fy = -float(np.sum(vs[bv] * self.wpen_v[bv])) / dt * dx * dy
            us[bu] *= self.pen_u[bu]
            vs[bv] *= self.pen_v[bv]
        else:
            fx = 0.0
            fy = 0.0

        # global flux correction so that the all-Neumann Poisson problem is
        # compatible (top and bottom carry no flux because v = 0 there)
        if self.outflow == "convective":
            flux_in = us[:, 0].sum()
            flux_out = us[:, -1].sum()
            if abs(flux_out) < 1e-12:
                us[:, -1] += (flux_in - flux_out) / self.ny
            else:
                us[:, -1] *= flux_in / flux_out

        # pressure projection
        div = self._div
        np.subtract(us[:, 1:], us[:, :-1], out=div)
        div *= 1.0 / dx
        np.subtract(vs[1:, :], vs[:-1, :], out=self._uc)
        self._uc *= 1.0 / dy
        div += self._uc

        phi = self.poisson.solve(div * (1.0 / dt))
        us[:, 1:-1] -= (dt / dx) * (phi[:, 1:] - phi[:, :-1])
        vs[1:-1, :] -= (dt / dy) * (phi[1:, :] - phi[:-1, :])

        if self.pressure_scheme == "chorin":
            self.p = phi
        elif self.pressure_scheme == "incremental":
            self.p = self.p + phi
        else:
            self.p = self.p + phi - self.nu * div

        self.t += dt
        self.nstep += 1

        inv = 1.0 / (self.U_inf**2 * 2.0 * max(self.body_radius, 1e-12))
        return 2.0 * fx * inv, 2.0 * fy * inv

    # -- diagnostics -------------------------------------------------------
    def divergence(self) -> np.ndarray:
        return (self.u[:, 1:] - self.u[:, :-1]) / self.dx + (self.v[1:, :] - self.v[:-1, :]) / self.dy

    def max_divergence(self) -> float:
        return float(np.max(np.abs(self.divergence())))

    def cfl(self) -> float:
        return float(self.dt * (np.max(np.abs(self.u)) / self.dx + np.max(np.abs(self.v)) / self.dy))

    def max_speed(self) -> float:
        return float(max(np.max(np.abs(self.u)), np.max(np.abs(self.v))))

    def centred_velocity(self) -> Tuple[np.ndarray, np.ndarray]:
        """Cell-centre velocities, shape (ny, nx) each."""
        uc = 0.5 * (self.u[:, :-1] + self.u[:, 1:])
        vc = 0.5 * (self.v[:-1, :] + self.v[1:, :])
        return uc, vc

    # -- checkpointing -----------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "u": self.u,
            "v": self.v,
            "p": self.p,
            "rhs_u_prev": self.rhs_u_prev if self.rhs_u_prev is not None else np.zeros(0),
            "rhs_v_prev": self.rhs_v_prev if self.rhs_v_prev is not None else np.zeros(0),
            "has_prev": np.array(self.rhs_u_prev is not None),
            "t": np.array(self.t),
            "nstep": np.array(self.nstep),
        }

    def load_state_dict(self, d: dict) -> None:
        self.u = np.array(d["u"], dtype=np.float64)
        self.v = np.array(d["v"], dtype=np.float64)
        self.p = np.array(d["p"], dtype=np.float64)
        if bool(d["has_prev"]):
            self.rhs_u_prev = np.array(d["rhs_u_prev"], dtype=np.float64)
            self.rhs_v_prev = np.array(d["rhs_v_prev"], dtype=np.float64)
        else:
            self.rhs_u_prev = None
            self.rhs_v_prev = None
        self.t = float(d["t"])
        self.nstep = int(d["nstep"])


# --------------------------------------------------------------------------
# Doubly periodic solver (Taylor-Green unit test only)
# --------------------------------------------------------------------------
class NS2DPeriodic:
    """Doubly periodic MAC fractional-step solver, FFT Poisson.

    u lives at (i dx, (j+1/2) dy), v at ((i+1/2) dx, j dy), p at centres.
    All arrays have shape (ny, nx).
    """

    def __init__(self, nx: int, ny: int, lx: float, ly: float, nu: float, dt: float,
                 pressure_scheme: str = "rotational", workers: int = 4) -> None:
        self.pressure_scheme = pressure_scheme
        self.nx, self.ny = int(nx), int(ny)
        self.lx, self.ly = float(lx), float(ly)
        self.dx = self.lx / self.nx
        self.dy = self.ly / self.ny
        self.nu = float(nu)
        self.dt = float(dt)
        self.poisson = PeriodicPoisson(self.ny, self.nx, self.dy, self.dx, workers=workers)
        self.u = np.zeros((self.ny, self.nx))
        self.v = np.zeros((self.ny, self.nx))
        self.p = np.zeros((self.ny, self.nx))
        self.rhs_u_prev: Optional[np.ndarray] = None
        self.rhs_v_prev: Optional[np.ndarray] = None
        self.t = 0.0
        self.nstep = 0
        # face coordinates
        self.xu = np.arange(self.nx) * self.dx
        self.yu = (np.arange(self.ny) + 0.5) * self.dy
        self.xv = (np.arange(self.nx) + 0.5) * self.dx
        self.yv = np.arange(self.ny) * self.dy

    def _rhs(self, u: np.ndarray, v: np.ndarray):
        dx, dy, nu = self.dx, self.dy, self.nu
        uc = 0.5 * (u + np.roll(u, -1, axis=1))       # cell centres
        vc = 0.5 * (v + np.roll(v, -1, axis=0))
        u_cor = 0.5 * (np.roll(u, 1, axis=0) + u)     # corners (i dx, j dy)
        v_cor = 0.5 * (np.roll(v, 1, axis=1) + v)
        uv = u_cor * v_cor

        adv_u = (uc**2 - np.roll(uc**2, 1, axis=1)) / dx + (np.roll(uv, -1, axis=0) - uv) / dy
        lap_u = (np.roll(u, 1, axis=1) - 2.0 * u + np.roll(u, -1, axis=1)) / dx**2 + (
            np.roll(u, 1, axis=0) - 2.0 * u + np.roll(u, -1, axis=0)
        ) / dy**2
        adv_v = (vc**2 - np.roll(vc**2, 1, axis=0)) / dy + (np.roll(uv, -1, axis=1) - uv) / dx
        lap_v = (np.roll(v, 1, axis=1) - 2.0 * v + np.roll(v, -1, axis=1)) / dx**2 + (
            np.roll(v, 1, axis=0) - 2.0 * v + np.roll(v, -1, axis=0)
        ) / dy**2
        return nu * lap_u - adv_u, nu * lap_v - adv_v

    def step(self) -> None:
        dt, dx, dy = self.dt, self.dx, self.dy
        rhs_u, rhs_v = self._rhs(self.u, self.v)
        if self.rhs_u_prev is None:
            au, av = rhs_u, rhs_v
        else:
            au = 1.5 * rhs_u - 0.5 * self.rhs_u_prev
            av = 1.5 * rhs_v - 0.5 * self.rhs_v_prev
        self.rhs_u_prev, self.rhs_v_prev = rhs_u, rhs_v

        us = self.u + dt * au
        vs = self.v + dt * av
        if self.pressure_scheme != "chorin":
            us = us - dt * (self.p - np.roll(self.p, 1, axis=1)) / dx
            vs = vs - dt * (self.p - np.roll(self.p, 1, axis=0)) / dy
        div = (np.roll(us, -1, axis=1) - us) / dx + (np.roll(vs, -1, axis=0) - vs) / dy
        phi = self.poisson.solve(div / dt)
        self.u = us - dt * (phi - np.roll(phi, 1, axis=1)) / dx
        self.v = vs - dt * (phi - np.roll(phi, 1, axis=0)) / dy
        if self.pressure_scheme == "chorin":
            self.p = phi
        elif self.pressure_scheme == "incremental":
            self.p = self.p + phi
        else:
            self.p = self.p + phi - self.nu * div
        self.t += dt
        self.nstep += 1

    def max_divergence(self) -> float:
        d = (np.roll(self.u, -1, axis=1) - self.u) / self.dx + (
            np.roll(self.v, -1, axis=0) - self.v
        ) / self.dy
        return float(np.max(np.abs(d)))


# --------------------------------------------------------------------------
# Taylor-Green helpers
# --------------------------------------------------------------------------
def taylor_green_fields(x: np.ndarray, y: np.ndarray, t: float, nu: float):
    """Exact Taylor-Green solution, u = sin(x) cos(y) exp(-2 nu t)."""
    decay = np.exp(-2.0 * nu * t)
    u = np.sin(x) * np.cos(y) * decay
    v = -np.cos(x) * np.sin(y) * decay
    return u, v


def taylor_green_error_periodic(n: int, nu: float = 0.01, t_end: float = 1.0,
                                dt: Optional[float] = None) -> float:
    """L_inf error of the periodic solver on Taylor-Green at t_end."""
    two_pi = 2.0 * np.pi
    if dt is None:
        dt = t_end / (200 * (n // 32))
    nsteps = int(round(t_end / dt))
    dt = t_end / nsteps
    s = NS2DPeriodic(n, n, two_pi, two_pi, nu, dt)
    Xu, Yu = np.meshgrid(s.xu, s.yu, indexing="xy")
    Xv, Yv = np.meshgrid(s.xv, s.yv, indexing="xy")
    u0, _ = taylor_green_fields(Xu, Yu, 0.0, nu)
    _, v0 = taylor_green_fields(Xv, Yv, 0.0, nu)
    s.u[:] = u0
    s.v[:] = v0
    for _ in range(nsteps):
        s.step()
    ue, _ = taylor_green_fields(Xu, Yu, s.t, nu)
    _, ve = taylor_green_fields(Xv, Yv, s.t, nu)
    return float(max(np.max(np.abs(s.u - ue)), np.max(np.abs(s.v - ve))))


def taylor_green_error_slipbox(n: int, nu: float = 0.01, t_end: float = 1.0,
                               dt: Optional[float] = None) -> float:
    """L_inf error of the channel solver on Taylor-Green in a slip box.

    The domain is [0, 2 pi]^2. The exact Taylor-Green solution satisfies
    v = 0 and du/dy = 0 on y = 0, 2 pi (the free-slip walls of the production
    configuration) and dp/dn = 0 on all four sides (the all-Neumann pressure
    boundary condition of the production configuration). u is prescribed on
    the left and right faces. This therefore exercises the production
    discretisation, Poisson solve and wall treatment.
    """
    two_pi = 2.0 * np.pi
    if dt is None:
        dt = t_end / (200 * (n // 32))
    nsteps = int(round(t_end / dt))
    dt = t_end / nsteps

    def v_ghost(yf, t):
        return -np.sin(yf) * np.exp(-2.0 * nu * t)     # v(x=0, y)

    s = NS2DChannel(
        nx=n, ny=n, xmin=0.0, xmax=two_pi, ymin=0.0, ymax=two_pi,
        nu=nu, dt=dt, body_radius=0.0, outflow="dirichlet",
        inflow_u=lambda yc, t: np.zeros_like(yc), inflow_v=v_ghost,
        outflow_u=lambda yc, t: np.zeros_like(yc),
    )
    # u(0, y) = sin(0) cos(y) = 0 and u(2pi, y) = sin(2pi) cos(y) = 0
    Xu, Yu = np.meshgrid(s.xf, s.yc, indexing="xy")
    Xv, Yv = np.meshgrid(s.xc, s.yf, indexing="xy")
    u0, _ = taylor_green_fields(Xu, Yu, 0.0, nu)
    _, v0 = taylor_green_fields(Xv, Yv, 0.0, nu)
    s.set_fields(u0, v0)
    for _ in range(nsteps):
        s.step()
    ue, _ = taylor_green_fields(Xu, Yu, s.t, nu)
    _, ve = taylor_green_fields(Xv, Yv, s.t, nu)
    return float(max(np.max(np.abs(s.u - ue)), np.max(np.abs(s.v - ve))))
