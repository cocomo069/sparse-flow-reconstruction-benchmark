"""Guided reverse sampling: the three guidance variants.

The reverse chain is the generalised DDIM/DDPM transition of
:meth:`src.diffusion.schedule.NoiseSchedule.ddim_step`, walked backwards over a respaced
subsequence of timesteps (sampling-step axis S: 10, 50, 250 steps). On top of the unconditional
step, three guidance mechanisms can be switched on **independently**, so the whole
ablation is a config change and never a code change:

``dps``
    Soft diffusion posterior sampling (Chung et al. 2022). At each step the Tweedie
    estimate ``x0_hat(x_t)`` is formed, the measurement residual ``y - C x0_hat`` is
    computed at the sensor rows, and the update is

        x_{t-1} <- x_{t-1}^uncond - zeta * grad_{x_t} || y - C x0_hat(x_t) ||_2 .

    Taking the gradient of the **norm** rather than the squared norm is exactly the
    "zeta_t scaled by the residual norm", because
    ``grad ||r||_2 = grad ||r||_2^2 / (2 ||r||_2)``. A large mismatch therefore does not
    produce an oversized step. The gradient is clipped per sample at ``grad_clip *
    sqrt(n)``.

``replace``
    Hard data consistency, in either of two forms selected by ``replace_target``:

    ``'x0'`` (default) overwrites the sensor entries of the **Tweedie estimate**
    ``x0_hat`` with the readings before the reverse step, so the step re-noises a
    data-consistent clean field coherently with the predicted ``eps``.

    ``'xt'`` is the classic RePaint/Song form the textbook version:
    overwrite the sensor entries of the iterate *after* the step with the measurement
    noised to the target level, ``sqrt(abar_prev) y + sqrt(1 - abar_prev) z``.

    Both give sensor entries exactly equal to the readings at the end of sampling, but
    they are not equally accurate. On the 16-dimensional oracle problem of
    ``tests/test_diffusion.py`` the ``'x0'`` form recovers the analytic conditional mean
    to 3.4 % and its covariance to 5.2 %, while the ``'xt'`` form is off by 21 % in the
    mean: injecting fresh noise into the sensor entries at every step breaks the
    coherence between the clean estimate and the level it is re-noised to, and the
    unobserved field never accumulates the evidence. ``'x0'`` is therefore the default and
    ``'xt'`` is kept as the ablation; ``replace_noise`` ('path' reuses one forward-process
    draw for the whole chain, 'fresh' draws per step) only affects ``'xt'``.

``phys``
    Physics-residual guidance in the spirit of PiRD: an extra descent step on the
    normalised divergence of the Tweedie estimate,
    ``zeta_phys * grad_{x_t} ( ||div(x0_hat)||^2 / ||grad(x0_hat)||^2 )``.

``guidance`` accepts the initial registry names (``'none'``, ``'dps'``, ``'replace'``,
``'dps_phys'``) and any ``'+'``-joined combination of the primitives, so
``'dps+replace'`` is a legal ablation cell without touching this file.

Numerical safety: ``x0_hat`` is clamped to ``[-clamp, clamp]``, the guidance
gradient is norm-clipped, and a non-finite iterate aborts the run with the full config
logged rather than writing a quietly poisoned row.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

import numpy as np
import torch

from src import thermal
from src.diffusion.schedule import NoiseSchedule

if TYPE_CHECKING:  # pragma: no cover
    from src.config import RunConfig
    from src.datasets import FlowDataset
    from src.sensors import SensorSet

log = logging.getLogger(__name__)

PRIMITIVES: tuple[str, ...] = ("dps", "replace", "phys")

_GUIDANCE_ALIASES: dict[str, tuple[str, ...]] = {
    "none": (),
    "uncond": (),
    "unconditional": (),
    "dps": ("dps",),
    "soft": ("dps",),
    "replace": ("replace",),
    "hard": ("replace",),
    "phys": ("phys",),
    "dps_phys": ("dps", "phys"),
    "diff_dps": ("dps",),
    "diff_replace": ("replace",),
    "diff_phys": ("dps", "phys"),
}


def parse_guidance(spec: str | Iterable[str]) -> frozenset[str]:
    """Turn a guidance name into the set of active primitives.

    ``'dps_phys'`` and ``'dps+phys'`` both give ``{'dps', 'phys'}``; ``'none'`` gives the
    empty set (pure unconditional sampling, used for the sanity figures).
    """
    if not isinstance(spec, str):
        parts: list[str] = [str(s) for s in spec]
    else:
        parts = [s for s in str(spec).strip().lower().replace(",", "+").split("+") if s]
    active: set[str] = set()
    for part in parts:
        if part in _GUIDANCE_ALIASES:
            active.update(_GUIDANCE_ALIASES[part])
        elif part in PRIMITIVES:
            active.add(part)
        else:
            raise ValueError(
                f"unknown guidance {part!r}; expected any of "
                f"{sorted(set(_GUIDANCE_ALIASES) | set(PRIMITIVES))} "
                "or a '+'-joined combination"
            )
    return frozenset(active)


# --------------------------------------------------------------------------------------
# the differentiable divergence: ``src/physics.py`` owns it, this is only the import plumbing
# --------------------------------------------------------------------------------------


def _fallback_divergence_torch(
    uv: torch.Tensor, dx: float, dy: float, periodic: tuple[bool, bool]
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Local first derivatives, used for two things.

    Returns ``(divergence, (du/dx, du/dy, dv/dx, dv/dy))``. The four derivatives are the
    normalising denominator ``||grad(x0_hat)||^2`` of the physics-guidance term;
    ``src.physics`` exposes ``gradient_norm`` only in NumPy, so the differentiable
    denominator is computed here.

    The divergence half is a **fallback only**: :func:`_resolve_divergence` prefers
    ``src.physics.divergence_torch`` (maths in ``src/physics.py``) and drops to this when
    ``src/physics.py`` is absent, so that this package's tests can run standalone. Second-
    order central differences in the interior, second-order one-sided at a non-periodic
    edge, wrap-around on a periodic axis, matching the accuracy contract of
    ``physics.divergence``.
    """
    per_y, per_x = bool(periodic[0]), bool(periodic[1])
    u = uv[..., 0, :, :]
    v = uv[..., 1, :, :]

    def d_dx(a: torch.Tensor) -> torch.Tensor:
        if per_x:
            return (torch.roll(a, -1, dims=-1) - torch.roll(a, 1, dims=-1)) / (2.0 * dx)
        out = torch.empty_like(a)
        out[..., 1:-1] = (a[..., 2:] - a[..., :-2]) / (2.0 * dx)
        out[..., 0] = (-3.0 * a[..., 0] + 4.0 * a[..., 1] - a[..., 2]) / (2.0 * dx)
        out[..., -1] = (3.0 * a[..., -1] - 4.0 * a[..., -2] + a[..., -3]) / (2.0 * dx)
        return out

    def d_dy(a: torch.Tensor) -> torch.Tensor:
        if per_y:
            return (torch.roll(a, -1, dims=-2) - torch.roll(a, 1, dims=-2)) / (2.0 * dy)
        out = torch.empty_like(a)
        out[..., 1:-1, :] = (a[..., 2:, :] - a[..., :-2, :]) / (2.0 * dy)
        out[..., 0, :] = (-3.0 * a[..., 0, :] + 4.0 * a[..., 1, :] - a[..., 2, :]) / (2.0 * dy)
        out[..., -1, :] = (3.0 * a[..., -1, :] - 4.0 * a[..., -2, :] + a[..., -3, :]) / (2.0 * dy)
        return out

    return d_dx(u) + d_dy(v), (d_dx(u), d_dy(u), d_dx(v), d_dy(v))


def _resolve_divergence() -> tuple[Callable[..., tuple], bool]:
    """Return ``(divergence_fn, from_physics_module)``.

    ``src/physics.py`` provides ``divergence`` (NumPy) and
    ``leray_project_torch``; the torch divergence may be named ``divergence_torch`` or as a
    dtype-polymorphic ``divergence``. Both names are tried, in that order, before falling
    back to the local implementation above.
    """
    try:
        import src.physics as physics  # noqa: WPS433 (deliberate optional dependency)
    except ImportError:
        log.debug("src.physics not present yet; using the temporary local divergence")
        return _fallback_divergence_torch, False

    fn = getattr(physics, "divergence_torch", None)
    if fn is None:
        candidate = getattr(physics, "divergence", None)
        if candidate is not None:
            probe = torch.zeros(1, 2, 4, 4, requires_grad=True)
            try:
                out = candidate(probe, 1.0, 1.0, (True, True))
                if isinstance(out, torch.Tensor) and out.requires_grad:
                    fn = candidate
            except Exception:  # pragma: no cover - the NumPy-only case
                fn = None
    if fn is None:
        log.warning(
            "src.physics exposes no differentiable divergence; using the local fallback."
        )
        return _fallback_divergence_torch, False

    def _wrapped(uv, dx, dy, periodic):
        div = fn(uv, dx, dy, periodic)
        return div, None

    return _wrapped, True


# --------------------------------------------------------------------------------------
# field geometry
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldSpec:
    """The geometry the sampler needs, decoupled from :class:`~src.datasets.FlowDataset`.

    Keeping this separate is what lets the oracle-score test run the *same* sampler code on
    a 16-dimensional analytic Gaussian laid out as a ``(2, 2, 4)`` field, which is the only
    way that test can certify the guidance mathematics rather than a toy re-implementation.
    """

    Ny: int
    Nx: int
    dx: float = 1.0
    dy: float = 1.0
    periodic: tuple[bool, bool] = (False, False)
    mask: np.ndarray | None = None  # (Ny, Nx) bool, None means all valid

    @property
    def Npix(self) -> int:
        return int(self.Ny * self.Nx)

    @property
    def n(self) -> int:
        return int(2 * self.Ny * self.Nx)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (2, int(self.Ny), int(self.Nx))

    @classmethod
    def from_dataset(cls, ds: "FlowDataset") -> "FieldSpec":
        return cls(
            Ny=int(ds.Ny),
            Nx=int(ds.Nx),
            dx=float(ds.dx),
            dy=float(ds.dy),
            periodic=(bool(ds.periodic[0]), bool(ds.periodic[1])),
            mask=np.asarray(ds.mask, dtype=bool),
        )

    @classmethod
    def coerce(cls, obj: "FieldSpec | FlowDataset") -> "FieldSpec":
        if isinstance(obj, FieldSpec):
            return obj
        return cls.from_dataset(obj)  # type: ignore[arg-type]

    def mask_tensor(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if self.mask is None:
            return None
        if bool(self.mask.all()):
            return None
        return torch.as_tensor(self.mask, dtype=dtype, device=device).reshape(1, 1, self.Ny, self.Nx)


def _rows_of(ss: "SensorSet | Sequence[int] | np.ndarray") -> np.ndarray:
    """The ``(2p,)`` flat row indices of a sensor set."""
    rows = getattr(ss, "rows", ss)
    return np.asarray(rows, dtype=np.int64).reshape(-1)


# --------------------------------------------------------------------------------------
# the sampler
# --------------------------------------------------------------------------------------


class GuidedSampler:
    """Reverse sampling with switchable measurement and physics guidance.

    Parameters
    ----------
    model
        An epsilon predictor with signature ``model(x, t) -> eps_hat``, ``x`` of shape
        ``(M, 2, Ny, Nx)`` and ``t`` a ``(M,)`` long tensor. In the oracle test this is the
        analytic score of a Gaussian; in production it is the EMA U-Net.
    schedule
        The :class:`NoiseSchedule` the model was trained with.
    ds
        A :class:`~src.datasets.FlowDataset` or a :class:`FieldSpec`.
    steps
        Number of respaced reverse steps (Axis S: 10, 50, 250).
    eta
        1.0 gives DDPM ancestral sampling, 0.0 deterministic DDIM.
    guidance
        See :func:`parse_guidance`.
    zeta, zeta_phys
        Guidance strengths. ``zeta = 0`` reproduces unconditional sampling
        exactly, bit for bit, given the same seed.
    clamp
        ``x0_hat`` is clamped to ``[-clamp, clamp]`` in normalised units.
    """

    def __init__(
        self,
        model: Any,
        schedule: NoiseSchedule,
        ds: "FieldSpec | FlowDataset",
        steps: int = 50,
        eta: float = 1.0,
        guidance: str = "dps",
        zeta: float = 1.0,
        zeta_phys: float = 0.0,
        clamp: float = 5.0,
        *,
        device: str | torch.device | None = None,
        grad_clip: float = 10.0,
        chunk: int | None = None,
        sigma_meas: float = 0.0,
        replace_target: str = "x0",
        replace_noise: str = "fresh",
    ) -> None:
        self.model = model
        self.schedule = schedule
        self.spec = FieldSpec.coerce(ds)
        self.steps = int(steps)
        self.eta = float(eta)
        self.guidance_name = str(guidance)
        self.guidance = parse_guidance(guidance)
        self.zeta = float(zeta)
        self.zeta_phys = float(zeta_phys)
        self.clamp = float(clamp)
        self.grad_clip = float(grad_clip)
        self.chunk = None if chunk is None else int(chunk)
        self.sigma_meas = float(sigma_meas)
        if replace_target not in ("x0", "xt"):
            raise ValueError(f"replace_target must be 'x0' or 'xt', got {replace_target!r}")
        if replace_noise not in ("path", "fresh"):
            raise ValueError(f"replace_noise must be 'path' or 'fresh', got {replace_noise!r}")
        self.replace_target = replace_target
        self.replace_noise = replace_noise

        if device is None:
            device = getattr(model, "device", None)
            if device is None:
                try:
                    device = next(model.parameters()).device  # type: ignore[union-attr]
                except (StopIteration, AttributeError):
                    device = schedule.device
        self.device = torch.device(device)
        self.schedule.to(self.device)

        self.timesteps: np.ndarray = self.schedule.respaced(self.steps)
        self._divergence, self._divergence_from_physics = _resolve_divergence()
        self._nfe: int = 0

    # -- diagnostics --------------------------------------------------------------------

    @property
    def n_function_evals(self) -> int:
        """Model evaluations used by the last :meth:`sample` call (per member)."""
        return self._nfe

    def describe(self) -> dict[str, Any]:
        """The sampler settings that become CSV columns."""
        return {
            "guidance": self.guidance_name,
            "guidance_active": "+".join(sorted(self.guidance)) or "none",
            "sample_steps": int(self.timesteps.size),
            "eta": self.eta,
            "zeta": self.zeta,
            "zeta_phys": self.zeta_phys,
            "clamp": self.clamp,
            "replace_target": self.replace_target,
            "replace_noise": self.replace_noise,
        }

    # -- guidance terms -----------------------------------------------------------------

    def _data_residual(
        self,
        x0_hat: torch.Tensor,
        y: torch.Tensor,
        rows: torch.Tensor,
        keep: torch.Tensor,
    ) -> torch.Tensor:
        """``|| (y - C x0_hat) * keep ||_2`` per ensemble member, summed for one backward."""
        pred = x0_hat.reshape(x0_hat.shape[0], -1).index_select(1, rows)
        resid = (y.unsqueeze(0) - pred) * keep.unsqueeze(0)
        return torch.linalg.vector_norm(resid, dim=1)

    def _physics_residual(self, x0_hat: torch.Tensor) -> torch.Tensor:
        """Normalised squared divergence of the Tweedie estimate, per member."""
        out = self._divergence(x0_hat, self.spec.dx, self.spec.dy, self.spec.periodic)
        div, grads = out if isinstance(out, tuple) else (out, None)
        num = (div**2).flatten(1).sum(dim=1)
        if grads is None:
            grads = self._fd_gradients(x0_hat)
        den = sum((g**2).flatten(1).sum(dim=1) for g in grads)
        return num / (den + 1e-12)

    def _fd_gradients(self, uv: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The four first derivatives, used only as the divergence-guidance denominator."""
        _div, grads = _fallback_divergence_torch(
            uv, self.spec.dx, self.spec.dy, self.spec.periodic
        )
        return grads  # type: ignore[return-value]

    def _clip(self, g: torch.Tensor) -> torch.Tensor:
        """Per-member norm clip at ``grad_clip * sqrt(n)``."""
        limit = self.grad_clip * float(np.sqrt(self.spec.n))
        norm = torch.linalg.vector_norm(g.reshape(g.shape[0], -1), dim=1)
        scale = torch.clamp(limit / (norm + 1e-12), max=1.0)
        return g * scale.reshape(-1, *((1,) * (g.ndim - 1)))

    # -- the reverse chain ---------------------------------------------------------------

    def sample(
        self,
        y: np.ndarray | torch.Tensor,
        keep: np.ndarray | torch.Tensor | None,
        ss: "SensorSet | Sequence[int] | np.ndarray",
        n_samples: int = 8,
        seed: int = 0,
        x_init: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Draw ``n_samples`` posterior samples for ONE snapshot.

        ``y`` is ``(2p,)`` normalised readings, ``keep`` a ``(2p,)`` bool mask (None means
        all sensors are present), ``ss`` any object exposing ``rows``. Returns
        ``(M, 2, Ny, Nx)`` on the CPU, in normalised units.
        """
        chunk = self.chunk or n_samples
        out: list[torch.Tensor] = []
        drawn = 0
        while drawn < n_samples:
            m = min(chunk, n_samples - drawn)
            out.append(
                self._sample_chunk(y, keep, ss, m, seed=seed, offset=drawn, x_init=x_init)
            )
            drawn += m
        return torch.cat(out, dim=0)

    def _sample_chunk(
        self,
        y: np.ndarray | torch.Tensor,
        keep: np.ndarray | torch.Tensor | None,
        ss: "SensorSet | Sequence[int] | np.ndarray",
        n_samples: int,
        seed: int,
        offset: int,
        x_init: torch.Tensor | None,
    ) -> torch.Tensor:
        spec = self.spec
        dev = self.device
        rows_np = _rows_of(ss)
        rows = torch.as_tensor(rows_np, dtype=torch.long, device=dev)
        y_t = torch.as_tensor(np.asarray(y, dtype=np.float32).reshape(-1), device=dev)
        if y_t.numel() != rows.numel():
            raise ValueError(f"y has {y_t.numel()} entries but the sensor set has {rows.numel()} rows")
        if keep is None:
            keep_t = torch.ones_like(y_t)
        else:
            keep_t = torch.as_tensor(
                np.asarray(keep, dtype=bool).reshape(-1), device=dev
            ).to(y_t.dtype)
            if keep_t.numel() != y_t.numel():
                raise ValueError("keep must have the same length as y")

        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) * 1_000_003 + int(offset))

        mask = spec.mask_tensor(dev, torch.float32)
        shape = (n_samples, 2, spec.Ny, spec.Nx)
        if x_init is not None:
            x = x_init.to(device=dev, dtype=torch.float32).clone()
        else:
            x = torch.randn(shape, generator=gen, device=dev, dtype=torch.float32)
        if mask is not None:
            x = x * mask

        # Only the 'xt' replacement form needs this: with replace_noise='path' the SAME
        # standard normal draw is reused at every timestep, so the overwritten sensor
        # trajectory is one genuine forward-process path started from y rather than fresh
        # independent noise per step. Neither choice rescues the 'xt' form (both measure
        # about 21 % error on the oracle problem, against 3.9 % for 'x0'), so it is kept as
        # an ablation knob and not as the default.
        eps_obs = (
            torch.randn((n_samples, rows.numel()), generator=gen, device=dev, dtype=torch.float32)
            if ("replace" in self.guidance
                and self.replace_target == "xt"
                and self.replace_noise == "path")
            else None
        )

        ts = self.timesteps
        use_dps = "dps" in self.guidance and self.zeta != 0.0
        use_phys = "phys" in self.guidance and self.zeta_phys != 0.0
        needs_grad = use_dps or use_phys
        self._nfe = 0

        for i in range(ts.size - 1, -1, -1):
            if self.device.type == "cuda":
                thermal.throttle()
            t = int(ts[i])
            t_prev = int(ts[i - 1]) if i > 0 else -1

            if needs_grad:
                x_in = x.detach().requires_grad_(True)
                with torch.enable_grad():
                    eps_hat = self._eval_model(x_in, t, n_samples)
                    x0_hat = self.schedule.predict_x0(x_in, t, eps_hat)
                    x0_hat = torch.clamp(x0_hat, -self.clamp, self.clamp)
                    if mask is not None:
                        x0_hat = x0_hat * mask
                    terms: list[tuple[float, torch.Tensor]] = []
                    if use_dps:
                        terms.append(
                            (self.zeta, self._data_residual(x0_hat, y_t, rows, keep_t).sum())
                        )
                    if use_phys:
                        terms.append((self.zeta_phys, self._physics_residual(x0_hat).sum()))
                    guide = torch.zeros_like(x_in)
                    for k, (coef, loss) in enumerate(terms):
                        (g,) = torch.autograd.grad(
                            loss, x_in, retain_graph=(k < len(terms) - 1)
                        )
                        guide = guide + coef * self._clip(g)
                eps_hat = eps_hat.detach()
                x0_hat = x0_hat.detach()
                x = x_in.detach()
            else:
                with torch.no_grad():
                    eps_hat = self._eval_model(x, t, n_samples)
                    x0_hat = self.schedule.predict_x0(x, t, eps_hat)
                    x0_hat = torch.clamp(x0_hat, -self.clamp, self.clamp)
                    if mask is not None:
                        x0_hat = x0_hat * mask
                guide = None

            with torch.no_grad():
                hard = "replace" in self.guidance
                if hard and self.replace_target == "x0":
                    # Constrain the clean estimate, not the noisy iterate: the measurement
                    # is a statement about x_0. The reverse step then re-noises it in a way
                    # that stays coherent with eps_hat.
                    x0_hat = self._overwrite(x0_hat, y_t, rows, keep_t)
                noise = (
                    torch.randn(shape, generator=gen, device=dev, dtype=torch.float32)
                    if (self.eta > 0.0 and t_prev >= 0)
                    else None
                )
                x, _ = self.schedule.ddim_step(
                    x, eps_hat, t, t_prev, eta=self.eta, noise=noise, x0_hat=x0_hat
                )
                if guide is not None:
                    x = x - guide
                if hard and self.replace_target == "xt":
                    x = self._replace(x, y_t, rows, keep_t, t_prev, gen, eps_obs)
                if mask is not None:
                    x = x * mask
                self._guard(x, t)

        return x.detach().to("cpu")

    def _eval_model(self, x: torch.Tensor, t: int, n_samples: int) -> torch.Tensor:
        t_vec = torch.full((n_samples,), int(t), dtype=torch.long, device=x.device)
        self._nfe += 1
        return self.model(x, t_vec)

    def _overwrite(
        self,
        field: torch.Tensor,
        y: torch.Tensor,
        rows: torch.Tensor,
        keep: torch.Tensor,
    ) -> torch.Tensor:
        """Set the kept sensor entries of a field to the readings, leaving the rest alone."""
        flat = field.reshape(field.shape[0], -1)
        current = flat.index_select(1, rows)
        blended = keep.unsqueeze(0) * y.unsqueeze(0) + (1.0 - keep).unsqueeze(0) * current
        return flat.index_copy(1, rows, blended).reshape(field.shape)

    def _replace(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        rows: torch.Tensor,
        keep: torch.Tensor,
        t_prev: int,
        gen: torch.Generator,
        eps_obs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hard data consistency: overwrite sensor entries with the measurement at ``t_prev``.

        ``eps_obs`` is the fixed per-member forward-path noise when ``replace_noise='path'``;
        None means a fresh draw at this step. At the final transition ``t_prev < 0`` so
        ``abar_prev = 1`` and the entries become the readings exactly.
        """
        flat = x.reshape(x.shape[0], -1)
        if t_prev < 0:
            noised = y.unsqueeze(0).expand(x.shape[0], -1)
        else:
            ab_prev = self.schedule.abar(t_prev).to(device=x.device, dtype=x.dtype)
            z = (
                eps_obs
                if eps_obs is not None
                else torch.randn(
                    (x.shape[0], rows.numel()), generator=gen, device=x.device, dtype=x.dtype
                )
            )
            noised = ab_prev.sqrt() * y.unsqueeze(0) + (1.0 - ab_prev).sqrt() * z
        current = flat.index_select(1, rows)
        blended = keep.unsqueeze(0) * noised + (1.0 - keep).unsqueeze(0) * current
        flat = flat.index_copy(1, rows, blended)
        return flat.reshape(x.shape)

    def _guard(self, x: torch.Tensor, t: int) -> None:
        if not torch.isfinite(x).all():
            cfg = self.describe()
            log.error("non-finite iterate at t = %d with sampler config %s", t, cfg)
            raise RuntimeError(
                f"guided sampling diverged at t = {t}; sampler config {cfg}. "
                "Reduce zeta or zeta_phys."
            )


# --------------------------------------------------------------------------------------
# the Reconstructor wrapper used by the runner
# --------------------------------------------------------------------------------------


class DiffusionReconstructor:
    """``diff_dps``, ``diff_replace`` and ``diff_phys``.

    All three share one unconditional model per dataset, which is what ``TRAIN_KEYS``
    encodes: the literal ``method=diffusion`` collapses the three registry keys onto one
    trained artefact. A run config for any diffusion method must carry
    ``variant['train_variant']`` (use ``'default'``); omitting it raises a loud KeyError in
    ``train_hash`` rather than silently splitting the artefact cache.

    Evaluation-time knobs live in ``cfg.variant``: ``guidance``, ``steps``, ``eta``,
    ``zeta``, ``zeta_phys``, ``n_samples``, ``clamp``, ``sample_seed``.
    """

    TRAIN_KEYS: tuple[str, ...] = (
        "dataset",
        "method=diffusion",
        "variant.train_variant",
        "train_seed",
    )

    #: Registry key to the guidance primitives it selects when the variant is silent.
    METHOD_GUIDANCE: dict[str, str] = {
        "diff_dps": "dps",
        "diff_replace": "replace",
        "diff_phys": "dps_phys",
    }

    #: Evaluation-time defaults. ``zeta = 1.0`` is the baseline of the guidance-scale axis Z.
    #: On the analytic oracle problem of ``tests/test_diffusion.py`` that value is already
    #: deep in the saturated regime (34 % error against the analytic posterior mean, versus
    #: 6.6 % at zeta = 0.06 over the same 250-step chain), so the Axis Z grid almost
    #: certainly needs extending downward on the real datasets. The default is left at the
    #: initial value; the validation-based selection is described in docs/results.md.
    DEFAULTS: dict[str, Any] = {
        "steps": 50,
        "eta": 1.0,
        "zeta": 1.0,
        "zeta_phys": 0.0,
        "n_samples": 8,
        "clamp": 5.0,
        "sample_seed": 0,
        "train_variant": "default",
        "replace_target": "x0",
        "replace_noise": "fresh",
        "grad_clip": 10.0,
    }

    def __init__(self) -> None:
        self.ds: "FlowDataset | None" = None
        self.cfg: "RunConfig | None" = None
        self.device: str = "cpu"
        self.model: Any = None
        self.schedule: NoiseSchedule | None = None
        self.sampler: GuidedSampler | None = None
        self.n_params: int = 0
        self.extra: dict[str, Any] = {}

    # -- helpers ------------------------------------------------------------------------

    @classmethod
    def normalise_variant(cls, method: str, variant: dict | None) -> dict:
        """Fill in the defaults, including the guidance implied by the registry key."""
        v = dict(cls.DEFAULTS)
        v["guidance"] = cls.METHOD_GUIDANCE.get(method, "dps")
        v.update(dict(variant or {}))
        return v

    def fit(
        self,
        ds: "FlowDataset",
        cfg: "RunConfig",
        ss: "SensorSet | None",
        device: str,
    ) -> None:
        """Load the cached unconditional model and build the sampler. Never trains here.

        Diffusion training is a scheduled GPU-queue job (``train_ddpm``); a missing
        artefact is an error, not an invitation to start a multi-hour run inside a sweep.
        """
        from src.config import train_hash
        from src.diffusion.train_ddpm import load_trained_model

        self.ds, self.cfg, self.device = ds, cfg, device
        variant = self.normalise_variant(cfg.method, cfg.variant)
        cfg_for_hash = cfg.replace(variant={**cfg.variant, "train_variant": variant["train_variant"]})
        th = train_hash(cfg_for_hash, self.TRAIN_KEYS)

        self.model, self.schedule, meta = load_trained_model(th, device=device)
        self.n_params = int(meta.get("n_params", 0))
        self.sampler = GuidedSampler(
            self.model,
            self.schedule,
            ds,
            steps=int(variant["steps"]),
            eta=float(variant["eta"]),
            guidance=str(variant["guidance"]),
            zeta=float(variant["zeta"]),
            zeta_phys=float(variant["zeta_phys"]),
            clamp=float(variant["clamp"]),
            device=device,
            grad_clip=float(variant["grad_clip"]),
            replace_target=str(variant["replace_target"]),
            replace_noise=str(variant["replace_noise"]),
        )
        self.extra = {"train_hash": th, **self.sampler.describe()}

    def predict(
        self,
        y: np.ndarray,
        keep: np.ndarray,
        ss: "SensorSet | list[SensorSet]",
        snapshot_idx: np.ndarray,
    ):
        from src.base import Prediction

        if self.sampler is None or self.ds is None or self.cfg is None:
            raise RuntimeError("fit must be called before predict")
        variant = self.normalise_variant(self.cfg.method, self.cfg.variant)
        m = int(variant["n_samples"])
        base_seed = int(variant["sample_seed"])

        y = np.asarray(y, dtype=np.float32)
        n = y.shape[0]
        keep_arr = np.asarray(keep, dtype=bool)
        if keep_arr.ndim == 1:
            keep_arr = np.broadcast_to(keep_arr, y.shape)
        sets = ss if isinstance(ss, list) else [ss] * n

        samples = np.empty((m, n, *self.ds.shape), dtype=np.float32)
        t0 = time.perf_counter()
        for i in range(n):
            drawn = self.sampler.sample(
                y[i], keep_arr[i], sets[i], n_samples=m, seed=base_seed + i
            )
            samples[:, i] = drawn.numpy()
        elapsed = time.perf_counter() - t0

        mean = samples.mean(axis=0)
        std = samples.std(axis=0, ddof=1) if m > 1 else None
        return Prediction(
            mean=mean,
            samples=samples,
            std=std,
            infer_s_per_snap=elapsed / max(n, 1),
            infer_device=str(self.device),
            n_params=self.n_params,
            extra={**self.extra, "ens_size": m},
        )


if __name__ == "__main__":  # pragma: no cover - manual inspection
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log.info("guidance parsing:")
    for name in ("none", "dps", "replace", "dps_phys", "dps+replace"):
        log.info("  %-12s -> %s", name, sorted(parse_guidance(name)))
    fn, from_physics = _resolve_divergence()
    log.info("divergence from src.physics: %s", from_physics)
