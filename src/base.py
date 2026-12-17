"""The reconstructor interface every method implements.

Two shapes are the whole integration contract on the method side:

* readings ``y`` of shape ``(N, 2p)``, the first p entries u, the next p entries v
, in normalised units;
* a :class:`Prediction` whose ``mean`` is ``(N, 2, Ny, Nx)`` in normalised units.

``fit`` may load a cached artefact from ``models/<method>/<train_hash>/`` instead of
training; it is called once per run, ``predict`` once per run on the
whole evaluation split.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:  # avoid import cycles and hard dependencies on other modules
    from src.config import RunConfig
    from src.datasets import FlowDataset
    from src.sensors import SensorSet

log = logging.getLogger(__name__)


@dataclass
class Prediction:
    """What ``predict`` returns.

    Attributes
    ----------
    mean
        ``(N, 2, Ny, Nx)`` normalised. For a sampler this is the ensemble mean.
    samples
        ``(M, N, 2, Ny, Nx)`` normalised, or None for a deterministic method.
    std
        ``(N, 2, Ny, Nx)``, or ``(1, 2, Ny, Nx)`` when the posterior spread does not depend
        on the snapshot (the Bayesian linear estimator), or None.
    infer_s_per_snap
        Wall-clock inference seconds per snapshot, for the cost/accuracy Pareto.
    infer_device
        ``'cpu'`` or ``'cuda'``.
    n_params
        Trainable parameter count; 0 for the linear methods, which report ``r * p`` in
        ``extra`` instead.
    extra
        Free-form diagnostics that become CSV columns, for example ``kappa_theta``,
        ``lambda_ridge``, ``r``, ``ens_size``, ``sample_steps``, ``guidance``, ``zeta``.
    """

    mean: np.ndarray
    samples: np.ndarray | None = None
    std: np.ndarray | None = None
    infer_s_per_snap: float = 0.0
    infer_device: str = "cpu"
    n_params: int = 0
    extra: dict = field(default_factory=dict)

    def check_shapes(self, Ny: int, Nx: int) -> None:
        """Raise ValueError if any array breaks the ``(N, 2, Ny, Nx)`` convention."""
        if self.mean.shape[-3:] != (2, Ny, Nx) or self.mean.ndim != 4:
            raise ValueError(f"Prediction.mean must be (N, 2, {Ny}, {Nx}), got {self.mean.shape}")
        n = self.mean.shape[0]
        if self.samples is not None:
            if self.samples.ndim != 5 or self.samples.shape[1:] != (n, 2, Ny, Nx):
                raise ValueError(
                    f"Prediction.samples must be (M, {n}, 2, {Ny}, {Nx}), "
                    f"got {self.samples.shape}"
                )
        if self.std is not None:
            if self.std.shape not in ((n, 2, Ny, Nx), (1, 2, Ny, Nx)):
                raise ValueError(
                    f"Prediction.std must be ({n} or 1, 2, {Ny}, {Nx}), got {self.std.shape}"
                )


@runtime_checkable
class Reconstructor(Protocol):
    """Structural interface of every entry in ``src.registry.REGISTRY``.

    ``TRAIN_KEYS`` names the config fields that define the trained artefact; it is passed
    to ``src.config.train_hash``. An empty tuple means the method has no
    trained artefact at all (the controls, gappy POD, the Bayesian estimator).
    """

    TRAIN_KEYS: tuple[str, ...]

    def fit(
        self,
        ds: "FlowDataset",
        cfg: "RunConfig",
        ss: "SensorSet | None",
        device: str,
    ) -> None:
        """Prepare the method for this cell; may load a cached artefact instead of training."""
        ...

    def predict(
        self,
        y: np.ndarray,
        keep: np.ndarray,
        ss: "SensorSet | list[SensorSet]",
        snapshot_idx: np.ndarray,
    ) -> Prediction:
        """Reconstruct from ``(N, 2p)`` readings and a ``(N, 2p)`` or ``(2p,)`` keep mask."""
        ...


class BaseReconstructor:
    """Convenience base class with the same interface as :class:`Reconstructor`.

    Subclassing is optional: the registry is typed against the Protocol, so any object with
    ``TRAIN_KEYS``, ``fit`` and ``predict`` qualifies. Inheriting gets the default
    ``TRAIN_KEYS = ()``, a stored ``ds``/``cfg``/``device`` and the shape helpers.
    """

    TRAIN_KEYS: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.ds: "FlowDataset | None" = None
        self.cfg: "RunConfig | None" = None
        self.ss: "SensorSet | None" = None
        self.device: str = "cpu"
        self.n_params: int = 0
        self.extra: dict[str, Any] = {}

    def fit(
        self,
        ds: "FlowDataset",
        cfg: "RunConfig",
        ss: "SensorSet | None",
        device: str,
    ) -> None:
        self.ds, self.cfg, self.ss, self.device = ds, cfg, ss, device

    def predict(
        self,
        y: np.ndarray,
        keep: np.ndarray,
        ss: "SensorSet | list[SensorSet]",
        snapshot_idx: np.ndarray,
    ) -> Prediction:
        raise NotImplementedError

    # -- helpers ------------------------------------------------------------------------

    @staticmethod
    def broadcast_keep(keep: np.ndarray, n: int, two_p: int) -> np.ndarray:
        """Normalise a ``(2p,)`` or ``(N, 2p)`` keep mask to ``(N, 2p)`` bool."""
        keep = np.asarray(keep, dtype=bool)
        if keep.ndim == 1:
            keep = np.broadcast_to(keep, (n, two_p))
        if keep.shape != (n, two_p):
            raise ValueError(f"keep must be ({n}, {two_p}) or ({two_p},), got {keep.shape}")
        return keep
