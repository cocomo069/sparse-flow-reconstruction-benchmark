"""Ten-member deep ensemble of shallow decoders.

Each member is an independent :class:`~src.decoders.shallow_decoder.ShallowDecoder`,
differing only by its training seed (``train_seed = base_seed * 100 + m``), so each trains and caches under its own
``models/sd/<train_hash>/`` (identical hyperparameters but a different ``train_seed`` is a
different trained artefact). The ensemble itself has no separate weights; it is entirely defined by its
members plus ``cfg.variant['M']``.

Uncertainty: CRPS, PICP and reliability are computed downstream (by
``src.metrics``) from the ``samples`` and ``std`` this
class returns; the Gaussian fit used for PICP/reliability is ``N(mean, std)`` with ``std``
the per-pixel sample standard deviation across members (``ddof=1``: "the
Gaussian fit N(mean, std) of the members").
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from src import paths  # noqa: F401  (sets HDF5 env var and sys.path before anything else)

import numpy as np

from src.base import BaseReconstructor, Prediction
from src.config import RunConfig
from src.datasets import FlowDataset
from src.decoders.shallow_decoder import ShallowDecoder, TRAIN_KEYS

if TYPE_CHECKING:  # pragma: no cover - sensors.py may not exist yet
    from src.sensors import SensorSet

log = logging.getLogger(__name__)


class DeepEnsemble(BaseReconstructor):
    """``M`` independent shallow decoders (default ``M = 10``, ``cfg.variant['M']``).

    ``predict`` returns a :class:`~src.base.Prediction` with ``mean`` the member average,
    ``std`` the per-pixel sample standard deviation (``ddof=1``) and ``samples`` the full
    ``(M, N, 2, Ny, Nx)`` stack, so it can be scored by CRPS, PICP and reliability alongside
    the diffusion ensemble and the Bayesian posterior.
    """

    TRAIN_KEYS: tuple[str, ...] = TRAIN_KEYS

    def __init__(self) -> None:
        super().__init__()
        self.members: list[ShallowDecoder] = []

    def fit(
        self,
        ds: FlowDataset,
        cfg: RunConfig,
        ss: "SensorSet | None",
        device: str,
    ) -> None:
        if ss is None:
            raise ValueError("DeepEnsemble needs a SensorSet (it is a per-sensor-set method)")
        self.ds, self.cfg, self.ss, self.device = ds, cfg, ss, device
        m_count = int(cfg.variant.get("M", 10))
        base_seed = int(cfg.train_seed)

        members: list[ShallowDecoder] = []
        for m in range(m_count):
            member_cfg = cfg.replace(train_seed=base_seed * 100 + m)
            dec = ShallowDecoder()
            dec.fit(ds, member_cfg, ss, device)
            members.append(dec)

        self.members = members
        self.n_params = sum(dec.n_params for dec in members)
        self.extra = {"ens_size": m_count}

    def predict(
        self,
        y: np.ndarray,
        keep: np.ndarray,
        ss: "SensorSet | list[SensorSet]",
        snapshot_idx: np.ndarray,
    ) -> Prediction:
        if not self.members:
            raise RuntimeError("DeepEnsemble.predict called before fit")

        t0 = time.perf_counter()
        member_preds = [dec.predict(y, keep, ss, snapshot_idx) for dec in self.members]
        elapsed = time.perf_counter() - t0

        samples = np.stack([p.mean for p in member_preds], axis=0)  # (M, N, 2, Ny, Nx)
        mean = samples.mean(axis=0)
        std = samples.std(axis=0, ddof=1) if samples.shape[0] > 1 else np.zeros_like(mean)

        n = mean.shape[0]
        infer_s = elapsed / max(n, 1)

        extra = dict(self.extra)
        extra["ens_size"] = len(self.members)

        return Prediction(
            mean=mean.astype(np.float32),
            samples=samples.astype(np.float32),
            std=std.astype(np.float32),
            infer_s_per_snap=infer_s,
            infer_device=self.device,
            n_params=self.n_params,
            extra=extra,
        )
