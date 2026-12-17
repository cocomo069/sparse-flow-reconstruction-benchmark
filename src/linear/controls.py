"""The two controls: mean-field prediction and nearest-sensor Voronoi fill.

Both matter for the benchmark's headline point: many published reconstructions barely beat the
mean field at very low sensor counts.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from src.base import BaseReconstructor, Prediction

if TYPE_CHECKING:
    from src.config import RunConfig
    from src.datasets import FlowDataset
    from src.sensors import SensorSet

log = logging.getLogger(__name__)


class MeanField(BaseReconstructor):
    """Predicts the zero fluctuation field. ``rel_l2`` is 1 by construction."""

    TRAIN_KEYS: tuple[str, ...] = ()

    def predict(
        self,
        y: np.ndarray,
        keep: np.ndarray,
        ss: "SensorSet | list[SensorSet]",
        snapshot_idx: np.ndarray,
    ) -> Prediction:
        if self.ds is None:
            raise RuntimeError("MeanField.predict called before fit")
        y = np.asarray(y)
        N = y.shape[0]
        t0 = time.perf_counter()
        mean = np.zeros((N, 2, self.ds.Ny, self.ds.Nx), dtype=np.float32)
        infer_s = (time.perf_counter() - t0) / max(N, 1)
        return Prediction(
            mean=mean,
            samples=None,
            std=None,
            infer_s_per_snap=infer_s,
            infer_device="cpu",
            n_params=0,
            extra={},
        )


class VoronoiFill(BaseReconstructor):
    """Nearest-sensor fill: each valid pixel takes its nearest sensor's (u, v) reading."""

    TRAIN_KEYS: tuple[str, ...] = ()

    def predict(
        self,
        y: np.ndarray,
        keep: np.ndarray,
        ss: "SensorSet | list[SensorSet]",
        snapshot_idx: np.ndarray,
    ) -> Prediction:
        if self.ds is None:
            raise RuntimeError("VoronoiFill.predict called before fit")
        ds = self.ds
        y = np.asarray(y, dtype=np.float64)
        N, two_p = y.shape
        keep = self.broadcast_keep(keep, N, two_p)
        Ny, Nx = ds.Ny, ds.Nx
        valid_pix = ds.valid_pix
        v_iy = valid_pix // Nx
        v_ix = valid_pix % Nx
        valid_coords = np.stack([v_iy, v_ix], axis=1).astype(np.float64)

        is_list = isinstance(ss, list)
        mean = np.zeros((N, 2, Ny, Nx), dtype=np.float32)
        t0 = time.perf_counter()
        for i in range(N):
            ssi = ss[i] if is_list else ss
            p = ssi.p
            active = np.flatnonzero(keep[i, :p])
            if active.size == 0:
                continue
            pix = ssi.pix[active]
            s_iy = pix // Nx
            s_ix = pix % Nx
            coords = np.stack([s_iy, s_ix], axis=1).astype(np.float64)
            tree = cKDTree(coords)
            _, nn = tree.query(valid_coords)
            u_vals = y[i, active]
            v_vals = y[i, p + active]
            mean[i, 0, v_iy, v_ix] = u_vals[nn].astype(np.float32)
            mean[i, 1, v_iy, v_ix] = v_vals[nn].astype(np.float32)
        infer_s = (time.perf_counter() - t0) / max(N, 1)
        return Prediction(
            mean=mean,
            samples=None,
            std=None,
            infer_s_per_snap=infer_s,
            infer_device="cpu",
            n_params=0,
            extra={},
        )
