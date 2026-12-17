"""Gappy POD: ridge least squares on ``Theta = C Psi``, lambda tuned by GCV.

``kappa(Theta) = cond(Theta)`` is reported for every fit, because
it explains most failure cases. Ridge lambda is never hand-picked: it is selected by
generalised cross-validation on freshly noised training snapshots over the grid
``logspace(-8, 2, 41) * ||Theta||_2^2``.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from src.base import BaseReconstructor, Prediction
from src.datasets import flatten, unflatten
from src.linear.pod import get_pod
from src.sensors import measure

if TYPE_CHECKING:
    from src.config import RunConfig
    from src.datasets import FlowDataset
    from src.sensors import SensorSet

log = logging.getLogger(__name__)

GCV_GRID_POINTS: int = 41
GCV_LOG_MIN: float = -8.0
GCV_LOG_MAX: float = 2.0
GCV_MAX_SNAPSHOTS: int = 512


def gcv_lambda(theta: np.ndarray, Y: np.ndarray, grid: np.ndarray) -> tuple[float, np.ndarray]:
    """Generalised cross-validation over a ridge lambda grid.

    Parameters
    ----------
    theta
        ``(n_obs, r)`` design matrix ``Theta = C Psi``.
    Y
        ``(n_obs, m)`` observed readings for ``m`` training snapshots (one column each).
    grid
        ``(len(grid),)`` candidate ridge penalties.

    Returns
    -------
    ``(lambda_best, gcv_curve)``: the grid value minimising the GCV score, and the score at
    every grid point (for diagnostics/plotting).

    Notes
    -----
    Uses the SVD ``Theta = U S V^T`` once; for each ``lambda`` the hat matrix
    ``H(lambda) = U diag(s^2 / (s^2 + lambda)) U^T`` never needs to be formed explicitly:
    writing ``y = U c + y_perp`` (``y_perp`` orthogonal to ``U``),

    ``||y - H(lambda) y||^2 = ||y_perp||^2 + sum_i (c_i * lambda / (s_i^2 + lambda))^2``,

    and the effective degrees of freedom are ``df(lambda) = sum_i s_i^2 / (s_i^2 + lambda)``.
    The classic GCV score is ``mean(rss) / n_obs / (1 - df / n_obs)^2``.
    """
    theta = np.asarray(theta, dtype=np.float64)
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
    if Y.shape[0] != theta.shape[0]:
        Y = Y.T
    n_obs = theta.shape[0]

    U, s, _ = np.linalg.svd(theta, full_matrices=False)
    C = U.T @ Y  # (k, m)
    total_ss = np.sum(Y**2, axis=0)  # (m,)
    c_ss = np.sum(C**2, axis=0)  # (m,)
    perp_ss = np.clip(total_ss - c_ss, 0.0, None)  # (m,)
    s2 = s**2

    grid = np.asarray(grid, dtype=np.float64)
    gcv_curve = np.empty(grid.size, dtype=np.float64)
    for j, lam in enumerate(grid):
        shrink = lam / (s2 + lam)
        resid_c = np.sum((C * shrink[:, None]) ** 2, axis=0)  # (m,)
        rss = perp_ss + resid_c
        df = float(np.sum(s2 / (s2 + lam)))
        denom = (1.0 - df / n_obs) ** 2
        gcv_curve[j] = np.mean(rss) / n_obs / denom if denom > 0 else np.inf

    best = int(np.argmin(gcv_curve))
    return float(grid[best]), gcv_curve


class GappyPOD(BaseReconstructor):
    """Ridge (gappy) POD least-squares reconstructor.

    ``cfg.variant``: ``{'r': 'p' | int, 'lam': 'gcv' | float}``. Dropout is handled by
    deleting the corresponding rows of ``Theta`` and re-solving (cheap: ``Theta`` is at
    most ``(2p, r)``), grouped by unique ``keep`` pattern so a batch of identical patterns
    is solved once.
    """

    TRAIN_KEYS: tuple[str, ...] = ()

    def __init__(self) -> None:
        super().__init__()
        self.pod = None
        self.r: int = 0
        self.theta: np.ndarray | None = None
        self.lam: float = 0.0

    def fit(self, ds: "FlowDataset", cfg: "RunConfig", ss: "SensorSet", device: str) -> None:
        super().fit(ds, cfg, ss, device)
        variant: dict[str, Any] = dict(cfg.variant or {})
        r_spec = variant.get("r", "p")
        r_req = ss.p if r_spec == "p" else int(r_spec)
        pod = get_pod(ds, r_max=max(r_req, 1), n_train=cfg.n_train)
        r = int(min(r_req, pod.r_max))
        self.pod = pod
        self.r = r

        theta = pod.psi[ss.rows, :r]  # (2p, r)
        self.theta = theta
        kappa = float(np.linalg.cond(theta)) if theta.size else float("nan")

        lam_spec = variant.get("lam", "gcv")
        if lam_spec == "gcv":
            train_idx = ds.splits["train"]
            if cfg.n_train is not None:
                train_idx = train_idx[: cfg.n_train]
            n_snaps = min(GCV_MAX_SNAPSHOTS, train_idx.size)
            sel = np.linspace(0, train_idx.size - 1, n_snaps).round().astype(np.int64)
            idx = train_idx[sel]
            x_train = ds.fluct[idx]
            Y = measure(ds, x_train, ss, cfg.noise_pct, cfg.noise_model, cfg.noise_seed, idx).T
            theta_norm2 = float(np.linalg.norm(theta, ord=2) ** 2) if theta.size else 1.0
            theta_norm2 = theta_norm2 if theta_norm2 > 0 else 1.0
            grid = np.logspace(GCV_LOG_MIN, GCV_LOG_MAX, GCV_GRID_POINTS) * theta_norm2
            lam, _curve = gcv_lambda(theta, Y, grid)
        else:
            lam = float(lam_spec)
        self.lam = lam

        self.extra = {"kappa_theta": kappa, "lambda_ridge": lam, "r": r}
        log.info(
            "GappyPOD fit: p=%d r=%d kappa=%.3e lambda=%.3e", ss.p, r, kappa, lam
        )

    def predict(
        self, y: np.ndarray, keep: np.ndarray, ss: "SensorSet", snapshot_idx: np.ndarray
    ) -> Prediction:
        if self.ds is None or self.theta is None:
            raise RuntimeError("GappyPOD.predict called before fit")
        y = np.asarray(y, dtype=np.float64)
        N, two_p = y.shape
        keep = self.broadcast_keep(keep, N, two_p)
        n = self.ds.n
        psi_r = self.pod.psi[:, : self.r]

        t0 = time.perf_counter()
        mean_out = np.zeros((N, n), dtype=np.float64)
        keys, inverse = np.unique(keep, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        for k in range(keys.shape[0]):
            pattern = keys[k]
            group = np.flatnonzero(inverse == k)
            rows_idx = np.flatnonzero(pattern)
            theta_k = self.theta[rows_idx, :]
            U, s, Vt = np.linalg.svd(theta_k, full_matrices=False)
            shrink = s / (s**2 + self.lam)
            Yk = y[np.ix_(group, rows_idx)].T  # (len(rows_idx), len(group))
            coeff = Vt.T @ (shrink[:, None] * (U.T @ Yk))  # (r, len(group))
            mean_out[group, :] = (psi_r @ coeff).T
        infer_s = (time.perf_counter() - t0) / max(N, 1)

        mean = unflatten(mean_out.astype(np.float32), self.ds)
        return Prediction(
            mean=mean,
            samples=None,
            std=None,
            infer_s_per_snap=infer_s,
            infer_device="cpu",
            n_params=0,
            extra=dict(self.extra),
        )
