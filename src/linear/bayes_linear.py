"""Analytic Bayesian linear (Gaussian) posterior estimator.

The prior variance of
POD coefficient ``i`` is ``Lambda_ii = sigma_i^2 / n_train`` (the empirical variance of that
coefficient across training snapshots), not the bare singular value squared; omitting ``1 / n_train`` would make the prior wrong by orders of magnitude. The
observation noise covariance also folds in the rank-``r`` truncation residual variance,
``R_ii = sigma_meas,i^2 + sigma_trunc,i^2``, so the noise-0 case stays well posed even
though the estimator only sees a finite-rank slice of the true field.

The Kalman form is used throughout instead of inverting ``Lambda`` directly, since
``Lambda`` becomes near singular as the sensor count or the truncation rank grows.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.linalg

from src.base import BaseReconstructor, Prediction
from src.datasets import flatten, unflatten
from src.linear.pod import get_pod

if TYPE_CHECKING:
    from src.config import RunConfig
    from src.datasets import FlowDataset
    from src.sensors import SensorSet

log = logging.getLogger(__name__)

DEFAULT_R: int = 256


def _solve_S(theta: np.ndarray, Lam: np.ndarray, R: np.ndarray) -> np.ndarray:
    """``Z = S^{-1} Theta`` where ``S = Theta diag(Lam) Theta^T + diag(R)``.

    Kalman form: avoids ever inverting ``Lambda`` (which is the
    quantity that goes near singular), inverting only the ``(n_obs, n_obs)`` observation
    covariance ``S`` instead.
    """
    S = (theta * Lam[None, :]) @ theta.T
    S[np.diag_indices_from(S)] += R
    try:
        c, lower = scipy.linalg.cho_factor(S, lower=True)
        Z = scipy.linalg.cho_solve((c, lower), theta)
    except np.linalg.LinAlgError:
        Z = np.linalg.solve(S, theta)
    return Z


def _posterior_std_field(psi_r: np.ndarray, Sigma_post: np.ndarray) -> np.ndarray:
    """``sqrt(diag(Psi Sigma_post Psi^T))`` via ``Psi @ chol(Sigma_post)`` row norms.

    Costs ``O(n * r^2)`` instead of forming the ``n x n`` field covariance .
    """
    r = Sigma_post.shape[0]
    sym = 0.5 * (Sigma_post + Sigma_post.T)
    jitter = 1e-12 * max(float(np.trace(sym)), 1.0) / max(r, 1)
    try:
        L = np.linalg.cholesky(sym + jitter * np.eye(r))
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(sym)
        w = np.clip(w, 0.0, None)
        L = V * np.sqrt(w)[None, :]
    PsiL = psi_r @ L  # (n, r)
    return np.sqrt(np.sum(PsiL**2, axis=1))


def posterior_mean_cov(
    theta: np.ndarray, Lam: np.ndarray, R: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian posterior of ``a`` given prior ``a ~ N(0, diag(Lam))`` and likelihood
    ``y ~ N(Theta a, diag(R))``, in Kalman form.

    Parameters
    ----------
    theta
        ``(n_obs, r)``.
    Lam
        ``(r,)`` prior variances.
    R
        ``(n_obs,)`` observation noise variances.
    y
        ``(n_obs,)`` or ``(N, n_obs)`` readings.

    Returns
    -------
    ``(mu, Sigma_post)``: posterior mean(s), shape ``(r,)`` or ``(N, r)`` matching ``y``'s
    batch dimension, and the ``(r, r)`` posterior covariance (independent of ``y``).
    """
    theta = np.asarray(theta, dtype=np.float64)
    Lam = np.asarray(Lam, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    single = y_arr.ndim == 1
    Y = np.atleast_2d(y_arr)  # (N, n_obs)

    Z = _solve_S(theta, Lam, R)  # (n_obs, r)
    KT = Z.T @ theta  # (r, r)
    Sigma_post = np.diag(Lam) - (Lam[:, None] * KT) * Lam[None, :]
    Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)

    mu = (Y @ Z) * Lam[None, :]  # (N, r)
    if single:
        mu = mu[0]
    return mu, Sigma_post


class BayesLinear(BaseReconstructor):
    """Analytic Gaussian posterior estimator.

    ``cfg.variant``: ``{'r': int}``, default 256, clipped to ``min(r, n_train - 1)``.
    """

    TRAIN_KEYS: tuple[str, ...] = ()

    def __init__(self) -> None:
        super().__init__()
        self.pod = None
        self.r: int = 0
        self.theta: np.ndarray | None = None
        self.Lam: np.ndarray | None = None
        self.R: np.ndarray | None = None
        self._Z_full: np.ndarray | None = None
        self._std_full: np.ndarray | None = None

    def fit(self, ds: "FlowDataset", cfg: "RunConfig", ss: "SensorSet", device: str) -> None:
        super().fit(ds, cfg, ss, device)
        variant: dict[str, Any] = dict(cfg.variant or {})
        r_req = int(variant.get("r", DEFAULT_R))
        n_train_split = ds.splits["train"].size if cfg.n_train is None else int(cfg.n_train)
        r_cap = max(min(r_req, n_train_split - 1), 1)

        pod = get_pod(ds, r_max=max(r_cap, 1), n_train=cfg.n_train)
        r = int(min(r_cap, pod.r_max))
        self.pod = pod
        self.r = r

        theta = pod.psi[ss.rows, :r]  # (2p, r)
        self.theta = theta

        # Prior variance: empirical variance of coefficient i over the n_train snapshots
        # correction: sigma_i^2 / n_train, not the bare sigma_i^2).
        Lam = (pod.sigma[:r] ** 2) / float(pod.n_train)

        # Observation noise: measurement variance + rank-r truncation residual variance,
        # so R stays strictly positive even when noise_pct == 0.
        two_p = ss.rows.size
        Npix = ds.Npix
        comp = (ss.rows >= Npix).astype(np.int64)
        pix = ss.rows % Npix
        iy = pix // ds.Nx
        ix = pix % ds.Nx
        local_rms_rows = ds.local_rms[comp, iy, ix]
        scale_rows = ds.scale[comp]
        sigma_meas2 = ((float(cfg.noise_pct) / 100.0) * local_rms_rows / scale_rows) ** 2

        train_idx = ds.splits["train"]
        if cfg.n_train is not None:
            train_idx = train_idx[: cfg.n_train]
        Xtr = flatten(ds.fluct[train_idx]).astype(np.float64)  # (m, n)
        a_tr = Xtr @ pod.psi[:, :r]  # (m, r)
        recon_rows = a_tr @ theta.T  # (m, 2p)
        resid = Xtr[:, ss.rows] - recon_rows
        sigma_trunc2 = (
            resid.var(axis=0, ddof=1) if Xtr.shape[0] > 1 else np.zeros(two_p)
        )

        R = sigma_meas2 + sigma_trunc2
        floor = 1e-12 * max(float(np.max(R)), 1.0)
        R = np.maximum(R, floor)
        self.Lam = Lam
        self.R = R

        Z = _solve_S(theta, Lam, R)
        KT = Z.T @ theta
        Sigma_post = np.diag(Lam) - (Lam[:, None] * KT) * Lam[None, :]
        self._Z_full = Z
        self._std_full = _posterior_std_field(pod.psi[:, :r], Sigma_post)

        self.extra = {"r": r}
        log.info("BayesLinear fit: p=%d r=%d n_train=%d", ss.p, r, pod.n_train)

    def predict(
        self, y: np.ndarray, keep: np.ndarray, ss: "SensorSet", snapshot_idx: np.ndarray
    ) -> Prediction:
        if self.ds is None or self.theta is None:
            raise RuntimeError("BayesLinear.predict called before fit")
        y = np.asarray(y, dtype=np.float64)
        N, two_p = y.shape
        keep = self.broadcast_keep(keep, N, two_p)
        n = self.ds.n
        r = self.r
        psi_r = self.pod.psi[:, :r]
        full_pattern = np.ones(two_p, dtype=bool)

        t0 = time.perf_counter()
        mean_out = np.zeros((N, n), dtype=np.float64)
        std_groups: list[tuple[np.ndarray, np.ndarray]] = []
        keys, inverse = np.unique(keep, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        for k in range(keys.shape[0]):
            pattern = keys[k]
            group = np.flatnonzero(inverse == k)
            if np.array_equal(pattern, full_pattern):
                Z = self._Z_full
                std = self._std_full
            else:
                rows_idx = np.flatnonzero(pattern)
                theta_sub = self.theta[rows_idx, :]
                R_sub = self.R[rows_idx]
                Z_sub = _solve_S(theta_sub, self.Lam, R_sub)
                KT = Z_sub.T @ theta_sub
                Sigma_post = np.diag(self.Lam) - (self.Lam[:, None] * KT) * self.Lam[None, :]
                Z = np.zeros((two_p, r), dtype=np.float64)
                Z[rows_idx, :] = Z_sub
                std = _posterior_std_field(psi_r, Sigma_post)
            y_group = y[group]  # (g, two_p); dropped entries are already zero
            mu = (y_group @ Z) * self.Lam[None, :]  # (g, r)
            mean_out[group, :] = mu @ psi_r.T
            std_groups.append((group, std))
        infer_s = (time.perf_counter() - t0) / max(N, 1)

        mean = unflatten(mean_out.astype(np.float32), self.ds)
        if len(std_groups) == 1:
            std_out = unflatten(std_groups[0][1].astype(np.float32)[None, :], self.ds)
        else:
            std_flat = np.zeros((N, n), dtype=np.float32)
            for group, std in std_groups:
                std_flat[group, :] = std.astype(np.float32)[None, :]
            std_out = unflatten(std_flat, self.ds)

        return Prediction(
            mean=mean,
            samples=None,
            std=std_out,
            infer_s_per_snap=infer_s,
            infer_device="cpu",
            n_params=0,
            extra=dict(self.extra),
        )
