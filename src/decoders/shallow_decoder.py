"""Shallow decoder: sensors straight to field, Erichson et al. style.

Binding pieces:

* :class:`ShallowDecoderNet` -- ``Linear(4p, 64) -> LayerNorm -> ReLU -> Linear(64, 128) ->
  ReLU -> Linear(128, n_out)``. The input is ``[y * keep, keep]``, shape ``(B, 4p)``: the
  first ``2p`` entries are the readings with dropped sensors zeroed, the next ``2p`` are the
  keep mask cast to float, so a dropped sensor is distinguishable from a sensor that
  genuinely read zero, and test requirement "dropout ... degrades
  gracefully rather than producing garbage").
* :class:`ShallowDecoder` -- the ``Reconstructor``. ``variant['kind']`` selects
  ``'field'`` (``n_out = n``, the whole flattened field) or ``'pod_head'`` (``n_out =
  r_head``, POD coefficients, reconstructed as ``field = Psi[:, :r_head] @ coeffs``, which
  caps parameter count when ``n`` is large).

Dependency note: nothing here imports ``src/sensors.py``. A ``SensorSet`` is
used purely structurally, through the four attributes of the sensor-set dataclass, which
guarantees: ``pix`` (p,), ``rows`` (2p,), ``p`` (int), ``iy``/``ix`` (p,). Any object with
those attributes (the real ``SensorSet``, or the lightweight stand-in built by
``tests/test_decoders.py``) works with this module unchanged.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src import paths  # noqa: F401  (sets HDF5 env var and sys.path before anything else)

import numpy as np
import torch
from torch import nn

from src.base import BaseReconstructor, Prediction
from src.config import RunConfig, derived_seed, train_hash
from src.datasets import FlowDataset, flatten, get_split
from src.decoders.train_utils import train_mlp

if TYPE_CHECKING:  # pragma: no cover - sensors.py may not exist yet, see module docstring
    from src.sensors import SensorSet

log = logging.getLogger(__name__)

TRAIN_KEYS: tuple[str, ...] = (
    "dataset",
    "p",
    "placement",
    "placement_seed",
    "noise_pct",
    "dropout_pct",
    "train_seed",
    "n_train",
    "variant",
)
""": "sd trains once per (dataset, p, placement, placement_seed, noise_pct,
dropout_pct, train_seed, n_train, variant)"."""


# ------------------------------------------------------------------------------------------
# The network
# ------------------------------------------------------------------------------------------


class ShallowDecoderNet(nn.Module):
    """``Linear(4p,64) -> LayerNorm -> ReLU -> Linear(64,128) -> ReLU -> Linear(128,n_out)``.

    ``n_out`` is either ``n`` (flattened field, ``variant='field'``) or ``r_head`` (POD
    coefficients, ``variant='pod_head'``); the caller decides which and reshapes/reconstructs
    accordingly, this module only ever returns a flat ``(B, n_out)`` tensor.
    """

    def __init__(self, p: int, n_out: int, hidden: tuple[int, int] = (64, 128)) -> None:
        super().__init__()
        if p <= 0 or n_out <= 0:
            raise ValueError(f"p and n_out must be positive, got p={p}, n_out={n_out}")
        h1, h2 = hidden
        self.p = p
        self.n_out = n_out
        self.net = nn.Sequential(
            nn.Linear(4 * p, h1),
            nn.LayerNorm(h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != 4 * self.p:
            raise ValueError(f"expected input width {4 * self.p}, got {x.shape[-1]}")
        return self.net(x)


# ------------------------------------------------------------------------------------------
# Sensor-reading helpers; no dependency on sensors.py, see docstring)
# ------------------------------------------------------------------------------------------


def clean_readings(ds: FlowDataset, x: np.ndarray, ss: "SensorSet") -> np.ndarray:
    """``x_flat[..., rows]``: noiseless sensor readings, shape ``(N, 2p)``."""
    flat = flatten(np.asarray(x))
    return np.ascontiguousarray(flat[..., ss.rows])


def sigma_vector(ds: FlowDataset, ss: "SensorSet", noise_pct: float) -> np.ndarray:
    """Per-reading Gaussian noise std, normalised units, shape ``(2p,)``.

    ``sigma_i = (pct/100) * local_rms[c, iy, ix] / scale[c]``, first ``p`` entries the ``u``
    component, next ``p`` the ``v`` component, matching the reading order of ``ss.rows``.
    """
    p = int(ss.p)
    iy = np.asarray(ss.iy)
    ix = np.asarray(ss.ix)
    sigma = np.empty(2 * p, dtype=np.float32)
    frac = float(noise_pct) / 100.0
    sigma[:p] = frac * ds.local_rms[0, iy, ix] / ds.scale[0]
    sigma[p:] = frac * ds.local_rms[1, iy, ix] / ds.scale[1]
    return sigma


def build_keep_batch(p: int, dropout_pct: float, batch: int, rng: np.random.Generator) -> np.ndarray:
    """Per-sample dropout augmentation: ``U(0, dropout_pct)`` sensors.

    Each of the ``batch`` samples independently draws a fraction ``f ~ U(0, dropout_pct/100)``
    and drops ``round(f * p)`` sensors (both components), so the network sees every dropout
    level between 0 and the configured maximum during training, not just the one evaluated
    at test time. Returns a ``(batch, 2p)`` float32 array of 1.0 (kept) / 0.0 (dropped).
    """
    keep = np.ones((batch, 2 * p), dtype=np.float32)
    if dropout_pct <= 0:
        return keep
    max_frac = float(dropout_pct) / 100.0
    fracs = rng.uniform(0.0, max_frac, size=batch)
    for i in range(batch):
        k = int(round(fracs[i] * p))
        if k <= 0:
            continue
        drop = rng.choice(p, size=k, replace=False)
        keep[i, drop] = 0.0
        keep[i, drop + p] = 0.0
    return keep


def make_input(y: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """``[y * keep, keep]``, shape ``(N, 4p)``.8's binding input layout)."""
    y = np.asarray(y, dtype=np.float32)
    keep = np.asarray(keep, dtype=np.float32)
    return np.concatenate([y * keep, keep], axis=-1)


def pod_basis_from_train(
    ds: FlowDataset, cfg: RunConfig, r_max: int
) -> np.ndarray:
    """POD spatial modes from the training block only.

    Self-contained economy SVD (method of snapshots is unnecessary at the sizes this
    variant is meant to be tested at; ``src.linear.pod`` is not imported here, see the module docstring). Returns ``psi`` of shape ``(n, r_max)``,
    float64, orthonormal columns, with the mean already removed (``fluct`` is already a
    fluctuation field, matching the properties documented for
    ``src.linear.pod.POD.psi``.
    """
    x_train = get_split(ds, "train", n_train=cfg.n_train)
    X = flatten(x_train).astype(np.float64)  # (m, n)
    r_max = min(r_max, X.shape[0], X.shape[1])
    # X = U S Vt; spatial modes are the right singular vectors (columns of V = Vt.T).
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return np.ascontiguousarray(vt[:r_max].T)  # (n, r_max)


# ------------------------------------------------------------------------------------------
# The Reconstructor
# ------------------------------------------------------------------------------------------


class ShallowDecoder(BaseReconstructor):
    """Erichson et al. shallow decoder, trained per sensor set.

    ``cfg.variant`` keys:

    * ``kind``: ``'field'`` (default) or ``'pod_head'``.
    * ``r_head``: POD rank for the ``'pod_head'`` variant (default 32).
    * ``hidden``: ``[h1, h2]`` hidden widths (default ``[64, 128]``).
    * training hyperparameters (``lr``, ``lr_min``, ``weight_decay``, ``batch_size``,
      ``max_epochs``, ``patience``): defaults, overridable for fast tests.

    A fitted instance always predicts a field with masked pixels exactly zero, even before
    training has converged there, by multiplying the reconstructed field by ``ds.mask``
    (test requirement: "output masked pixels are exactly 0").
    """

    TRAIN_KEYS: tuple[str, ...] = TRAIN_KEYS

    def __init__(self) -> None:
        super().__init__()
        self.net: ShallowDecoderNet | None = None
        self.psi: np.ndarray | None = None
        self.r_head: int | None = None
        self.model_dir: Path | None = None

    # -- fit ------------------------------------------------------------------------------

    def fit(
        self,
        ds: FlowDataset,
        cfg: RunConfig,
        ss: "SensorSet | None",
        device: str,
    ) -> None:
        if ss is None:
            raise ValueError("ShallowDecoder needs a SensorSet (it is a per-sensor-set method)")
        self.ds, self.cfg, self.ss, self.device = ds, cfg, ss, device
        if device == "cpu":
            torch.set_num_threads(3)

        variant = cfg.variant
        kind = str(variant.get("kind", "field"))
        hidden = tuple(int(h) for h in variant.get("hidden", (64, 128)))
        p = int(ss.p)

        if kind == "pod_head":
            r_head = int(variant.get("r_head", 32))
            n_out = r_head
        elif kind == "field":
            r_head = None
            n_out = ds.n
        else:
            raise ValueError(f"unknown ShallowDecoder variant kind {kind!r}")

        net = ShallowDecoderNet(p=p, n_out=n_out, hidden=hidden)

        th = train_hash(cfg, self.TRAIN_KEYS)
        mdir = paths.model_dir("sd", th, create=True)
        self.model_dir = mdir
        done = mdir / "done"
        model_path = mdir / "model.pt"

        if done.exists():
            state = torch.load(model_path, map_location=device, weights_only=False)
            net.load_state_dict(state["model"])
            log.info("ShallowDecoder: loaded cached artefact %s", mdir)
        else:
            psi_for_training = (
                pod_basis_from_train(ds, cfg, r_head) if kind == "pod_head" else None
            )
            self._train(net, ds, cfg, ss, device, mdir, kind, psi_for_training, r_head)
            torch.save({"model": net.state_dict()}, model_path)
            done.write_text("ok", encoding="utf-8")

        if kind == "pod_head":
            # Rebuilding psi from the (deterministic) train split is cheap and means a
            # cached model does not need psi persisted separately.
            self.psi = pod_basis_from_train(ds, cfg, r_head)
        else:
            self.psi = None
        self.r_head = r_head
        self.net = net.to(device).eval()
        self.n_params = sum(t.numel() for t in net.parameters())
        self.extra = {"variant_kind": kind, "r_head": r_head if r_head is not None else -1}

    def _train(
        self,
        net: ShallowDecoderNet,
        ds: FlowDataset,
        cfg: RunConfig,
        ss: "SensorSet",
        device: str,
        mdir: Path,
        kind: str,
        psi: np.ndarray | None,
        r_head: int | None,
    ) -> None:
        p = int(ss.p)
        x_train = get_split(ds, "train", n_train=cfg.n_train)
        x_val = get_split(ds, "val")

        y_train_clean = clean_readings(ds, x_train, ss)  # (Ntr, 2p)
        y_val_clean = clean_readings(ds, x_val, ss)

        if kind == "pod_head":
            assert psi is not None and r_head is not None
            targets_train = flatten(x_train).astype(np.float64) @ psi[:, :r_head]
            targets_val = flatten(x_val).astype(np.float64) @ psi[:, :r_head]
        else:
            targets_train = flatten(x_train)
            targets_val = flatten(x_val)

        Y_train = torch.as_tensor(np.ascontiguousarray(targets_train), dtype=torch.float32, device=device)
        Y_val = torch.as_tensor(np.ascontiguousarray(targets_val), dtype=torch.float32, device=device)

        y_train_clean_t = torch.as_tensor(y_train_clean, dtype=torch.float32, device=device)
        sigma = sigma_vector(ds, ss, cfg.noise_pct)
        sigma_t = torch.as_tensor(sigma, dtype=torch.float32, device=device)
        dropout_pct = float(cfg.dropout_pct)

        def x_sensor_fn(idx: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
            batch = int(idx.shape[0])
            y_clean = y_train_clean_t[idx]
            noise_np = rng.standard_normal((batch, 2 * p)).astype(np.float32)
            noise = torch.as_tensor(noise_np, device=device) * sigma_t
            y_noisy = y_clean + noise
            keep_np = build_keep_batch(p, dropout_pct, batch, rng)
            keep_t = torch.as_tensor(keep_np, dtype=torch.float32, device=device)
            return torch.cat([y_noisy * keep_t, keep_t], dim=-1)

        # Fixed validation input: one deterministic noise/dropout draw, matching the eval
        # noise level so early stopping tracks the regime the model will actually be judged
        # on, but never resampled (a stable early-stopping signal).
        val_seed = derived_seed(cfg, "sd_val_noise")
        val_rng = np.random.default_rng(val_seed)
        val_noise = val_rng.standard_normal((y_val_clean.shape[0], 2 * p)).astype(np.float32) * sigma
        val_keep = build_keep_batch(p, dropout_pct, y_val_clean.shape[0], val_rng)
        X_val = torch.as_tensor(
            make_input(y_val_clean + val_noise, val_keep), dtype=torch.float32, device=device
        )

        log_path = mdir / "train_log.csv"
        result = train_mlp(net, x_sensor_fn, Y_train, (X_val, Y_val), cfg, device, log_path)
        log.info(
            "ShallowDecoder trained: %d epochs, best val rel_l2=%.4g, stopped_early=%s",
            result["epochs_run"], result["best_val"], result["stopped_early"],
        )

    # -- predict --------------------------------------------------------------------------

    def predict(
        self,
        y: np.ndarray,
        keep: np.ndarray,
        ss: "SensorSet | list[SensorSet]",
        snapshot_idx: np.ndarray,
    ) -> Prediction:
        if self.net is None or self.ds is None:
            raise RuntimeError("ShallowDecoder.predict called before fit")
        y = np.asarray(y, dtype=np.float32)
        n = y.shape[0]
        p = int(y.shape[1] // 2)
        keep_full = self.broadcast_keep(keep, n, 2 * p)
        x_in = make_input(y, keep_full)
        x_t = torch.as_tensor(x_in, dtype=torch.float32, device=self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.net(x_t).cpu().numpy()
        elapsed = time.perf_counter() - t0
        infer_s = elapsed / max(n, 1)

        if self.psi is not None:
            field_flat = out.astype(np.float64) @ self.psi[:, : self.r_head].T
        else:
            field_flat = out.astype(np.float64)

        field = field_flat.reshape(n, 2, self.ds.Ny, self.ds.Nx).astype(np.float32)
        field = field * self.ds.mask[None, None, :, :]

        return Prediction(
            mean=field,
            samples=None,
            std=None,
            infer_s_per_snap=infer_s,
            infer_device=self.device,
            n_params=self.n_params,
            extra=dict(self.extra),
        )
