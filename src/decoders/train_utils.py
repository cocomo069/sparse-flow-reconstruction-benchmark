"""Shared MLP training loop for the decoder family.

``train_mlp`` is the one training loop used by both :class:`~src.decoders.shallow_decoder.
ShallowDecoder` and, indirectly, :class:`~src.decoders.ensemble.DeepEnsemble` (which trains
several independent shallow decoders). It is deliberately generic: it knows nothing about
sensors, POD or the field shape, only that a model maps some input tensor to some target
tensor. The caller supplies:

* ``X_sensor_fn(idx, rng) -> (B, in_dim)`` tensor, called once per mini-batch, so that
  sensor-noise and dropout augmentation are resampled every batch
  rather than fixed for the whole run (the augmentation shallow decoders need);
* ``Y`` -- the fixed training targets, already on ``device``, indexable by the same ``idx``;
* ``val`` -- a fixed ``(X_val, Y_val)`` pair, built once (not resampled) so the early-stopping
  metric does not itself fluctuate from one epoch to the next.

Checkpoint and resume (a killed run must continue rather than restart). ``train_mlp`` writes a checkpoint to
``<log_path.parent>/ckpt.pt`` after every epoch: model state, optimiser state, scheduler
state, epoch index, best-validation bookkeeping and the NumPy RNG state that drives batch
order and augmentation. If that file exists when ``train_mlp`` is called again with the same
``log_path``, training resumes from the recorded epoch instead of restarting, and the
resulting weights match an uninterrupted run of the same total length to tight tolerance
(the RNG state is restored exactly; only the CPU/BLAS summation order can differ, which is
below the tolerance used by the tests).

Determinism: the only source of randomness is a NumPy
``default_rng`` seeded from ``src.config.derived_seed(cfg, "train_mlp")``, so retraining the
same ``RunConfig`` reproduces the same batch order and the same augmentation draws. The
seed is derived from ``cfg`` with pure execution-control knobs (``max_epochs``,
``patience``, ``batch_size``, ``lr``, ``lr_min``, ``weight_decay``) stripped out of
``variant`` first: those knobs govern how long/fast training runs, not what it trains
towards, and a resumed run legitimately asks for a larger ``max_epochs`` than the
interrupted run did without that changing the identity of the training trajectory.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Callable

from src import paths  # noqa: F401  (sets HDF5 env var and sys.path before anything else)

import numpy as np
import torch
from torch import nn

from src.config import RunConfig, derived_seed

log = logging.getLogger(__name__)

XSensorFn = Callable[[torch.Tensor, np.random.Generator], torch.Tensor]

_SEED_IGNORE_VARIANT_KEYS: frozenset[str] = frozenset(
    {"max_epochs", "patience", "batch_size", "lr", "lr_min", "weight_decay"}
)


def _seed_key_cfg(cfg: RunConfig) -> RunConfig:
    """``cfg`` with execution-control ``variant`` knobs stripped, see the module docstring."""
    trimmed = {k: v for k, v in cfg.variant.items() if k not in _SEED_IGNORE_VARIANT_KEYS}
    return cfg.replace(variant=trimmed)


def set_seed(seed: int) -> None:
    """Seed every RNG this process touches."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean squared error, optionally restricted to ``mask``: masked MSE)."""
    if mask is None:
        return torch.mean((pred - target) ** 2)
    diff2 = (pred - target) ** 2 * mask
    denom = mask.sum().clamp_min(1.0)
    return diff2.sum() / denom


def rel_l2_torch(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, eps: float = 1e-12
) -> torch.Tensor:
    """Per-sample relative L2 error.5's ``rel_l2``), averaged over the batch."""
    if mask is not None:
        pred = pred * mask
        target = target * mask
    dims = tuple(range(1, pred.ndim))
    num = torch.sqrt(torch.sum((pred - target) ** 2, dim=dims))
    den = torch.sqrt(torch.sum(target**2, dim=dims)).clamp_min(eps)
    return (num / den).mean()


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_val: float,
    patience_ct: int,
    best_state: dict[str, torch.Tensor] | None,
    rng_state: dict,
    history: list[dict[str, float]],
) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_val": best_val,
            "patience_ct": patience_ct,
            "best_state": best_state,
            "rng_state": rng_state,
            "history": history,
        },
        tmp,
    )
    # Atomic on the same filesystem: a kill mid-write leaves the previous, still-valid ckpt.
    # On Windows the rename can transiently fail with PermissionError while an antivirus
    # scanner still holds the just-written file open; a few short retries clear that up
    # without weakening the atomicity guarantee (plain torch.save(path) directly would not
    # be atomic and could leave a truncated checkpoint if the process dies mid-write).
    import time as _time

    last_exc: OSError | None = None
    for attempt in range(5):
        try:
            tmp.replace(path)
            return
        except OSError as exc:  # pragma: no cover - Windows-specific transient lock
            last_exc = exc
            _time.sleep(0.05 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def train_mlp(
    model: nn.Module,
    X_sensor_fn: XSensorFn,
    Y: torch.Tensor,
    val: tuple[torch.Tensor, torch.Tensor],
    cfg: RunConfig,
    device: str,
    log_path: Path,
) -> dict[str, Any]:
    """Train ``model`` with AdamW, cosine LR decay, early stopping and checkpoint/resume.

    Hyperparameters follow exactly (AdamW lr 1e-3 cosine to 1e-5, weight
    decay 1e-4, batch 64, up to 400 epochs, early stop on val rel_l2 with patience 50), and
    every one of them can be overridden through ``cfg.variant`` (used by the tests to keep
    runs under a minute; production sweeps should leave them at these defaults).

    Parameters
    ----------
    model
        Any module mapping ``(B, in_dim) -> (B, out_dim)``.
    X_sensor_fn
        ``(idx, rng) -> (B, in_dim)`` input tensor for the mini-batch ``idx`` into ``Y``,
        called fresh every batch so noise/dropout augmentation is resampled every batch.
    Y
        ``(N_train, out_dim)`` training targets, already on ``device``.
    val
        ``(X_val, Y_val)`` fixed validation tensors, already on ``device``.
    log_path
        CSV loss log. The checkpoint lives alongside it, at
        ``log_path.parent / "ckpt.pt"``.

    Returns
    -------
    dict with ``best_val``, ``epochs_run``, ``stopped_early`` and the epoch-by-epoch
    ``history``.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = log_path.parent / "ckpt.pt"

    variant = cfg.variant
    lr = float(variant.get("lr", 1e-3))
    lr_min = float(variant.get("lr_min", 1e-5))
    weight_decay = float(variant.get("weight_decay", 1e-4))
    batch_size = int(variant.get("batch_size", 64))
    max_epochs = int(variant.get("max_epochs", 400))
    patience = int(variant.get("patience", 50))

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr_min)

    n_train = int(Y.shape[0])
    start_epoch = 0
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience_ct = 0
    history: list[dict[str, float]] = []

    seed = derived_seed(_seed_key_cfg(cfg), "train_mlp")

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt["best_val"])
        patience_ct = int(ckpt["patience_ct"])
        best_state = ckpt.get("best_state")
        history = list(ckpt.get("history", []))
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = ckpt["rng_state"]
        log.info("resuming %s from epoch %d", log_path.parent.name, start_epoch)
    else:
        set_seed(seed)
        rng = np.random.default_rng(seed)

    X_val, Y_val = val

    write_header = not log_path.exists()
    csv_file = open(log_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    if write_header:
        writer.writerow(["epoch", "train_loss", "val_rel_l2", "lr"])

    epoch = start_epoch - 1
    stopped_early = False
    try:
        for epoch in range(start_epoch, max_epochs):
            model.train()
            perm = rng.permutation(n_train)
            epoch_loss = 0.0
            for s in range(0, n_train, batch_size):
                idx = perm[s : s + batch_size]
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
                y_batch = Y[idx_t]
                x_batch = X_sensor_fn(idx_t, rng)
                pred = model(x_batch)
                loss = masked_mse(pred, y_batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach()) * idx_t.shape[0]
            scheduler.step()
            epoch_loss /= n_train

            model.eval()
            with torch.no_grad():
                pred_val = model(X_val)
                val_rel = float(rel_l2_torch(pred_val, Y_val))

            history.append({"epoch": float(epoch), "train_loss": epoch_loss, "val_rel_l2": val_rel})
            writer.writerow([epoch, epoch_loss, val_rel, scheduler.get_last_lr()[0]])
            csv_file.flush()

            if val_rel < best_val - 1e-6:
                best_val = val_rel
                patience_ct = 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                patience_ct += 1

            _save_checkpoint(
                ckpt_path, model, optimizer, scheduler, epoch, best_val, patience_ct, best_state,
                rng.bit_generator.state, history,
            )

            if patience_ct >= patience:
                stopped_early = True
                break
    finally:
        csv_file.close()

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "best_val": best_val,
        "epochs_run": epoch + 1,
        "stopped_early": stopped_early,
        "history": history,
    }
