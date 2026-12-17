"""Shared, checkpointed training loop for DeepONet and FNO.

One loop serves the any-mask generalists (``deeponet``, ``fno``: a fresh sensor
configuration drawn by :class:`~src.operators.common.MaskSampler` every step) and the
specialist FNO control (``fno_spec``: one fixed sensor set for the whole run), because the two differ only in what ``sampler.sample`` returns
(:meth:`~src.operators.common.MaskSampler.for_specialist` freezes it); everything else
(optimiser, schedule, validation, checkpoint/resume, CSV logging) does not need to know
which mode it is in.

Checkpoint and resume (a killed run must continue rather than restart), the same contract as
``src.decoders.train_utils.train_mlp``: a checkpoint is written to
``models/<method>/<train_hash>/ckpt.pt`` after every validation, holding the model,
optimiser and scheduler state, the step index, best-validation bookkeeping, and the bit
generator state of the **one** RNG that drives every random choice in the loop (which batch
indices, and every draw ``sampler.sample(rng)`` makes, plus the noise/dropout seeds handed to
``sensors.measure``/``sensors.dropout_mask``). Because :class:`MaskSampler` takes that RNG as
an explicit argument rather than owning one internally (see its docstring), restoring this
one RNG's state is sufficient for the resumed run to draw exactly the sequence of sensor
configurations, noise and dropout an uninterrupted run of the same length would have drawn:
nothing about the sampler itself needs to be saved, only the RNG state and the fact that the
sampler is rebuilt identically (same dataset, same POD, same seed derived from ``cfg``) by
whoever calls :func:`train_operator` again, which ``OperatorReconstructor.fit`` already does.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

from src import paths  # noqa: F401  (sets HDF5 env var and sys.path before anything else)

import numpy as np
import torch
from torch import nn

from src.config import RunConfig, derived_seed, train_hash
from src.datasets import FlowDataset, get_split
from src.decoders.train_utils import rel_l2_torch, set_seed
from src.operators.common import MaskSampler, scatter_to_grid, sensors_to_set
from src.sensors import dropout_mask, make_sensor_set, measure

log = logging.getLogger(__name__)


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked MSE, mean over every *valid* scalar entry after broadcasting ``mask``.

    Not ``src.decoders.train_utils.masked_mse``: that helper normalises by
    ``mask.sum()`` on the mask *before* broadcasting, which is correct only when ``mask``
    already has the same shape as ``pred``. Here ``mask`` is ``(1, 1, Ny, Nx)`` and ``pred``
    is ``(B, 2, Ny, Nx)``, so the count of valid scalar entries is ``B * 2 * mask.sum()``,
    not ``mask.sum()``; getting this wrong would silently scale every loss value (and every
    gradient) by ``B * 2``, harmless for Adam's fixed-shape parameters but a correctness trap
    for anyone reusing this function elsewhere, hence the local copy instead of the import.
    """
    diff2 = (pred - target) ** 2 * mask
    denom = mask.expand_as(diff2).sum().clamp_min(1.0)
    return diff2.sum() / denom

GENERALIST_TRAIN_KEYS: tuple[str, ...] = ("dataset", "method", "variant", "train_seed", "n_train")
""": ``deeponet``/``fno`` train once per dataset, reused by every eval cell."""

SPECIALIST_TRAIN_KEYS: tuple[str, ...] = GENERALIST_TRAIN_KEYS + (
    "p",
    "placement",
    "placement_seed",
    "noise_pct",
)
""": ``fno_spec`` adds the fixed sensor set to the trained-artefact key."""


def _is_deeponet(model: nn.Module) -> bool:
    from src.operators.deeponet import DeepONetSet

    return isinstance(model, DeepONetSet)


def _forward(model: nn.Module, ds: FlowDataset, y: np.ndarray, keep: np.ndarray, ss, device: str) -> torch.Tensor:
    """Dispatch the architecture-specific input encoding, return ``(B, 2, Ny, Nx)``."""
    if _is_deeponet(model):
        tokens = sensors_to_set(ds, y, keep, ss).to(device)
        present = tokens[..., 4]
        return model.forward_grid(tokens, present, ds)
    grid = scatter_to_grid(ds, y, keep, ss).to(device)
    return model(grid)


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    best_val: float,
    best_state: dict[str, torch.Tensor] | None,
    rng_state: dict,
    history: list[dict[str, float]],
) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "best_val": best_val,
            "best_state": best_state,
            "rng_state": rng_state,
            "history": history,
        },
        tmp,
    )
    tmp.replace(path)  # atomic-ish: a kill mid-write leaves the previous checkpoint intact


def _validation_configs(
    ds: FlowDataset, sampler: MaskSampler, val_ps: tuple[int, ...]
) -> list[tuple[Any, float, float]]:
    """Fixed ``(SensorSet, noise_pct, dropout_frac)`` triples used for every validation pass.

    "val on 128 val snapshots at fixed p in {8,32,128} QR every 500
    steps". A specialist sampler (``fno_spec``) has exactly one fixed configuration; a
    generalist sampler is checked at every ``p`` in ``val_ps`` that fits the dataset, always
    QR placement, noise-free, so the validation signal is stable across resumes and does not
    itself depend on the RNG the training loop is busy checkpointing.
    """
    if sampler.specialist_config is not None:
        return [sampler.specialist_config]
    configs = []
    for p in val_ps:
        if p > ds.n_valid:
            continue
        ss = make_sensor_set("qr", ds, p, seed=0, pod=sampler.pod)
        configs.append((ss, 0.0, 0.0))
    return configs


def train_operator(
    model: nn.Module,
    ds: FlowDataset,
    sampler: MaskSampler,
    cfg: RunConfig,
    device: str,
) -> Path:
    """Train (or load a cached artefact for) ``model``; returns its ``models/...`` dir.

    Hyperparameters follow (AdamW lr 1e-3 cosine, batch 16, 20k steps on
    Kolmogorov/PIV, 12k on the cylinder, validation every 500 steps, masked MSE) and are
    every one overridable through ``cfg.variant`` (``max_steps``, ``val_every``,
    ``batch_size``, ``lr``, ``lr_min``, ``n_val``, ``val_ps``), the same convention as
    ``src.decoders.train_utils.train_mlp``, used by the tests to keep runs under a minute.
    """
    variant = cfg.variant
    default_steps = 12000 if ds.name.startswith("cyl") else 20000
    max_steps = int(variant.get("max_steps", default_steps))
    val_every = int(variant.get("val_every", 500))
    batch_size = int(variant.get("batch_size", 16))
    lr = float(variant.get("lr", 1e-3))
    lr_min = float(variant.get("lr_min", 1e-6))
    n_val = int(variant.get("n_val", 128))
    val_ps = tuple(int(p) for p in variant.get("val_ps", (8, 32, 128)))

    train_keys = SPECIALIST_TRAIN_KEYS if cfg.method == "fno_spec" else GENERALIST_TRAIN_KEYS
    th = train_hash(cfg, train_keys)
    mdir = paths.model_dir(cfg.method, th, create=True)
    done = mdir / "done"
    model_path = mdir / "model.pt"
    ckpt_path = mdir / "ckpt.pt"
    log_path = mdir / "train_log.csv"

    model.to(device)

    if done.exists():
        state = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        log.info("train_operator: loaded cached artefact %s", mdir)
        return mdir

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=lr_min)

    seed = derived_seed(cfg, "train_operator")
    start_step = 0
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        try:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
        except (RuntimeError, ValueError) as exc:
            # The checkpoint was written by a different architecture. That should not happen
            # in a sweep, because the architecture travels in `variant` and `variant` is part
            # of the train key, but it does happen when a model is constructed directly with
            # different width or depth while reusing the same config, and the raw failure is
            # a wall of shape mismatches that hides the cause. Start fresh and say why.
            log.warning(
                "checkpoint at %s does not match the current architecture (%s); "
                "discarding it and training from scratch",
                ckpt_path,
                str(exc).splitlines()[0][:160],
            )
        else:
            start_step = int(ckpt["step"]) + 1
            best_val = float(ckpt["best_val"])
            best_state = ckpt.get("best_state")
            history = list(ckpt.get("history", []))
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = ckpt["rng_state"]
        log.info("train_operator: resuming %s from step %d", mdir, start_step)
    else:
        set_seed(seed)
        rng = np.random.default_rng(seed)

    x_train = torch.as_tensor(
        np.ascontiguousarray(get_split(ds, "train", n_train=cfg.n_train)), dtype=torch.float32, device=device
    )
    train_snap_idx = ds.splits["train"]
    if cfg.n_train is not None:
        train_snap_idx = train_snap_idx[: cfg.n_train]
    N_train = int(x_train.shape[0])

    x_val_all = get_split(ds, "val")
    n_val_eff = min(n_val, x_val_all.shape[0])
    val_pick = np.linspace(0, x_val_all.shape[0] - 1, n_val_eff).round().astype(np.int64)
    val_pick = np.unique(val_pick)
    x_val_np = np.ascontiguousarray(x_val_all[val_pick])
    x_val = torch.as_tensor(x_val_np, dtype=torch.float32, device=device)
    val_snap_idx = ds.splits["val"][val_pick]

    val_configs = _validation_configs(ds, sampler, val_ps)
    mask_t = torch.as_tensor(ds.mask.astype(np.float32), device=device)[None, None]

    write_header = not log_path.exists()
    csv_file = open(log_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    if write_header:
        writer.writerow(["step", "train_loss", "val_rel_l2", "lr"])

    step = start_step - 1
    try:
        for step in range(start_step, max_steps):
            model.train()
            idx = rng.integers(0, N_train, size=batch_size)
            batch_x = x_train[idx]
            batch_snap_idx = train_snap_idx[idx]

            ss, noise_pct, dropout_frac = sampler.sample(rng)
            noise_seed = int(rng.integers(0, 2**31))
            dropout_seed = int(rng.integers(0, 2**31))
            y = measure(
                ds, batch_x.detach().cpu().numpy(), ss, noise_pct, "gaussian", noise_seed, batch_snap_idx
            )
            keep = dropout_mask(ss.p, dropout_frac, dropout_seed, batch_snap_idx)

            pred = _forward(model, ds, y, keep, ss, device)
            loss = _masked_mse(pred, batch_x, mask_t)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

            is_last = step == max_steps - 1
            if step % val_every == 0 or is_last:
                model.eval()
                with torch.no_grad():
                    val_errs = []
                    for ss_v, noise_v, drop_v in val_configs:
                        y_v = measure(ds, x_val_np, ss_v, noise_v, "gaussian", 0, val_snap_idx)
                        keep_v = dropout_mask(ss_v.p, drop_v, 0, val_snap_idx)
                        pred_v = _forward(model, ds, y_v, keep_v, ss_v, device)
                        val_errs.append(float(rel_l2_torch(pred_v, x_val, mask_t)))
                    val_rel = float(np.mean(val_errs)) if val_errs else float("nan")

                history.append({"step": float(step), "train_loss": float(loss.detach()), "val_rel_l2": val_rel})
                writer.writerow([step, float(loss.detach()), val_rel, scheduler.get_last_lr()[0]])
                csv_file.flush()

                if val_rel < best_val - 1e-6:
                    best_val = val_rel
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

                _save_checkpoint(
                    ckpt_path, model, optimizer, scheduler, step, best_val, best_state,
                    rng.bit_generator.state, history,
                )
    finally:
        csv_file.close()

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"model": model.state_dict()}, model_path)
    done.write_text("ok", encoding="utf-8")
    log.info("train_operator: finished %s, %d steps, best val rel_l2=%.4g", mdir, step + 1, best_val)
    return mdir
