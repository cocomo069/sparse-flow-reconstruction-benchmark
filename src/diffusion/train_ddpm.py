"""Unconditional DDPM training, checkpointed and automatically resumable.

One model per dataset, trained on the normalised fluctuation field with the standard
denoising objective, masked to valid pixels. Nothing about the sensors enters training:
measurement conditioning happens at sampling time only, "no: one
unconditional model per dataset"), which is exactly why one training serves every
evaluation cell.

Resumability is a hard requirement, not a nicety: training runs take hours and are
interrupted by crashes and reboots, so:

* a checkpoint is written every ``ckpt_every`` steps **and** whenever ``ckpt_seconds``
  have elapsed since the last one, whichever comes first;
* the checkpoint carries the model, the EMA shadow, the optimiser, the step counter and
  the RNG state of the single generator that drives batch selection, timesteps, noise and
  augmentation, so a resumed run continues the same random stream;
* the checkpoint is written to a temporary file and then moved into place, so an
  interruption mid-write cannot destroy the previous good checkpoint;
* ``train_ddpm(..., resume=True)`` (the default) picks the checkpoint up with no flags.

Training health is auditable after the fact from ``train_log.csv``: step, wall time,
learning rate, the running loss, the fixed-timestep validation losses, and the GPU clock,
temperature and power draw (a 4 GB laptop GPU throttles thermally).

**No mixed precision** anywhere: fp16 arithmetic runs at 1/64 rate on GP107.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch

from src.paths import MODELS, FIGURES
from src.diffusion.schedule import NoiseSchedule
from src.diffusion.unet import PRODUCTION_UNET, SMOKE_UNET, build_unet

if TYPE_CHECKING:  # pragma: no cover
    from src.config import RunConfig
    from src.datasets import FlowDataset

log = logging.getLogger(__name__)

CKPT_NAME: str = "ckpt.pt"
MODEL_NAME: str = "model.pt"
BEST_NAME: str = "best.pt"
DONE_NAME: str = "done"
LOG_NAME: str = "train_log.csv"
CONFIG_NAME: str = "config.json"

#: Per-dataset training budget and batch size (compute plan A).
PLAN_A_BUDGET: dict[str, dict[str, int]] = {
    "kolm_re40": {"steps": 32_000, "batch": 32},
    # Batch 16, not 32: at 44 x 128 the batch-32 step peaks near 3.3 GB, which on this
    # 4.29 GB card (with about 1.3 GB already held by the display) pushes CUDA into the
    # WDDM host-memory spill and costs 2.4x in wall clock, measured 1.51 s/step against
    # 0.64 s/step benchmarked.
    # Steps 20k, not the initial 36k: the validation eps-loss bottoms at step 4000 to 5000
    # (0.3040) and rises monotonically after it (0.3118 by step 15000) while the training
    # loss stays flat near 0.21, so the extra budget buys mild overfitting, not accuracy.
    # The checkpoint is selected on validation, the same standard the decoder is held to.
    "piv_tsb": {"steps": 20_000, "batch": 16},
    # Raised from 16k: the Re=100 run was still improving on validation when it hit its
    # budget (0.00113, 0.00101, 0.00074, 0.00072 at steps 9k to 12k), so the ceiling was
    # binding rather than the physics. Early stopping (patience 8) now decides when to
    # stop, which is the right criterion; the step budget is only a backstop.
    "cyl_re100": {"steps": 40_000, "batch": 16},
    "cyl_re200": {"steps": 40_000, "batch": 16},
    "synthetic": {"steps": 2_000, "batch": 16},
}

VAL_TIMESTEPS: tuple[int, ...] = (50, 250, 500, 750)
"""Fixed timesteps of the validation eps-loss."""


# --------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------


@dataclass
class DDPMTrainConfig:
    """Everything that defines a training run, serialised next to the checkpoint."""

    dataset: str = "synthetic"
    steps: int = 2_000
    batch: int = 16
    lr: float = 2e-4
    warmup: int = 1_000
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    ema_decay_late: float = 0.9995
    ema_switch_step: int = 10_000
    schedule_T: int = 1_000
    schedule_kind: str = "cosine"
    unet: dict = field(default_factory=lambda: dict(PRODUCTION_UNET))
    augment: str = "auto"  # 'auto' resolves from the dataset, or 'none'/'roll'/'flip_y'
    n_train: int | None = None
    train_seed: int = 0
    ckpt_every: int = 1_000
    ckpt_seconds: float = 300.0
    val_every: int = 1_000
    val_snapshots: int = 64
    # Disabled in production. Drawing a progress sample grid allocates a large transient
    # block, and on this 4.29 GB card that has now killed a training run twice: once as an
    # out-of-memory error 1000 steps later (fragmentation), once as a cuDNN
    # CUDNN_STATUS_EXECUTION_FAILED that poisoned the CUDA context outside the sampling
    # call's own try/except and so could not be caught there. Training health is already
    # auditable from train_log.csv, and samples can be drawn from the saved model
    # afterwards, so the diagnostic is not worth the risk to the experiment.
    sample_every: int = 0
    sample_steps: int = 50
    n_sample_grid: int = 8
    log_every: int = 50
    #: Stop after this many consecutive validation passes with no improvement. The
    #: validation loss on this study bottoms early and then climbs steeply (Kolmogorov:
    #: best 0.02139 at step 3000, 0.07065 by step 22000), so training to the full step
    #: budget spends hours of GPU producing a strictly worse model. 0 disables.
    early_stop_patience: int = 8
    #: Probe often. At a 15 s interval the die overshot the 85 C setpoint to 89 C between
    #: samples, because this card heats faster than that under a continuous training load.
    #: A 5 s probe costs about 2 percent of a step (one nvidia-smi call) and holds the
    #: temperature much closer to target, which is cheaper than the throttling an
    #: overshoot would eventually cause anyway.
    gpu_probe_seconds: float = 5.0

    @classmethod
    def for_dataset(cls, name: str, **overrides: Any) -> "DDPMTrainConfig":
        """Plan-A defaults for a dataset name, with overrides applied on top."""
        budget = PLAN_A_BUDGET.get(name, {"steps": 2_000, "batch": 16})
        cfg = cls(dataset=name, steps=budget["steps"], batch=budget["batch"])
        for key, value in overrides.items():
            if not hasattr(cfg, key):
                raise KeyError(f"unknown DDPMTrainConfig field {key!r}")
            setattr(cfg, key, value)
        return cfg

    @classmethod
    def from_run_config(cls, cfg: "RunConfig", **overrides: Any) -> "DDPMTrainConfig":
        """Build from a :class:`~src.config.RunConfig` (variant keys prefixed ``train_``)."""
        train_keys = {
            k[len("train_") :]: v
            for k, v in dict(cfg.variant or {}).items()
            if k.startswith("train_") and k != "train_variant"
        }
        merged = {**train_keys, **overrides}
        # train_variant "circ" is the periodic-grid model: identical U-Net with circular
        # padding (run_sweep.canonicalise selects it for fully periodic datasets).
        if str((cfg.variant or {}).get("train_variant", "default")) == "circ" and "unet" not in merged:
            merged["unet"] = {**PRODUCTION_UNET, "padding_mode": "circular"}
        merged.setdefault("n_train", cfg.n_train)
        merged.setdefault("train_seed", cfg.train_seed)
        return cls.for_dataset(cfg.dataset, **merged)


def resolve_augmentation(name: str, ds: "FlowDataset") -> str:
    """kolm random roll, cylinder y-flip with v -> -v, PIV none."""
    if name != "auto":
        return name
    py, px = bool(ds.periodic[0]), bool(ds.periodic[1])
    if py and px:
        return "roll"
    if ds.name.startswith("cyl"):
        return "flip_y"
    return "none"


# --------------------------------------------------------------------------------------
# EMA
# --------------------------------------------------------------------------------------


class EMA:
    """Exponential moving average of the model parameters and buffers."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, decay: float | None = None) -> None:
        d = self.decay if decay is None else float(decay)
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                s.copy_(v.detach())

    def copy_to(self, model: torch.nn.Module) -> None:
        model.load_state_dict({k: v.clone() for k, v in self.shadow.items()})

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.shadow = {k: v.detach().clone().float() for k, v in state.items()}


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------


def lr_at(step: int, cfg: DDPMTrainConfig) -> float:
    """Linear warmup then cosine decay to 5 % of the peak."""
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / max(cfg.warmup, 1)
    progress = (step - cfg.warmup) / max(cfg.steps - cfg.warmup, 1)
    progress = min(max(progress, 0.0), 1.0)
    return cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _augment(
    x: torch.Tensor, kind: str, gen: torch.Generator, ny: int, nx: int
) -> torch.Tensor:
    """Dataset-appropriate augmentation."""
    if kind == "roll":
        shift_x = int(torch.randint(0, nx, (1,), generator=gen, device=x.device).item())
        step_y = max(ny // 4, 1)
        shift_y = step_y * int(
            torch.randint(0, max(ny // step_y, 1), (1,), generator=gen, device=x.device).item()
        )
        return torch.roll(x, shifts=(shift_y, shift_x), dims=(-2, -1))
    if kind == "flip_y":
        if bool(torch.rand(1, generator=gen, device=x.device).item() < 0.5):
            x = torch.flip(x, dims=(-2,))
            x = torch.stack([x[:, 0], -x[:, 1]], dim=1)
        return x
    if kind == "none":
        return x
    raise ValueError(f"unknown augmentation {kind!r}")


def _query_gpu() -> dict[str, float]:
    """Clock, temperature and power draw, for the thermal-throttling record."""
    if not torch.cuda.is_available():
        return {}
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip().splitlines()[0]
        # Parse each field independently. This card reports power.draw as "[N/A]", and a
        # single float() over the whole tuple therefore threw, silently returning {} and
        # taking the temperature reading down with it. That mattered: the thermal governor
        # reads gpu_temp_c, so a missing power sensor was disabling temperature control.
        parts = [p.strip() for p in out.split(",")]
        keys = ("gpu_clock_mhz", "gpu_temp_c", "gpu_power_w")
        row: dict[str, float] = {}
        for key, raw in zip(keys, parts):
            try:
                row[key] = float(raw)
            except ValueError:
                continue
        return row
    except Exception:  # pragma: no cover - nvidia-smi absent or busy
        return {}


def _atomic_save(obj: Any, path: Path) -> None:
    """Write to a sibling temporary file, then replace, so a crash cannot corrupt it."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------
# the trainer
# --------------------------------------------------------------------------------------


class DDPMTrainer:
    """The training loop, exposed as an object so tests can step it and inspect it."""

    def __init__(
        self,
        ds: "FlowDataset",
        cfg: DDPMTrainConfig,
        device: str = "cpu",
        out_dir: Path | None = None,
    ) -> None:
        self.ds = ds
        self.cfg = cfg
        self.device = torch.device(device)
        self.out_dir = Path(out_dir) if out_dir is not None else Path(".")
        self.out_dir.mkdir(parents=True, exist_ok=True)

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        from src.datasets import get_split

        train = np.ascontiguousarray(get_split(ds, "train", n_train=cfg.n_train))
        val = np.ascontiguousarray(get_split(ds, "val"))
        self.train_x = torch.from_numpy(train.astype(np.float32)).to(self.device)
        n_val = min(cfg.val_snapshots, val.shape[0])
        self.val_x = torch.from_numpy(val[:n_val].astype(np.float32)).to(self.device)
        self.mask = torch.from_numpy(np.asarray(ds.mask, dtype=np.float32)).to(self.device)
        self.mask = self.mask.reshape(1, 1, ds.Ny, ds.Nx)
        self.mask_frac = float(self.mask.mean().item())

        self.schedule = NoiseSchedule(cfg.schedule_T, cfg.schedule_kind, device=self.device)
        self.model = build_unet(cfg.unet).to(self.device)
        self.n_params = int(self.model.n_parameters())
        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.ema = EMA(self.model, cfg.ema_decay)
        self.augment = resolve_augmentation(cfg.augment, ds)

        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(cfg.train_seed) * 7919 + 13)
        self.step: int = 0
        self._last_ckpt_time = time.perf_counter()
        self._last_gpu_probe = 0.0
        self._gpu_row: dict[str, float] = {}
        self.history: list[dict[str, float]] = []

        # Fixed validation noise, so the val curve is a like-for-like comparison over time.
        vgen = torch.Generator(device=self.device)
        vgen.manual_seed(20260903)
        self.val_eps = torch.randn(
            self.val_x.shape, generator=vgen, device=self.device, dtype=torch.float32
        )

        log.info(
            "DDPM trainer: dataset=%s grid=%dx%d train=%d val=%d params=%d augment=%s device=%s",
            ds.name,
            ds.Ny,
            ds.Nx,
            self.train_x.shape[0],
            self.val_x.shape[0],
            self.n_params,
            self.augment,
            self.device,
        )

    # -- loss ---------------------------------------------------------------------------

    def masked_eps_mse(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Masked denoising objective in normalised units."""
        xt = self.schedule.q_sample(x0, t, eps)
        eps_hat = self.model(xt, t)
        se = ((eps_hat - eps) ** 2) * self.mask
        return se.sum() / (se.numel() * self.mask_frac)

    def train_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One batch of ``(x0, t, eps)`` drawn from the single training generator."""
        cfg = self.cfg
        idx = torch.randint(
            0, self.train_x.shape[0], (cfg.batch,), generator=self.gen, device=self.device
        )
        x0 = self.train_x.index_select(0, idx)
        x0 = _augment(x0, self.augment, self.gen, self.ds.Ny, self.ds.Nx) * self.mask
        t = self.schedule.sample_timesteps(cfg.batch, self.gen, device=self.device)
        eps = torch.randn(x0.shape, generator=self.gen, device=self.device, dtype=torch.float32)
        return x0, t, eps

    def train_step(self) -> float:
        """One optimiser step. Returns the loss value."""
        cfg = self.cfg
        lr = lr_at(self.step, cfg)
        for group in self.opt.param_groups:
            group["lr"] = lr
        x0, t, eps = self.train_batch()
        loss = self.masked_eps_mse(x0, t, eps)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        self.opt.step()
        decay = cfg.ema_decay if self.step < cfg.ema_switch_step else cfg.ema_decay_late
        self.ema.update(self.model, decay)
        self.step += 1
        return float(loss.detach().item())

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Fixed-timestep validation eps-loss (same noise every time it is called)."""
        was_training = self.model.training
        self.model.eval()
        out: dict[str, float] = {}
        total = 0.0
        for tv in VAL_TIMESTEPS:
            t = torch.full(
                (self.val_x.shape[0],), int(tv), dtype=torch.long, device=self.device
            )
            loss = self.masked_eps_mse(self.val_x, t, self.val_eps)
            out[f"val_loss_t{tv}"] = float(loss.item())
            total += float(loss.item())
        out["val_loss"] = total / len(VAL_TIMESTEPS)
        if was_training:
            self.model.train()
        return out

    # -- checkpointing ------------------------------------------------------------------

    def checkpoint_payload(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "opt": self.opt.state_dict(),
            "gen": self.gen.get_state(),
            "schedule": self.schedule.state_dict(),
            "cfg": asdict(self.cfg),
            "n_params": self.n_params,
            "dataset": self.ds.name,
            "grid": [int(self.ds.Ny), int(self.ds.Nx)],
            # Early-stopping state. Without these a resumed run restarted with best = inf, so
            # the first validation after a restart always counted as a new best and overwrote
            # best.pt with a worse model : Kolmogorov, 0.0193 replaced by 0.0412).
            "best_val": self._best_val,
            "best_step": getattr(self, "_best_step", -1),
            "since_best": self._since_best,
        }

    def save_checkpoint(self) -> Path:
        path = self.out_dir / CKPT_NAME
        _atomic_save(self.checkpoint_payload(), path)
        self._last_ckpt_time = time.perf_counter()
        log.info("checkpoint written at step %d to %s", self.step, path)
        return path

    def load_checkpoint(self, path: Path | None = None) -> bool:
        path = Path(path) if path is not None else self.out_dir / CKPT_NAME
        if not path.exists():
            return False
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        self.opt.load_state_dict(state["opt"])
        gen_state = state["gen"]
        if not isinstance(gen_state, torch.Tensor):
            gen_state = torch.as_tensor(gen_state)
        # `torch.load(..., map_location=self.device)` moves every tensor in the checkpoint to
        # the GPU, including the generator state, but `Generator.set_state` accepts only a CPU
        # uint8 tensor and raises "RNG state must be a torch.ByteTensor" otherwise. This is a
        # CUDA generator's state either way, so put it back where it belongs before restoring.
        self.gen.set_state(gen_state.detach().to(device="cpu", dtype=torch.uint8).contiguous())
        self.step = int(state["step"])
        self._restore_early_stopping(state)
        log.info("resumed from %s at step %d (best val %.5f at step %d, %d checks since)",
                 path, self.step, self._best_val, getattr(self, "_best_step", -1), self._since_best)
        return True

    def _restore_early_stopping(self, state: dict[str, Any]) -> None:
        """Restore best-so-far tracking on resume.

        Older checkpoints do not carry it, so fall back to ``best.pt``,
        which records the best validation loss and its step. Either way the restored best can
        only be beaten by a genuinely better model.
        """
        if "best_val" in state:
            self._best_val = float(state["best_val"])
            self._best_step = int(state.get("best_step", -1))
            self._since_best = int(state.get("since_best", 0))
            return
        best_path = self.out_dir / BEST_NAME
        if best_path.exists():
            best = torch.load(best_path, map_location="cpu", weights_only=False)
            if "val_loss" in best:
                self._best_val = float(best["val_loss"])
                self._best_step = int(best.get("step", -1))
                # Count the validation checks that have passed since the best one.
                every = max(1, int(self.cfg.val_every))
                self._since_best = max(0, (self.step - self._best_step) // every)

    _best_val: float = float("inf")
    _best_step: int = -1
    _thermal_sleep: float = 0.0
    _since_best: int = 0

    #: Keep the die at or below this. Sustained operation near the 90+ C shutdown point
    #: shortens the life of the card and triggers hardware clock throttling anyway, so
    #: holding a lower temperature costs less throughput than it looks.
    THERMAL_TARGET_C: float = 85.0
    #: Release just below the target, not far below it. With a wide band (release at 72,
    #: target at 80) the controller latches at maximum sleep: training holds the die at a
    #: steady 79 C, which is under the target so the sleep never rises further, but also
    #: never reaches the release point so it never falls either. A narrow band lets the
    #: loop settle at whatever duty cycle actually holds the setpoint.
    THERMAL_RELEASE_C: float = 82.0
    THERMAL_SLEEP_MAX: float = 0.60

    def _update_thermal_throttle(self) -> None:
        """Duty-cycle the training loop to hold the GPU below ``THERMAL_TARGET_C``.

        The power limit and the clock cap both need administrator rights on this machine
        (``nvidia-smi -pl`` returns "Insufficient Permissions"), so the only control we
        actually have is to stop feeding the card for part of each step. Sleep is raised
        while the die is above the target and lowered once it drops below the release
        temperature, which gives a slow hysteresis loop rather than an oscillation.

        This is throughput we are choosing to give up. It is worth it: the card is the only
        GPU this project has, and thermal damage would end the study rather than slow it.
        """
        temp = self._gpu_row.get("gpu_temp_c")
        if temp is None:
            return
        temp = float(temp)
        before = self._thermal_sleep
        if temp >= self.THERMAL_TARGET_C:
            over = temp - self.THERMAL_TARGET_C
            self._thermal_sleep = min(
                self.THERMAL_SLEEP_MAX, max(0.05, self._thermal_sleep) * 1.5 + 0.02 * over
            )
        elif temp <= self.THERMAL_RELEASE_C:
            self._thermal_sleep = max(0.0, self._thermal_sleep * 0.5 - 0.01)
        if abs(self._thermal_sleep - before) > 1e-9:
            log.info(
                "GPU %.0f C: thermal duty-cycle sleep %.3f s/step (was %.3f)",
                temp,
                self._thermal_sleep,
                before,
            )

    def save_best(self, val_loss: float) -> None:
        """Keep the EMA weights at the lowest validation loss seen so far.

        Model selection matters here for a reason specific to this study. On the PIV
        dataset the validation eps-loss bottoms around step 4000 to 5000 and then rises
        monotonically while the training loss stays flat, so the final-step weights are
        measurably past the optimum. Selecting on validation is the same standard the
        shallow decoder is held to (early stopping) and the same principle as tuning the
        guidance scale on validation: every method is tuned by one protocol, or the
        comparison is not controlled.

        Both ``best.pt`` and ``model.pt`` are written, and which one the evaluation uses is
        recorded, so the choice is auditable rather than buried.
        """
        if val_loss >= self._best_val:
            self._since_best += 1
            return
        self._since_best = 0
        self._best_val = float(val_loss)
        self._best_step = int(self.step)
        _atomic_save(
            {
                "ema": self.ema.state_dict(),
                "model": self.model.state_dict(),
                "schedule": self.schedule.state_dict(),
                "cfg": asdict(self.cfg),
                "n_params": self.n_params,
                "dataset": self.ds.name,
                "grid": [int(self.ds.Ny), int(self.ds.Nx)],
                "step": self.step,
                "val_loss": self._best_val,
            },
            self.out_dir / BEST_NAME,
        )
        log.info("new best validation loss %.5f at step %d", self._best_val, self._best_step)

    def save_final(self) -> Path:
        """Write ``model.pt`` and the ``done`` marker, from the **best-validation** weights.

        Not the final-step weights. On this study the validation loss reaches its minimum
        early and then climbs steeply while the training loss keeps falling: the Kolmogorov
        model bottomed at 0.02139 (step 3000) and finished at 0.07065 (step 22000), so the
        last-step weights are 3.3 times worse than the best ones by the only measure that
        generalises. Shipping the final step would have returned a badly overfit
        generative model and then compared it against carefully tuned linear baselines,
        which is precisely the unfair comparison this study exists to criticise.

        Falls back to the current weights only if no validation pass ever ran.
        """
        path = self.out_dir / MODEL_NAME
        best_path = self.out_dir / BEST_NAME
        if best_path.is_file():
            state = torch.load(best_path, map_location="cpu", weights_only=False)
            payload = dict(state)
            payload.update(
                {
                    "schedule": self.schedule.state_dict(),
                    "cfg": asdict(self.cfg),
                    "n_params": self.n_params,
                    "dataset": self.ds.name,
                    "grid": [int(self.ds.Ny), int(self.ds.Nx)],
                    "selected_on": "validation",
                    "final_step": self.step,
                }
            )
            # Score both weight sets of the chosen checkpoint on the same validation loss and
            # record which one sampling should use.
            if "ema" in payload and "model" in payload:
                current = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                vals: dict[str, float] = {}
                for key in ("model", "ema"):
                    self.model.load_state_dict(payload[key])
                    vals[key] = float(self.validate()["val_loss"])
                self.model.load_state_dict(current)
                payload["sample_weights"] = "ema" if vals["ema"] <= vals["model"] else "model"
                payload["sample_weights_val"] = vals
                log.info("sampling weights: %s (val raw %.5f, EMA %.5f)",
                         payload["sample_weights"], vals["model"], vals["ema"])
            _atomic_save(payload, path)
            (self.out_dir / CONFIG_NAME).write_text(
                json.dumps(
                    {
                        "cfg": asdict(self.cfg),
                        "dataset": self.ds.name,
                        "n_params": self.n_params,
                        "selected_on": "validation",
                        "selected_step": int(payload.get("step", -1)),
                        "selected_val_loss": payload.get("val_loss"),
                        "final_step": self.step,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (self.out_dir / DONE_NAME).write_text(
                f"step={payload.get('step')}\nselected_on=validation\n"
                f"val_loss={payload.get('val_loss')}\nfinal_step={self.step}\n",
                encoding="utf-8",
            )
            log.info(
                "wrote %s from the best-validation checkpoint (step %s, val %s); "
                "training ran to step %d",
                MODEL_NAME,
                payload.get("step"),
                payload.get("val_loss"),
                self.step,
            )
            return path

        log.warning("no %s found; falling back to the final-step weights", BEST_NAME)
        _atomic_save(
            {
                "ema": self.ema.state_dict(),
                "model": self.model.state_dict(),
                "schedule": self.schedule.state_dict(),
                "cfg": asdict(self.cfg),
                "n_params": self.n_params,
                "dataset": self.ds.name,
                "grid": [int(self.ds.Ny), int(self.ds.Nx)],
                "step": self.step,
            },
            path,
        )
        (self.out_dir / CONFIG_NAME).write_text(
            json.dumps(
                {"cfg": asdict(self.cfg), "dataset": self.ds.name, "n_params": self.n_params},
                indent=2,
            ),
            encoding="utf-8",
        )
        (self.out_dir / DONE_NAME).write_text(f"step={self.step}\n", encoding="utf-8")
        return path

    # -- logging ------------------------------------------------------------------------

    def _log_row(self, row: dict[str, float]) -> None:
        self.history.append(row)
        path = self.out_dir / LOG_NAME
        exists = path.exists()
        fields = [
            "step",
            "wall_s",
            "lr",
            "loss",
            "loss_ema",
            "val_loss",
            *[f"val_loss_t{t}" for t in VAL_TIMESTEPS],
            "gpu_clock_mhz",
            "gpu_temp_c",
            "gpu_power_w",
        ]
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in fields})

    @torch.no_grad()
    def sample_grid(self, n: int, steps: int) -> np.ndarray:
        """Unconditional EMA samples for the progress figure."""
        from src.diffusion.guided_sampler import GuidedSampler

        ema_model = build_unet(self.cfg.unet).to(self.device)
        self.ema.copy_to(ema_model)
        ema_model.eval()
        sampler = GuidedSampler(
            ema_model,
            self.schedule,
            self.ds,
            steps=steps,
            guidance="none",
            device=self.device,
        )
        rows = np.zeros((0,), dtype=np.int64)
        samples = sampler.sample(
            np.zeros(0, dtype=np.float32), None, rows, n_samples=n, seed=self.step
        )
        return samples.numpy()

    def _save_progress_figure(self) -> None:  # pragma: no cover - figure IO
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            log.debug("matplotlib unavailable; skipping the progress figure")
            return
        try:
            s = self.sample_grid(self.cfg.n_sample_grid, self.cfg.sample_steps)
        except Exception as exc:
            log.warning("progress sampling failed at step %d: %s", self.step, exc)
            return
        finally:
            # Sampling allocates a large transient block on a 4.29 GB card. Freeing the
            # cached blocks afterwards matters: without it the allocator stays fragmented
            # and a later ordinary training step fails with an out-of-memory error,
            # thousands of steps after the diagnostic that actually caused it. Observed
            # once, at step 6000 following the step-5000 sample.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        out_dir = FIGURES / "diffusion_progress"
        out_dir.mkdir(parents=True, exist_ok=True)
        n = s.shape[0]
        fig, axes = plt.subplots(2, n, figsize=(1.8 * n, 4.0), squeeze=False)
        for i in range(n):
            for c in range(2):
                axes[c][i].imshow(s[i, c], origin="lower", cmap="RdBu_r", vmin=-3, vmax=3)
                axes[c][i].set_xticks([])
                axes[c][i].set_yticks([])
        axes[0][0].set_ylabel("u")
        axes[1][0].set_ylabel("v")
        fig.suptitle(f"{self.ds.name} unconditional EMA samples, step {self.step}")
        fig.tight_layout()
        fig.savefig(out_dir / f"{self.ds.name}_{self.step:06d}.png", dpi=110)
        plt.close(fig)

    # -- the loop -----------------------------------------------------------------------

    def run(self, until: int | None = None) -> Path:
        """Train up to ``until`` (default ``cfg.steps``) and return the artefact directory."""
        cfg = self.cfg
        target = int(cfg.steps if until is None else until)
        self.model.train()
        t_start = time.perf_counter()
        running: float | None = None

        while self.step < target:
            loss = self.train_step()
            running = loss if running is None else 0.98 * running + 0.02 * loss

            now = time.perf_counter()
            if now - self._last_gpu_probe > cfg.gpu_probe_seconds:
                self._gpu_row = _query_gpu()
                self._last_gpu_probe = now
                self._update_thermal_throttle()

            if self._thermal_sleep > 0.0:
                time.sleep(self._thermal_sleep)

            do_val = cfg.val_every > 0 and (self.step % cfg.val_every == 0 or self.step == target)
            do_log = do_val or self.step % max(cfg.log_every, 1) == 0 or self.step == target
            if do_log:
                row: dict[str, float] = {
                    "step": self.step,
                    "wall_s": now - t_start,
                    "lr": lr_at(self.step - 1, cfg),
                    "loss": loss,
                    "loss_ema": running if running is not None else loss,
                    **self._gpu_row,
                }
                if do_val:
                    row.update(self.validate())
                    self.save_best(row["val_loss"])
                    if (
                        cfg.early_stop_patience > 0
                        and self._since_best >= cfg.early_stop_patience
                    ):
                        log.info(
                            "early stop at step %d: %d validations without improvement on "
                            "the best of %.5f at step %d",
                            self.step,
                            self._since_best,
                            self._best_val,
                            self._best_step,
                        )
                        self._log_row(row)
                        break
                    log.info(
                        "step %6d loss %.4f (ema %.4f) val %.4f",
                        self.step,
                        loss,
                        row["loss_ema"],
                        row["val_loss"],
                    )
                self._log_row(row)

            if cfg.sample_every > 0 and self.step % cfg.sample_every == 0:
                self._save_progress_figure()

            due_steps = cfg.ckpt_every > 0 and self.step % cfg.ckpt_every == 0
            due_time = cfg.ckpt_seconds > 0 and (now - self._last_ckpt_time) > cfg.ckpt_seconds
            if due_steps or due_time:
                self.save_checkpoint()

        self.save_checkpoint()
        self.save_final()
        log.info(
            "training finished at step %d in %.1f s", self.step, time.perf_counter() - t_start
        )
        return self.out_dir


# --------------------------------------------------------------------------------------
# public entry points
# --------------------------------------------------------------------------------------


def train_ddpm(
    ds: "FlowDataset",
    cfg: "RunConfig | DDPMTrainConfig",
    device: str = "cpu",
    resume: bool = True,
    out_dir: Path | None = None,
    **overrides: Any,
) -> Path:
    """Train (or resume) the unconditional model for ``ds`` and return its artefact dir.

    ``cfg`` is either a :class:`~src.config.RunConfig` (the runner's object, from which the
    artefact directory is derived via ``train_hash``) or a :class:`DDPMTrainConfig` (the
    direct form used by tests and by the GPU-queue script, in which case ``out_dir`` must
    be given or defaults to ``models/diffusion/<dataset>_<train_seed>``).

    If the directory already carries a ``done`` marker the training is skipped entirely
, so re-running a sweep costs nothing.
    """
    if isinstance(cfg, DDPMTrainConfig):
        train_cfg = cfg
        for key, value in overrides.items():
            setattr(train_cfg, key, value)
        if out_dir is None:
            out_dir = MODELS / "diffusion" / f"{train_cfg.dataset}_seed{train_cfg.train_seed}"
    else:
        from src.config import train_hash
        from src.diffusion.guided_sampler import DiffusionReconstructor

        train_cfg = DDPMTrainConfig.from_run_config(cfg, **overrides)
        variant = {**dict(cfg.variant or {})}
        variant.setdefault("train_variant", "default")
        th = train_hash(cfg.replace(variant=variant), DiffusionReconstructor.TRAIN_KEYS)
        if out_dir is None:
            out_dir = MODELS / "diffusion" / th

    out_dir = Path(out_dir)
    if (out_dir / DONE_NAME).exists():
        log.info("trained artefact already complete at %s; nothing to do", out_dir)
        return out_dir

    trainer = DDPMTrainer(ds, train_cfg, device=device, out_dir=out_dir)
    if resume:
        trainer.load_checkpoint()
    return trainer.run()


def load_trained_model(
    train_hash_or_dir: str | Path,
    device: str = "cpu",
    use_ema: bool | None = None,
) -> tuple[torch.nn.Module, NoiseSchedule, dict[str, Any]]:
    """Load a trained artefact for sampling; returns ``(model, schedule, meta)``.

    Accepts either a ``train_hash`` (resolved under ``models/diffusion/``) or a path.
    Prefers ``model.pt``, falls back to the latest ``ckpt.pt`` so a partially trained model
    can be inspected without waiting for the run to finish.
    """
    d = Path(train_hash_or_dir)
    if not d.exists():
        d = MODELS / "diffusion" / str(train_hash_or_dir)
    if not d.exists():
        raise FileNotFoundError(
            f"no trained diffusion artefact at {d}; train it first with train_ddpm "
            "(diffusion training is a scheduled GPU-queue job, not part of a sweep)"
        )
    path = d / MODEL_NAME
    if not path.exists():
        path = d / CKPT_NAME
    if not path.exists():
        raise FileNotFoundError(f"neither {MODEL_NAME} nor {CKPT_NAME} inside {d}")

    state = torch.load(path, map_location=device, weights_only=False)
    cfg = DDPMTrainConfig(**state["cfg"])
    model = build_unet(cfg.unet).to(device)
    # Which weights to sample with is a property of the artefact, chosen by the same
    # validation loss that chose the step , scripts/score_weights.py). Early-stopped
    # runs can have an EMA still dominated by warm-up weights; late runs usually prefer the EMA.
    if use_ema is None:
        use_ema = str(state.get("sample_weights", "ema")) == "ema"
    weights = state["ema"] if (use_ema and "ema" in state) else state["model"]
    model.load_state_dict(weights)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    schedule = NoiseSchedule.from_state_dict(state["schedule"], device=device)
    meta = {
        "n_params": int(state.get("n_params", 0)),
        "dataset": state.get("dataset"),
        "grid": state.get("grid"),
        "step": int(state.get("step", 0)),
        "path": str(path),
        "cfg": asdict(cfg),
        "sample_weights": "ema" if (use_ema and "ema" in state) else "model",
    }
    return model, schedule, meta


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI
    parser = argparse.ArgumentParser(description="Train the unconditional diffusion model")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--smoke", action="store_true", help="tiny net, for the S0 sweep")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from src.datasets import load_dataset

    ds = load_dataset(args.dataset)
    cfg = DDPMTrainConfig.for_dataset(args.dataset, train_seed=args.train_seed)
    if args.smoke:
        cfg.unet = dict(SMOKE_UNET)
        cfg.steps = args.steps or 300
        cfg.batch = args.batch or 8
    if args.steps is not None:
        cfg.steps = args.steps
    if args.batch is not None:
        cfg.batch = args.batch
    out = train_ddpm(
        ds, cfg, device=args.device, resume=not args.no_resume,
        out_dir=Path(args.out) if args.out else None,
    )
    log.info("artefact directory: %s", out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
