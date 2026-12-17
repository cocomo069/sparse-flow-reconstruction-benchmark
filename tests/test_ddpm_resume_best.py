"""A resumed diffusion run must keep its best-so-far, not restart from infinity.

After a power cut the Kolmogorov run resumed with best = inf, so the first
validation after the restart (0.0412) overwrote best.pt, which held a 0.0193 model.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from src.diffusion import train_ddpm as T


def _stub(tmp_path, step):
    obj = T.DDPMTrainer.__new__(T.DDPMTrainer)
    obj.out_dir = tmp_path
    obj.step = step
    obj.cfg = SimpleNamespace(val_every=1000)
    obj._best_val, obj._best_step, obj._since_best = float("inf"), -1, 0
    return obj


def test_restore_from_checkpoint_fields(tmp_path):
    tr = _stub(tmp_path, 6205)
    tr._restore_early_stopping({"best_val": 0.0193, "best_step": 2000, "since_best": 4})
    assert tr._best_val == 0.0193 and tr._best_step == 2000 and tr._since_best == 4


def test_restore_falls_back_to_best_pt(tmp_path):
    torch.save({"val_loss": 0.0193, "step": 2000}, tmp_path / T.BEST_NAME)
    tr = _stub(tmp_path, 6205)
    tr._restore_early_stopping({})
    assert tr._best_val == 0.0193
    assert tr._since_best == 4
