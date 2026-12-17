"""Finalise a diffusion artefact from its best-validation checkpoint.

Promotes ``best.pt`` (the EMA weights at the lowest validation loss) to ``model.pt``, writes
``config.json`` and the ``done`` marker, so the sweep registry treats the artefact as
complete and every downstream evaluation cell loads the validation-selected model.

Why this exists rather than just letting training run to its step budget: on this study the
validation eps-loss reaches its minimum early and then rises monotonically while the
training loss stays flat, so the final-step weights are measurably worse than the best ones.
Selecting on validation is the same standard the shallow decoder is held to (early stopping)
and the guided sampler (validation-tuned guidance scale), and the study
applies one protocol to every method.

Usage
-----
    python -m scripts.finalise_diffusion --dir models/diffusion/<train_hash>
    python -m scripts.finalise_diffusion --dataset piv_tsb
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

import src.paths as paths  # noqa: F401  (import first)

log = logging.getLogger(__name__)

BEST_NAME = "best.pt"
MODEL_NAME = "model.pt"
CONFIG_NAME = "config.json"
DONE_NAME = "done"


def finalise(out_dir: Path, force: bool = False) -> Path:
    """Write ``model.pt``, ``config.json`` and ``done`` from ``best.pt`` in ``out_dir``."""
    best_path = out_dir / BEST_NAME
    if not best_path.is_file():
        raise FileNotFoundError(
            f"{best_path} does not exist. Training has to have run at least one validation "
            "pass for a best checkpoint to be written."
        )
    done_path = out_dir / DONE_NAME
    if done_path.is_file() and not force:
        log.info("%s already finalised (%s); pass --force to overwrite", out_dir, done_path.read_text().strip())
        return out_dir / MODEL_NAME

    state = torch.load(best_path, map_location="cpu", weights_only=False)
    step = int(state.get("step", -1))
    val = state.get("val_loss")
    payload = {
        "ema": state["ema"],
        "model": state.get("model", state["ema"]),
        "schedule": state["schedule"],
        "cfg": state["cfg"],
        "n_params": state.get("n_params"),
        "dataset": state.get("dataset"),
        "grid": state.get("grid"),
        "step": step,
        "selected_on": "validation",
        "val_loss": val,
    }
    tmp = out_dir / (MODEL_NAME + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_dir / MODEL_NAME)

    (out_dir / CONFIG_NAME).write_text(
        json.dumps(
            {
                "cfg": state["cfg"],
                "dataset": state.get("dataset"),
                "n_params": state.get("n_params"),
                "selected_on": "validation",
                "selected_step": step,
                "selected_val_loss": val,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    done_path.write_text(f"step={step}\nselected_on=validation\nval_loss={val}\n", encoding="utf-8")
    log.info(
        "finalised %s from best.pt at step %d (val %.5f)", out_dir.name, step, float(val or float("nan"))
    )
    return out_dir / MODEL_NAME


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=str, default=None, help="artefact directory")
    ap.add_argument("--dataset", type=str, default=None, help="resolve the directory from the dataset name")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.dir:
        finalise(Path(args.dir), force=args.force)
        return
    if not args.dataset:
        raise SystemExit("pass --dir or --dataset")

    root = paths.MODELS / "diffusion"
    for cand in sorted(root.iterdir()):
        best = cand / BEST_NAME
        if not best.is_file():
            continue
        state = torch.load(best, map_location="cpu", weights_only=False)
        if state.get("dataset") == args.dataset:
            finalise(cand, force=args.force)
            return
    raise SystemExit(f"no artefact with a best.pt for dataset {args.dataset!r} under {root}")


if __name__ == "__main__":
    main()
