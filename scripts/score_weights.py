"""Score each trained diffusion model's raw and EMA weights on the same validation loss.

: the trainer selected checkpoints by validating the raw weights, while sampling
loaded the EMA weights. For a run that early-stops (Kolmogorov, best at step 2000 with the EMA
still carrying 37 % weight from before step 1000) the two are very different models. This script
recomputes the trainer's own fixed-noise validation loss for both weight sets of every shipped
model, so the weights used for sampling can be chosen by the same criterion that chose the step.

    python -m scripts.score_weights            # report only
    python -m scripts.score_weights --write    # also record the choice in each model.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import paths  # noqa: E402
from src.datasets import load_dataset  # noqa: E402
from src.diffusion.train_ddpm import DDPMTrainConfig, DDPMTrainer  # noqa: E402

PRODUCTION = {
    "piv_tsb": "8d7cb984f5dc",
    "kolm_re40": "86f98ffa02a0",
    "cyl_re100": "ec28c333ae19",
    "cyl_re200": "6bbc3766a063",
}


def score(th: str, device: str) -> dict:
    d = paths.MODELS / "diffusion" / th
    state = torch.load(d / "model.pt", map_location=device, weights_only=False)
    cfg = DDPMTrainConfig(**state["cfg"])
    ds = load_dataset(state["dataset"])
    with tempfile.TemporaryDirectory() as tmp:
        tr = DDPMTrainer(ds, cfg, device=device, out_dir=Path(tmp))
        out = {"dataset": state["dataset"], "step": int(state.get("step", -1))}
        for key in ("model", "ema"):
            tr.model.load_state_dict(state[key])
            out[f"val_{key}"] = tr.validate()["val_loss"]
    out["choose"] = "ema" if out["val_ema"] <= out["val_model"] else "model"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    report = {}
    for name, th in PRODUCTION.items():
        r = score(th, args.device)
        report[name] = r
        print(f"{name:10s} {th} step {r['step']:6d}  val raw {r['val_model']:.5f}  "
              f"val EMA {r['val_ema']:.5f}  -> sample with {r['choose']}", flush=True)
        if args.write:
            path = paths.MODELS / "diffusion" / th / "model.pt"
            state = torch.load(path, map_location="cpu", weights_only=False)
            state["sample_weights"] = r["choose"]
            state["sample_weights_val"] = {"model": r["val_model"], "ema": r["val_ema"]}
            torch.save(state, path)
    out = paths.RESULTS / "diffusion_weight_choice.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
