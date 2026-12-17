"""Gating GPU measurement: U-Net step time, peak memory and the Plan A/B/C decision.

This is the first GPU task of the project. It instantiates the
production U-Net at each of the three benchmark grid shapes, runs warm-up plus timed
training steps at the initial batch sizes, runs one guided sampling loop with M = 8, and
writes ``results/gpu_bench.json`` and ``results/plan_selection.json``.

The Kolmogorov training step time at batch 32 selects the compute plan:

===========================  ======  ================================================
Measured Kolm s/step          Plan    Consequence
===========================  ======  ================================================
<= 0.30                       A       full run matrix
0.30 to 0.50                  B       shorter trainings, drop the zeta ablation and the
                                      random-placement cells on PIV and cylinder
> 0.50                        C       as B, and the cylinder gets no diffusion rows
===========================  ======  ================================================

Nothing here uses mixed precision: fp16 on GP107 runs at 1/64 of fp32.
``cudnn.benchmark`` is on, which is worth 10 to 20 % on Pascal NCHW fp32 convolutions.

Run from the repository root as ``python scripts/bench_gpu.py`` (add ``--device cpu`` to rehearse
the script itself without touching the GPU queue).
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from src.paths import RESULTS, version  # noqa: E402
from src.diffusion.guided_sampler import FieldSpec, GuidedSampler  # noqa: E402
from src.diffusion.schedule import NoiseSchedule  # noqa: E402
from src.diffusion.unet import PRODUCTION_UNET, build_unet  # noqa: E402

log = logging.getLogger("bench_gpu")

#: (name, (Ny, Nx), train batch) cost table, plus the candidate
#: 128 x 128 Kolmogorov grid. The Kolmogorov benchmark grid is under review: the flow was
#: laminar at the originally specified viscosity, and at a genuinely chaotic viscosity the
#: spectral truncation to 64 x 64 may discard too much energy. 128 x 128 is four times the
#: pixels, so it is benchmarked at batch 8, 16 and 32 to show what it would cost against
#: the 4.29 GB ceiling and the 18.9 h GPU ledger.
#:
#: Order matters and is not cosmetic: the configurations run in this order, largest batch
#: last, because a shape that exhausts the card leaves the CUDA context unusable and forces
#: the run to abandon everything after it. Smallest first means the cheap rows are already
#: measured by the time a large one fails.
SHAPES: tuple[tuple[str, tuple[int, int], int], ...] = (
    ("kolm_re40", (64, 64), 32),
    ("piv_tsb", (44, 128), 32),
    ("cyl_re100", (64, 192), 16),
    ("kolm_128_b8", (128, 128), 8),
    ("kolm_128_b16", (128, 128), 16),
    ("kolm_128", (128, 128), 32),
)

#: Above this many pixels the timed loop is shortened: a 128 x 128 step is four times the
#: work of a 64 x 64 one, and the point of the large-grid rows is the memory ceiling and the
#: order of magnitude of the step time, not a tight confidence interval.
LARGE_GRID_PIXELS: int = 8192

PLAN_THRESHOLDS: tuple[tuple[float, str], ...] = ((0.30, "A"), (0.50, "B"))
"""Kolmogorov s/step upper bounds for plans A and B; anything larger is plan C."""

PLAN_CONSEQUENCES: dict[str, dict[str, Any]] = {
    "A": {
        "train_steps": {"kolm_re40": 32_000, "piv_tsb": 36_000, "cyl_re100": 16_000},
        "n_eval": {"kolm_re40": 48, "piv_tsb": 48, "cyl_re100": 32},
        "note": "full P1 diffusion matrix",
    },
    "B": {
        "train_steps": {"kolm_re40": 24_000, "piv_tsb": 28_000, "cyl_re100": 12_000},
        "n_eval": {"kolm_re40": 32, "piv_tsb": 32, "cyl_re100": 24},
        "note": "drop the zeta ablation and the random-placement cells on PIV and cylinder",
    },
    "C": {
        "train_steps": {"kolm_re40": 24_000, "piv_tsb": 28_000, "cyl_re100": 0},
        "n_eval": {"kolm_re40": 32, "piv_tsb": 32, "cyl_re100": 0},
        "note": "as B, and the cylinder gets no diffusion rows; state it with the results",
    },
}


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return float("nan")
    return float(torch.cuda.max_memory_allocated()) / (1024.0**2)


def gpu_state() -> dict[str, Any]:
    """Clock, temperature and power, so a throttled measurement is recognisable later."""
    if not torch.cuda.is_available():
        return {}
    import subprocess

    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm,temperature.gpu,power.draw,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip().splitlines()[0]
        clk, temp, pwr, mem = (float(v) for v in out.split(","))
        return {
            "clock_sm_mhz": clk,
            "temp_c": temp,
            "power_w": pwr,
            "memory_used_mb": mem,
        }
    except Exception:  # pragma: no cover
        return {}


# --------------------------------------------------------------------------------------
# the two measurements
# --------------------------------------------------------------------------------------


def bench_train_step(
    ny: int,
    nx: int,
    batch: int,
    device: torch.device,
    warmup: int = 50,
    timed: int = 200,
    unet_config: dict | None = None,
) -> dict[str, Any]:
    """Median and mean wall time of one forward plus backward plus optimiser step."""
    model = build_unet(unet_config or PRODUCTION_UNET).to(device)
    model.train()
    schedule = NoiseSchedule(device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    gen = torch.Generator(device=device)
    gen.manual_seed(0)

    x0 = torch.randn(batch, 2, ny, nx, generator=gen, device=device)

    def one_step() -> None:
        eps = torch.randn(x0.shape, generator=gen, device=device)
        t = schedule.sample_timesteps(batch, gen, device=device)
        xt = schedule.q_sample(x0, t, eps)
        loss = ((model(xt, t) - eps) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    _reset_peak(device)
    for _ in range(warmup):
        one_step()
    _sync(device)

    times: list[float] = []
    t_start = time.perf_counter()
    for _ in range(timed):
        t0 = time.perf_counter()
        one_step()
        _sync(device)
        times.append(time.perf_counter() - t0)
    total = time.perf_counter() - t_start
    peak = _peak_mb(device)

    arr = np.asarray(times, dtype=np.float64)
    result = {
        "batch": int(batch),
        "warmup_steps": int(warmup),
        "timed_steps": int(timed),
        "train_s_per_step": float(np.median(arr)),
        "train_s_per_step_mean": float(arr.mean()),
        "train_s_per_step_p10": float(np.percentile(arr, 10)),
        "train_s_per_step_p90": float(np.percentile(arr, 90)),
        "train_s_per_sample": float(np.median(arr)) / batch,
        "train_total_s": total,
        "peak_mem_MB": peak,
        "n_params": int(model.n_parameters()),
    }
    del model, opt, x0
    _reset_peak(device)
    return result


def bench_dps_sampling(
    ny: int,
    nx: int,
    device: torch.device,
    steps: int = 50,
    n_samples: int = 8,
    p: int = 32,
    unet_config: dict | None = None,
) -> dict[str, Any]:
    """Wall time of one guided (DPS) reconstruction of a single snapshot with M members."""
    model = build_unet(unet_config or PRODUCTION_UNET).to(device)
    model.eval()
    for q in model.parameters():
        q.requires_grad_(False)
    schedule = NoiseSchedule(device=device)
    spec = FieldSpec(Ny=ny, Nx=nx, dx=1.0, dy=1.0, periodic=(False, False))

    rng = np.random.default_rng(0)
    pix = np.sort(rng.choice(ny * nx, size=p, replace=False))
    rows = np.concatenate([pix, ny * nx + pix])
    y = rng.standard_normal(2 * p).astype(np.float32)

    sampler = GuidedSampler(
        model, schedule, spec, steps=steps, guidance="dps", zeta=1.0, device=device
    )

    _reset_peak(device)
    sampler.sample(y, None, rows, n_samples=min(2, n_samples), seed=0)  # warm-up
    _sync(device)

    t0 = time.perf_counter()
    sampler.sample(y, None, rows, n_samples=n_samples, seed=1)
    _sync(device)
    elapsed = time.perf_counter() - t0
    peak = _peak_mb(device)
    del model
    _reset_peak(device)
    return {
        "dps_s_per_snapshot": elapsed,
        "dps_steps": int(steps),
        "dps_n_samples": int(n_samples),
        "dps_peak_mem_MB": peak,
    }


# --------------------------------------------------------------------------------------
# plan selection
# --------------------------------------------------------------------------------------


def select_plan(kolm_s_per_step: float) -> str:
    """Plan A, B or C from the measured Kolmogorov training step time."""
    for bound, name in PLAN_THRESHOLDS:
        if kolm_s_per_step <= bound:
            return name
    return "C"


def estimate_ledger(results: dict[str, dict[str, Any]], plan: str) -> dict[str, float]:
    """Projected training hours per dataset for the selected plan, from measured s/step."""
    steps = PLAN_CONSEQUENCES[plan]["train_steps"]
    hours = {}
    for name, budget in steps.items():
        r = results.get(name)
        if r is None or budget == 0 or r.get("oom") or not np.isfinite(
            r.get("train_s_per_step", float("nan"))
        ):
            hours[name] = 0.0
            continue
        hours[name] = budget * float(r["train_s_per_step"]) / 3600.0
    hours["total_train_h"] = float(sum(v for k, v in hours.items() if k != "total_train_h"))
    return hours


# --------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------


def run_bench(
    device_str: str,
    warmup: int = 50,
    timed: int = 200,
    dps_steps: int = 50,
    n_samples: int = 8,
    shapes: Sequence[tuple[str, tuple[int, int], int]] = SHAPES,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if not torch.cuda.is_available():
            raise RuntimeError("cuda requested but torch.cuda.is_available() is False")

    env: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_version": version(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "mixed_precision": False,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        env.update(
            {
                "gpu_name": props.name,
                "gpu_total_mem_MB": props.total_memory / (1024.0**2),
                "compute_capability": f"{props.major}.{props.minor}",
                "arch_list": list(torch.cuda.get_arch_list()),
            }
        )
    env["gpu_state_before"] = gpu_state()

    results: dict[str, dict[str, Any]] = {}
    for name, (ny, nx), batch in shapes:
        log.info("benchmarking %s at (2, %d, %d) batch %d", name, ny, nx, batch)
        row: dict[str, Any] = {"shape": [2, ny, nx]}
        w, tm = warmup, timed
        if ny * nx > LARGE_GRID_PIXELS:
            w, tm = max(warmup // 5, 5), max(timed // 5, 20)
            log.info("large grid: shortening to %d warm-up plus %d timed steps", w, tm)
        try:
            row.update(bench_train_step(ny, nx, batch, device, warmup=w, timed=tm))
            row.update(
                bench_dps_sampling(ny, nx, device, steps=dps_steps, n_samples=n_samples)
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            # A grid that does not fit is a measurement, not a crash. On this card an
            # exhausted 4.29 GB usually surfaces as CUBLAS_STATUS_EXECUTION_FAILED from a
            # workspace allocation rather than as a clean OutOfMemoryError, so both are
            # treated as "did not fit". A CUDA error also leaves the context unusable, so
            # the remaining shapes are abandoned and must be measured in a fresh process
            # (use --shapes to pick them up).
            message = str(exc)
            fatal = "CUDA" in message or "CUBLAS" in message or "out of memory" in message
            log.warning(
                "%s (2, %d, %d) batch %d did not fit: %s", name, ny, nx, batch, message.split(chr(10))[0]
            )
            row.update(
                {
                    "oom": True,
                    "batch": int(batch),
                    "train_s_per_step": float("nan"),
                    "error": message.splitlines()[0][:300],
                }
            )
            results[name] = row
            if fatal:
                log.error(
                    "the CUDA context is poisoned by that failure; skipping the remaining "
                    "shapes. Re-run them in a fresh process with --shapes."
                )
                for rest, (rny, rnx), rbatch in list(shapes)[list(shapes).index((name, (ny, nx), batch)) + 1 :]:
                    results[rest] = {
                        "shape": [2, rny, rnx],
                        "batch": int(rbatch),
                        "skipped": "not measured: an earlier shape poisoned the CUDA context",
                    }
                break
            continue
        row["oom"] = False
        row["gpu_state"] = gpu_state()
        results[name] = row
        log.info(
            "%-12s train %.4f s/step (batch %d), peak %.0f MB, DPS %.2f s/snapshot, peak %.0f MB",
            name,
            row["train_s_per_step"],
            batch,
            row["peak_mem_MB"],
            row["dps_s_per_snapshot"],
            row["dps_peak_mem_MB"],
        )

    kolm = float(results.get("kolm_re40", {}).get("train_s_per_step", float("nan")))
    plan = select_plan(kolm)
    ledger = estimate_ledger(results, plan)
    kolm128 = results.get("kolm_128", {}).get("train_s_per_step", float("nan"))
    selection = {
        "kolm_train_s_per_step": kolm,
        "kolm128_train_s_per_step": kolm128,
        "plan_if_kolm_grid_becomes_128": (
            select_plan(kolm128) if np.isfinite(kolm128) else "C (128 x 128 did not fit)"
        ),
        "plan": plan,
        "thresholds": {"A": "<= 0.30 s/step", "B": "0.30 to 0.50", "C": "> 0.50"},
        **PLAN_CONSEQUENCES[plan],
        "projected_train_hours": ledger,
        "device": str(device),
        "timestamp": env["timestamp"],
    }

    out_dir = Path(out_dir) if out_dir is not None else RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"env": env, "shapes": results, "plan_selection": selection}
    (out_dir / "gpu_bench.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "plan_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    if not np.isfinite(kolm):
        log.warning("the Kolmogorov 64 x 64 row was not measured; the plan selection is not valid")
    log.info(
        "Kolmogorov %.4f s/step at batch 32 selects PLAN %s (%s)",
        kolm,
        plan,
        PLAN_CONSEQUENCES[plan]["note"],
    )
    log.info(
        "projected diffusion training: kolm %.2f h, piv %.2f h, cyl %.2f h, total %.2f h",
        ledger.get("kolm_re40", 0.0),
        ledger.get("piv_tsb", 0.0),
        ledger.get("cyl_re100", 0.0),
        ledger.get("total_train_h", 0.0),
    )
    log.info("wrote %s and %s", out_dir / "gpu_bench.json", out_dir / "plan_selection.json")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--timed", type=int, default=200)
    parser.add_argument("--dps-steps", type=int, default=50)
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--shapes",
        default=None,
        help="comma-separated subset of the shape names to measure (default: all)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    shapes = SHAPES
    if args.shapes:
        wanted = {n.strip() for n in args.shapes.split(",") if n.strip()}
        unknown = wanted - {n for n, _, _ in SHAPES}
        if unknown:
            parser.error(f"unknown shape names {sorted(unknown)}; have {[n for n, _, _ in SHAPES]}")
        shapes = tuple(row for row in SHAPES if row[0] in wanted)
    run_bench(
        args.device,
        warmup=args.warmup,
        timed=args.timed,
        dps_steps=args.dps_steps,
        n_samples=args.n_samples,
        shapes=shapes,
        out_dir=Path(args.out) if args.out else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
