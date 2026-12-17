"""GPU budget report: measured spend against the ledger.

The planned ledger (compute plan A, hours)::

    bench + smoke tests + debugging allowance      2.0
    diffusion training (kolm 2.2, piv 3.75, cyl 1.7) 7.6
    diffusion eval P0 (Axis P, 3 datasets)         1.3
    diffusion eval P1                              4.0
    deeponet + fno generalists + P1 extras + fno_spec 4.0
    ------------------------------------------------ 18.9   (hard cap 20.0)

Two sources feed the report and neither of them is the CSV's ``train_wall_s`` column,
which is per-run and reads 0 whenever an artefact was cached:

* ``results/trainings/<train_hash>.json``, written once per trained artefact by
  ``src.run_sweep``. This is where a training's cost is attributed exactly once, however
  many evaluation cells later reuse the model.
* ``results/rows/*_leray0.json``, whose ``infer_s_per_snap * n_test`` is the inference
  cost of a cell; the ``leray = 1`` row describes the same inference, so it is not counted
  twice.

Usage::

    python scripts/budget_report.py
    python scripts/budget_report.py --json results/budget.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

# Make `src.*` importable when this file is run directly as a script.
_CODE = Path(__file__).resolve().parents[1]
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

from src import paths  # noqa: E402

log = logging.getLogger(__name__)

PLAN_LEDGER: dict[str, float] = {
    "bench_smoke_debug": 2.0,
    "diffusion_train": 7.6,
    "diffusion_eval": 5.3,       # 1.3 (P0) + 4.0 (P1)
    "operators": 4.0,
}
PLAN_TOTAL_H: float = 18.9
HARD_CAP_H: float = 20.0

_LABELS: dict[str, str] = {
    "bench_smoke_debug": "bench + smoke + debugging",
    "diffusion_train": "diffusion training",
    "diffusion_eval": "diffusion evaluation",
    "operators": "deeponet / fno / fno_spec",
    "other": "other (unbudgeted)",
}

SYNTHETIC_DATASETS: frozenset[str] = frozenset({"synthetic"})
"""Anything on the synthetic fixture is smoke-test spend, not benchmark spend."""


def _bucket(family: str, dataset: str, stage: str) -> str:
    if dataset in SYNTHETIC_DATASETS:
        return "bench_smoke_debug"
    if family == "diffusion":
        return "diffusion_train" if stage == "train" else "diffusion_eval"
    if family == "operator":
        return "operators"
    return "other"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("skipping %s: %s", path.name, exc)
        return None


def gather(root: Path | None = None) -> dict[str, Any]:
    """Collect measured GPU seconds, bucketed by the initial ledger blocks."""
    results = paths.RESULTS if root is None else Path(root) / "results"
    trainings_dir = results / "trainings"
    rows_dir = results / "rows"

    buckets: dict[str, dict[str, float]] = {
        name: {"train_s": 0.0, "infer_s": 0.0, "n_train": 0.0, "n_cells": 0.0}
        for name in list(PLAN_LEDGER) + ["other"]
    }
    detail_train: list[dict[str, Any]] = []

    if trainings_dir.exists():
        for path in sorted(trainings_dir.glob("*.json")):
            rec = _read_json(path)
            if rec is None:
                continue
            gpu_s = float(rec.get("train_gpu_s", 0.0) or 0.0)
            bucket = _bucket(str(rec.get("family", "")), str(rec.get("dataset", "")), "train")
            buckets[bucket]["train_s"] += gpu_s
            buckets[bucket]["n_train"] += 1
            detail_train.append(
                {
                    "train_hash": rec.get("train_hash"),
                    "method": rec.get("method"),
                    "dataset": rec.get("dataset"),
                    "device": rec.get("device"),
                    "gpu_h": gpu_s / 3600.0,
                    "wall_h": float(rec.get("train_wall_s", 0.0) or 0.0) / 3600.0,
                }
            )

    seen: set[str] = set()
    detail_eval: dict[tuple[str, str], dict[str, float]] = {}
    if rows_dir.exists():
        for path in sorted(rows_dir.glob("*_leray0.json")):
            rec = _read_json(path)
            if rec is None:
                continue
            run_id = str(rec.get("run_id", path.stem))
            if run_id in seen:
                continue
            seen.add(run_id)
            family = str(rec.get("family", ""))
            dataset = str(rec.get("dataset", ""))
            bucket = _bucket(family, dataset, "eval")
            try:
                infer_s = float(rec.get("infer_s_per_snap", 0.0)) * float(rec.get("n_test", 0))
            except (TypeError, ValueError):
                infer_s = 0.0
            on_gpu = str(rec.get("infer_device", "")).startswith("cuda")
            buckets[bucket]["n_cells"] += 1
            if on_gpu:
                buckets[bucket]["infer_s"] += infer_s
                key = (str(rec.get("method", "")), dataset)
                slot = detail_eval.setdefault(key, {"gpu_h": 0.0, "cells": 0.0})
                slot["gpu_h"] += infer_s / 3600.0
                slot["cells"] += 1

    summary = {}
    total_h = 0.0
    for name, acc in buckets.items():
        used_h = (acc["train_s"] + acc["infer_s"]) / 3600.0
        total_h += used_h
        summary[name] = {
            "label": _LABELS[name],
            "budget_h": PLAN_LEDGER.get(name, 0.0),
            "used_h": used_h,
            "train_h": acc["train_s"] / 3600.0,
            "infer_h": acc["infer_s"] / 3600.0,
            "n_trainings": int(acc["n_train"]),
            "n_cells": int(acc["n_cells"]),
        }

    return {
        "buckets": summary,
        "total_used_h": total_h,
        "plan_total_h": PLAN_TOTAL_H,
        "hard_cap_h": HARD_CAP_H,
        "remaining_to_plan_h": PLAN_TOTAL_H - total_h,
        "remaining_to_cap_h": HARD_CAP_H - total_h,
        "trainings": detail_train,
        "eval_by_method": [
            {"method": m, "dataset": d, **v} for (m, d), v in sorted(detail_eval.items())
        ],
    }


def render(report: dict[str, Any]) -> str:
    """The human-readable table."""
    lines = [
        "GPU budget against",
        "=" * 74,
        f"{'block':<32}{'used h':>10}{'budget h':>10}{'left h':>10}{'cells':>7}{'train':>5}",
        "-" * 74,
    ]
    for name in list(PLAN_LEDGER) + ["other"]:
        b = report["buckets"][name]
        left = b["budget_h"] - b["used_h"]
        lines.append(
            f"{b['label']:<32}{b['used_h']:>10.3f}{b['budget_h']:>10.2f}"
            f"{left:>10.3f}{b['n_cells']:>7d}{b['n_trainings']:>5d}"
        )
    lines.append("-" * 74)
    lines.append(
        f"{'TOTAL':<32}{report['total_used_h']:>10.3f}{report['plan_total_h']:>10.2f}"
        f"{report['remaining_to_plan_h']:>10.3f}"
    )
    lines.append(
        f"{'hard cap':<32}{report['total_used_h']:>10.3f}{report['hard_cap_h']:>10.2f}"
        f"{report['remaining_to_cap_h']:>10.3f}"
    )
    if report["total_used_h"] > report["hard_cap_h"]:
        lines.append("")
        lines.append("!! OVER THE 20 h CAP: stop the GPU queue and re-plan")
    elif report["total_used_h"] > report["plan_total_h"]:
        lines.append("")
        lines.append("!! over the 18.9 h ledger but under the cap: only P1 items in ledger order")

    if report["trainings"]:
        lines += ["", "trained artefacts", "-" * 74]
        for t in report["trainings"]:
            lines.append(
                f"  {str(t['method']):<14}{str(t['dataset']):<12}{str(t['device']):<6}"
                f"gpu {t['gpu_h']:>7.3f} h   wall {t['wall_h']:>7.3f} h   {t['train_hash']}"
            )
    if report["eval_by_method"]:
        lines += ["", "GPU inference by (method, dataset)", "-" * 74]
        for e in report["eval_by_method"]:
            lines.append(
                f"  {e['method']:<14}{e['dataset']:<12}{e['gpu_h']:>8.3f} h over {int(e['cells'])} cells"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python scripts/budget_report.py",
        description="Report measured GPU spend against the ledger.",
    )
    parser.add_argument("--json", type=Path, default=None, help="also write the report as JSON")
    parser.add_argument("--root", type=Path, default=None, help="project root override")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    report = gather(args.root)
    sys.stdout.write(render(report) + "\n")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        log.info("wrote %s", args.json)
    return 0 if report["total_used_h"] <= report["hard_cap_h"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
