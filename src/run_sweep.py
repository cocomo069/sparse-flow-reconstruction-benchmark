"""The experiment runner.

This is the module that produces every number in the results, so its three contracts matter
more than its features.

**Idempotence.** A cell is finished when both of its result JSONs exist in
``results/rows/``. Re-running a finished cell recomputes nothing and rewrites nothing:
the JSON files are immutable once written. ``results/results.csv`` is a derived
artefact, rebuilt from the JSONs by ``src.collect_results``; nothing ever appends to it
(concurrent appends corrupt a CSV on Windows).

**Resumability.** An interrupted sweep loses at most the single cell that was in flight.
Both rows of a cell are written after the whole cell succeeds, and every trained artefact
is keyed by ``train_hash`` with a ``done`` marker, so a model that already exists is
loaded rather than retrained.

**Honest failure.** A cell that raises writes ``results/failed/<run_id>.json`` with the
exception and traceback, and the sweep moves on. A silently missing row would become a
silently missing point on a degradation curve, which is worse than a visible failure.

Usage::

    python -m src.run_sweep --sweep configs/sweeps/S0_smoke.yaml --device cpu --workers 4
    python -m src.run_sweep --sweep configs/sweeps/S5_diffusion_eval.yaml --device cuda \
        --workers 1 --max-gpu-hours 18.9
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import dataclasses
import itertools
import json
import logging
import multiprocessing as mp
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml

from src import paths, registry
from src.config import RunConfig, canonical_json, config_hash, derived_seed
from src.datasets import get_split, load_dataset
from src.evaluate import evaluate_prediction, metric_pod
from src.linear.pod import get_pod
from src.sensors import dropout_mask, make_sensor_set, measure, moving_sensor_sets

log = logging.getLogger(__name__)

ROWS_DIR: Path = paths.ROWS
RUNS_DIR: Path = paths.RUNS
FAILED_DIR: Path = paths.FAILED
TRAININGS_DIR: Path = paths.RESULTS / "trainings"

GPU_HARD_CAP_HOURS: float = 20.0
"""the ledger is 18.9 h against a 20 h cap."""

# --------------------------------------------------------------------------------------
# Where a sweep writes
# --------------------------------------------------------------------------------------
# Production sweeps write into results/{rows,runs,failed,trainings}. A sweep may declare
# its own output root instead, and S0 does: its cells run tiny models on the synthetic
# fixture, so they are diagnostics, not results, and they must never reach results.csv or
# collide with a production sweep writing the same tree. Everything below goes through the
# accessor functions rather than the module constants, so a redirect is honoured everywhere
# including inside a spawned worker.

_OUTPUT_ROOT: Path | None = None


def set_output_root(root: Path | str | None) -> None:
    """Redirect this process's rows/runs/failed/trainings under ``root``.

    ``None`` restores the production tree. A relative path is taken relative to
    ``results``, so a sweep only has to say ``results_dir: smoke``.
    """
    global _OUTPUT_ROOT
    if root is None:
        _OUTPUT_ROOT = None
        return
    path = Path(root)
    _OUTPUT_ROOT = path if path.is_absolute() else (paths.RESULTS / path)


def output_root() -> Path:
    """The results tree this process writes into."""
    return paths.RESULTS if _OUTPUT_ROOT is None else _OUTPUT_ROOT


def rows_dir() -> Path:
    return ROWS_DIR if _OUTPUT_ROOT is None else _OUTPUT_ROOT / "rows"


def runs_dir() -> Path:
    return RUNS_DIR if _OUTPUT_ROOT is None else _OUTPUT_ROOT / "runs"


def failed_dir() -> Path:
    return FAILED_DIR if _OUTPUT_ROOT is None else _OUTPUT_ROOT / "failed"


def trainings_dir() -> Path:
    return TRAININGS_DIR if _OUTPUT_ROOT is None else _OUTPUT_ROOT / "trainings"


def run_artifact_dir(run_id: str, create: bool = False) -> Path:
    """``<output root>/runs/<run_id>``."""
    d = runs_dir() / run_id
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d

_BLOCK_CONTROL_KEYS: frozenset[str] = frozenset(
    {"stage", "priority", "notes", "expect_fail", "n_repeat"}
)
_SEMANTIC_FIELDS: tuple[str, ...] = tuple(f.name for f in dataclasses.fields(RunConfig))


# ======================================================================================
# Sweep files
# ======================================================================================


@dataclasses.dataclass(frozen=True)
class SweepItem:
    """One unit of work: either evaluate a cell or train the artefact a cell needs."""

    cfg: RunConfig
    stage: str = "eval"          # 'eval' | 'train'
    priority: int = 0
    notes: str = ""
    expect_fail: bool = False

    @property
    def run_id(self) -> str:
        return config_hash(self.cfg)

    def describe(self) -> str:
        c = self.cfg
        return (
            f"{self.stage:<5} {c.dataset:<10} {c.method:<12} p={c.p:<4} "
            f"{c.placement}/{c.placement_seed} noise={c.noise_pct}{c.noise_model[:1]}/{c.noise_seed} "
            f"drop={c.dropout_pct} moving={int(c.moving)} -> {self.run_id}"
        )


@dataclasses.dataclass(frozen=True)
class Sweep:
    """A parsed sweep YAML."""

    name: str
    path: Path
    items: tuple[SweepItem, ...]
    device_hint: str | None = None
    default_priority: int = 0
    results_dir: str | None = None
    """Own output tree under ``results``, or None for the production tree."""

    @property
    def train_items(self) -> tuple[SweepItem, ...]:
        return tuple(i for i in self.items if i.stage == "train")

    @property
    def eval_items(self) -> tuple[SweepItem, ...]:
        return tuple(i for i in self.items if i.stage == "eval")

    @property
    def select_items(self) -> tuple[SweepItem, ...]:
        return tuple(i for i in self.items if i.stage == "select")


#: Placements that ignore their seed, so two cells differing only in it are one cell.
DETERMINISTIC_PLACEMENTS: frozenset[str] = frozenset({"qr", "uniform"})


def canonicalise(cfg: RunConfig) -> RunConfig:
    """Normalise a config so that two spellings of the same experiment share a ``run_id``.

    Three fields are inert under certain settings, and leaving them free would run the same
    computation several times under different identities:

    * ``noise_seed`` when ``noise_pct == 0`` and the noise is Gaussian:
      "noise seed variation is skipped automatically ... the expander de-duplicates
      hashes"). The ``outlier2`` model still draws from the RNG at zero Gaussian noise, so
      it is deliberately excluded.
    * ``dropout_seed`` when ``dropout_pct == 0``: no sensor is dropped, so nothing is drawn.
    * ``placement_seed`` for the deterministic placements (QR and the uniform grid), which
      never look at it.

    The method's ``default_variant`` is merged here too, so a sweep that relies on the
    default and one that states it explicitly produce the same row.
    """
    cfg = registry.apply_default_variant(cfg)
    changes: dict[str, Any] = {}
    # Fully periodic datasets use the circular-padding diffusion model. Rewriting the train
    # variant here, before hashing, gives every such cell (training, selection, evaluation) a
    # new run_id and a new train_hash, so no row produced by the old zero-padded model can be
    # mistaken for a finished cell of the corrected one.
    if (cfg.dataset in CIRCULAR_PAD_DATASETS
            and registry.spec(cfg.method).family == DIFFUSION_FAMILY
            and str((cfg.variant or {}).get("train_variant", "default")) == "default"):
        cfg = cfg.replace(variant={**cfg.variant, "train_variant": "circ"})
    if cfg.noise_pct == 0.0 and cfg.noise_model == "gaussian" and cfg.noise_seed != 0:
        changes["noise_seed"] = 0
    if cfg.dropout_pct == 0.0 and cfg.dropout_seed != 0:
        changes["dropout_seed"] = 0
    if cfg.placement in DETERMINISTIC_PLACEMENTS and cfg.placement_seed != 0:
        changes["placement_seed"] = 0
    return cfg.replace(**changes) if changes else cfg


def _as_list(value: Any) -> list[Any]:
    """Sweep grammar: a list is a sweep axis, anything else is a single value.

    A ``variant`` written as a mapping is one value, not an axis; write a list of mappings
    to sweep over variants.
    """
    if isinstance(value, list):
        return list(value)
    return [value]


def _expand_block(block: dict[str, Any], defaults: dict[str, Any], sweep_priority: int) -> list[SweepItem]:
    merged: dict[str, Any] = {**defaults, **block}
    stage = str(merged.pop("stage", "eval"))
    priority = int(merged.pop("priority", sweep_priority))
    notes = str(merged.pop("notes", ""))
    expect_fail = bool(merged.pop("expect_fail", False))
    for key in _BLOCK_CONTROL_KEYS:
        merged.pop(key, None)

    unknown = set(merged) - set(_SEMANTIC_FIELDS)
    if unknown:
        raise ValueError(
            f"sweep block has keys that are not RunConfig fields: {sorted(unknown)}"
        )
    if stage not in ("eval", "train", "select"):
        raise ValueError(
            f"sweep block stage must be 'eval', 'train' or 'select', got {stage!r}"
        )

    names = sorted(merged)
    axes = [_as_list(merged[name]) for name in names]
    items: list[SweepItem] = []
    for combo in itertools.product(*axes) if axes else [()]:
        fields = dict(zip(names, combo))
        cfg = canonicalise(RunConfig(**fields))
        items.append(
            SweepItem(cfg=cfg, stage=stage, priority=priority, notes=notes, expect_fail=expect_fail)
        )
    return items


def load_sweep(yaml_path: Path | str) -> Sweep:
    """Parse a sweep YAML into de-duplicated :class:`SweepItem` objects.

    De-duplication is by ``(stage, run_id)`` with first occurrence kept, which is what
    makes the initial rule work automatically: a block that varies ``noise_seed`` at
    ``noise_pct = 0`` with Gaussian noise produces identical configs (the seed changes no
    reading), so the extra seeds collapse to one cell instead of running three times.
    """
    path = Path(yaml_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")

    defaults = dict(raw.get("defaults") or {})
    blocks = raw.get("blocks") or []
    if not isinstance(blocks, list):
        raise ValueError(f"{path}: 'blocks' must be a list")
    sweep_priority = int(raw.get("priority", 0))
    expect_fail_methods = set(raw.get("expect_fail") or [])

    seen: set[tuple[str, str]] = set()
    items: list[SweepItem] = []
    for i, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise ValueError(f"{path}: block {i} must be a mapping")
        for item in _expand_block(block, defaults, sweep_priority):
            if item.cfg.method in expect_fail_methods:
                item = dataclasses.replace(item, expect_fail=True)
            key = (item.stage, item.run_id)
            if key in seen:
                continue
            seen.add(key)
            items.append(item)

    return Sweep(
        name=str(raw.get("name", path.stem)),
        path=path,
        items=tuple(items),
        device_hint=raw.get("device"),
        default_priority=sweep_priority,
        results_dir=raw.get("results_dir"),
    )


def expand_sweep(yaml_path: Path | str) -> list[RunConfig]:
    """The evaluation cells of a sweep, in order."""
    return [item.cfg for item in load_sweep(yaml_path).eval_items]


# ======================================================================================
# Result identity and files
# ======================================================================================


def row_path(run_id: str, leray: int, root: Path | None = None) -> Path:
    base = rows_dir() if root is None else Path(root) / "results" / "rows"
    return base / f"{run_id}_leray{leray}.json"


def is_done(cfg: RunConfig, root: Path | None = None) -> bool:
    """True when both result rows of ``cfg`` already exist.

    The method's ``default_variant`` is merged first, exactly as ``run_one`` does, so that
    ``is_done`` and ``run_one`` can never disagree about which file a config maps to.
    """
    cfg = canonicalise(cfg)
    # Resolve zeta = 'auto' exactly as run_one does, or an auto cell hashes with the literal
    # 'auto' and always looks unfinished in a dry run (it is skipped correctly at run time).
    try:
        cfg = resolve_auto_zeta(cfg)
    except SelectionMissing:
        return False
    run_id = config_hash(cfg)
    return all(row_path(run_id, leray, root).exists() for leray in (0, 1))


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True, indent=2)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def _jsonable(value: Any) -> Any:
    """Coerce a method's ``extra`` payload into something JSON can hold."""
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def _f(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


# ======================================================================================
# Failure records
# ======================================================================================


def write_failure(cfg: RunConfig, stage: str, exc: BaseException, device: str) -> Path:
    """Record a failed cell and return the path of the record."""
    failed = failed_dir()
    failed.mkdir(parents=True, exist_ok=True)
    run_id = config_hash(cfg)
    path = failed / f"{run_id}.json"
    _atomic_write_json(
        path,
        {
            "run_id": run_id,
            "stage": stage,
            "timestamp": _now(),
            "code_version": paths.version(),
            "device": device,
            "config": _jsonable(cfg.to_dict()),
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "traceback": "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            ),
        },
    )
    log.error("run %s (%s/%s) FAILED: %s: %s", run_id, cfg.dataset, cfg.method,
              type(exc).__name__, exc)
    return path


def clear_failure(cfg: RunConfig) -> None:
    """Remove the failure record of ``cfg`` once that exact cell succeeds.

    This is the only delete in the runner, and it only ever removes the one file whose
    name is the succeeding cell's own ``run_id``. Nothing here deletes a result row, a run
    artefact, or a record written by another sweep.
    """
    path = failed_dir() / f"{config_hash(cfg)}.json"
    if path.exists():
        try:
            path.unlink()
        except OSError:  # pragma: no cover - another process got there first
            pass


# ======================================================================================
# The GPU ledger
# ======================================================================================


def record_training_cost(
    cfg: RunConfig,
    train_hash: str,
    wall_s: float,
    device: str,
    artefact_dir: Path | None,
    n_params: int = 0,
) -> None:
    """Write ``results/trainings/<train_hash>.json`` once, the first time it is trained.

    The CSV's ``train_wall_s`` is per-run (0 when the artefact was cached), so the total
    cost of a model that serves many evaluation cells would otherwise be attributed either
    zero times or many times. This file is the single place it is attributed once, and it
    is what ``scripts/budget_report.py`` sums.
    """
    trainings = trainings_dir()
    trainings.mkdir(parents=True, exist_ok=True)
    path = trainings / f"{train_hash}.json"
    if path.exists():
        return
    _atomic_write_json(
        path,
        {
            "train_hash": train_hash,
            "method": cfg.method,
            "family": registry.spec(cfg.method).family,
            "dataset": cfg.dataset,
            "device": device,
            "train_wall_s": float(wall_s),
            "train_gpu_s": float(wall_s) if str(device).startswith("cuda") else 0.0,
            "n_params": int(n_params),
            "artefact_dir": None if artefact_dir is None else str(artefact_dir),
            "timestamp": _now(),
            "code_version": paths.version(),
        },
    )


def ledger_gpu_hours() -> dict[str, float]:
    """GPU hours already spent, split into training and inference.

    Inference GPU seconds are reconstructed as ``infer_s_per_snap * n_test`` over the rows
    whose ``infer_device`` is CUDA, counting each ``run_id`` once (the two ``leray`` rows
    of a cell describe the same inference).
    """
    train_s = 0.0
    trainings = trainings_dir()
    if trainings.exists():
        for path in sorted(trainings.glob("*.json")):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            train_s += float(rec.get("train_gpu_s", 0.0) or 0.0)

    infer_s = 0.0
    seen: set[str] = set()
    rows = rows_dir()
    if rows.exists():
        for path in sorted(rows.glob("*_leray0.json")):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            rid = str(rec.get("run_id", path.stem))
            if rid in seen or not str(rec.get("infer_device", "")).startswith("cuda"):
                continue
            seen.add(rid)
            infer_s += _f(rec.get("infer_s_per_snap")) * _f(rec.get("n_test"))

    infer_s = 0.0 if not np.isfinite(infer_s) else infer_s
    return {
        "train_h": train_s / 3600.0,
        "infer_h": infer_s / 3600.0,
        "total_h": (train_s + infer_s) / 3600.0,
    }


# ======================================================================================
# Guidance-strength selection (Axis Z, on the validation split)
# ======================================================================================
#
# Gappy POD gets a GCV-tuned ridge and the shallow decoder gets early stopping on the
# validation split, so the guided sampler gets a validation-tuned guidance scale. Either
# every method is tuned by the same standard or the comparison is not controlled, and that
# is the central methodological point of this benchmark: it has to hold for our own generative method
# too. An oracle test on a 16-dimensional Gaussian with a closed-form posterior measured
# the initial default zeta = 1.0 at 34 % posterior-mean error against 6.6 % at zeta = 0.06,
# so the default is deep in the saturated regime and selecting it is not optional.

ZETA_SELECTION_NAME: str = "zeta_selection.json"
#: The sensor budget at which zeta is selected (the `stage: select` blocks of S5).
ZETA_SELECT_P: int = 32
DIFFUSION_FAMILY: str = "diffusion"
#: Datasets periodic on both axes, whose diffusion model must use circular padding.
CIRCULAR_PAD_DATASETS: frozenset[str] = frozenset({"kolm_re40"})


class SelectionMissing(RuntimeError):
    """A cell asks for the selected guidance strength before the selection stage has run."""


def zeta_selection_path() -> Path:
    return output_root() / ZETA_SELECTION_NAME


def load_zeta_selection() -> dict[str, Any]:
    path = zeta_selection_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def write_zeta_selection() -> dict[str, Any]:
    """Pick the validation-optimal zeta per dataset from the ``select`` stage's own rows.

    Only rows on a validation split, from a diffusion method, with ``leray = 0``, are
    considered; the winner is the smallest ``rel_l2_mean``. The whole curve is kept next to
    the winner so a report can show that the minimum was actually bracketed.
    """
    curves: dict[str, list[dict[str, float]]] = {}
    rows = rows_dir()
    if rows.exists():
        for path in sorted(rows.glob("*_leray0.json")):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            # Plain DPS rows only: diff_phys cells on the validation split (S8) share the data
            # zeta but add a physics term, and pooling them put duplicate points on the curve.
            if rec.get("family") != DIFFUSION_FAMILY or rec.get("method") != "diff_dps":
                continue
            if not str(rec.get("eval_split", "")).startswith("val"):
                continue
            # Only the operating point is selected at the baseline budget. Validation rows at
            # other sensor counts (a sensitivity check of zeta against p) must not be pooled
            # into the same curve, or the minimum would be taken across different problems.
            if int(rec.get("p", 0) or 0) != ZETA_SELECT_P:
                continue
            zeta = _f(rec.get("zeta"))
            err = _f(rec.get("rel_l2_mean"))
            if not (np.isfinite(zeta) and np.isfinite(err)):
                continue
            curves.setdefault(str(rec.get("dataset")), []).append(
                {"zeta": zeta, "rel_l2_mean": err, "run_id": str(rec.get("run_id")),
                 "n_test": int(rec.get("n_test", 0) or 0), "p": int(rec.get("p", 0) or 0)}
            )

    selection: dict[str, Any] = {"generated": _now(), "code_version": paths.version(),
                                 "criterion": "min rel_l2_mean of the ensemble mean on the "
                                              "validation split, leray = 0",
                                 "datasets": {}}
    for dataset, curve in curves.items():
        curve.sort(key=lambda r: r["zeta"])
        best = min(curve, key=lambda r: r["rel_l2_mean"])
        # A minimum at either end of the grid is not a minimum, only the edge of what was
        # tried. The first selection run on 2026-10-02 picked the largest zeta on all three
        # datasets with the error still falling steeply, and the headline cells started
        # anyway. Record whether the minimum was bracketed so resolve_auto_zeta can refuse.
        bracketed = len(curve) >= 3 and curve[0] is not best and curve[-1] is not best
        selection["datasets"][dataset] = {"zeta": best["zeta"], "curve": curve,
                                          "best_run_id": best["run_id"],
                                          "bracketed": bool(bracketed)}
        log.info("zeta selection: %s -> %g (rel_l2 %.4g over %d points)%s",
                 dataset, best["zeta"], best["rel_l2_mean"], len(curve),
                 "" if bracketed else "  NOT BRACKETED: extend the grid")
    if selection["datasets"]:
        _atomic_write_json(zeta_selection_path(), selection)
    else:
        log.warning("zeta selection: no validation diffusion rows found, nothing written")
    return selection


def resolve_auto_zeta(cfg: RunConfig) -> RunConfig:
    """Replace ``variant['zeta'] == 'auto'`` by the value chosen on the validation split.

    Resolution happens before hashing, so the ``run_id`` and the ``zeta`` column both carry
    the concrete number: a row never says "auto", and re-running the same sweep after the
    selection file changes produces a different, clearly separate cell rather than quietly
    overwriting the old one.
    """
    if str(cfg.variant.get("zeta", "")) != "auto":
        return cfg
    selection = load_zeta_selection()
    entry = (selection.get("datasets") or {}).get(cfg.dataset)
    if entry is None:
        raise SelectionMissing(
            f"cell asks for zeta='auto' on {cfg.dataset!r} but {zeta_selection_path()} has "
            "no entry for it: run the `stage: select` blocks of the sweep first "
            "(python -m src.run_sweep --sweep configs/sweeps/S5_diffusion_eval.yaml "
            "--priority 0)"
        )
    if not entry.get("bracketed", False):
        raise SelectionMissing(
            f"zeta selection for {cfg.dataset!r} picked {entry['zeta']} at the edge of its "
            f"grid, so the validation minimum was not bracketed: extend the `stage: select` "
            f"grid in S5_diffusion_eval.yaml before running headline cells"
        )
    return cfg.replace(variant={**cfg.variant, "zeta": float(entry["zeta"])})


# ======================================================================================
# Running one cell
# ======================================================================================


def set_torch_threads(n: int) -> None:
    """Cap the intra-op thread pool.

    Torch defaults to one thread per logical core. On the small grids of this benchmark
    (16 x 24 up to 64 x 192) that oversubscribes badly: the smoke U-Net measured 0.14 s per
    training step at 4 threads and roughly 0.7 s at the 12-thread default, because the
    convolutions are far too small to amortise the fork/join. Capping it is worth several
    minutes on the S0 gate alone.
    """
    n = max(1, int(n))
    # SFR_MAX_THREADS is a hard ceiling set by whoever launches the job, so the machine
    # stays usable while a sweep runs. It wins over every internal default above.
    cap = os.environ.get("SFR_MAX_THREADS")
    if cap:
        n = max(1, min(n, int(cap)))
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    try:
        import torch

        torch.set_num_threads(n)
        torch.set_num_interop_threads(1)
    except Exception:  # pragma: no cover - interop threads can only be set once
        pass


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch always present in this project
        return "cpu"


def build_sensors(ds: Any, cfg: RunConfig, n_frames: int) -> tuple[Any, Any]:
    """``(base_sensor_set, sensor_sets_for_predict)`` for one cell.

    The QR and wall placements need a POD basis of at least ``p`` modes:
    ``r_place = p``). It is built from the same training block the method itself sees, so
    an Axis-T cell is internally consistent.
    """
    pod = None
    if cfg.placement in ("qr", "wall"):
        pod = get_pod(ds, r_max=max(int(cfg.p), 1), n_train=cfg.n_train)
    base = make_sensor_set(cfg.placement, ds, int(cfg.p), int(cfg.placement_seed), pod=pod)
    if not cfg.moving:
        return base, base
    if not registry.spec(cfg.method).supports_moving:
        raise ValueError(
            f"method {cfg.method!r} is a per-sensor-set specialist and is not defined for "
            "moving sensors reports it as 'not applicable')"
        )
    sets = moving_sensor_sets(base, ds, n_frames, seed=derived_seed(cfg, "moving"))
    return base, sets


def run_one(
    cfg: RunConfig,
    device: str = "cpu",
    force: bool = False,
    save_samples: bool | None = None,
) -> dict[str, Any]:
    """Fit, predict, score and write both result rows of one cell.

    Returns a small status dict; the heavy content is on disk. Never raises for a method
    failure: the exception is recorded and reported through ``status='failed'``.
    """
    cfg = canonicalise(cfg)
    t_cell = time.perf_counter()
    try:
        cfg = resolve_auto_zeta(cfg)
    except SelectionMissing as exc:
        write_failure(cfg, "eval", exc, device)
        return {"run_id": config_hash(cfg), "status": "failed", "method": cfg.method,
                "dataset": cfg.dataset, "error": f"{type(exc).__name__}: {exc}",
                "wall_s": 0.0}
    run_id = config_hash(cfg)

    if not force and is_done(cfg):
        log.info("run %s (%s/%s p=%d) already complete, skipping", run_id, cfg.dataset,
                 cfg.method, cfg.p)
        return {"run_id": run_id, "status": "skipped", "method": cfg.method,
                "dataset": cfg.dataset, "wall_s": 0.0}

    try:
        return _run_one_inner(cfg, run_id, device, save_samples, t_cell)
    except BaseException as exc:  # noqa: BLE001 - the whole point is to record anything
        if isinstance(exc, KeyboardInterrupt):
            raise
        write_failure(cfg, "eval", exc, device)
        return {
            "run_id": run_id,
            "status": "failed",
            "method": cfg.method,
            "dataset": cfg.dataset,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_s": time.perf_counter() - t_cell,
        }


def _run_one_inner(
    cfg: RunConfig,
    run_id: str,
    device: str,
    save_samples: bool | None,
    t_cell: float,
) -> dict[str, Any]:
    spec = registry.spec(cfg.method)
    cls = registry.get(cfg.method)

    # ``load_dataset`` caches per process and hands back a shared, read-only FlowDataset,
    # and ``get_split`` returns a *view* into ``ds.fluct`` for a contiguous split. The
    # truth array is handed to methods and to the scorer, so it is copied here: one 16 MB
    # copy per cell against the risk of a method writing through the view and silently
    # corrupting the dataset for every later cell in the same worker.
    ds = load_dataset(cfg.dataset)
    truth = get_split(ds, cfg.eval_split)
    idx = np.asarray(ds.splits[cfg.eval_split], dtype=np.int64)
    if cfg.n_eval is not None:
        truth = truth[: cfg.n_eval]
        idx = idx[: cfg.n_eval]
    truth = np.array(truth, dtype=np.float32, copy=True)
    n_test = int(truth.shape[0])

    base_ss, ss = build_sensors(ds, cfg, n_frames=n_test)
    p_eff = int(base_ss.p)

    y = measure(ds, truth, ss, cfg.noise_pct, cfg.noise_model, cfg.noise_seed, idx)
    keep = dropout_mask(p_eff, float(cfg.dropout_pct) / 100.0, int(cfg.dropout_seed), idx)

    was_cached = registry.artefact_is_complete(cfg)
    method = cls()
    t0 = time.perf_counter()
    method.fit(ds, cfg, base_ss, device)
    train_wall_s = 0.0 if was_cached else (time.perf_counter() - t0)

    train_hash = registry.artefact_train_hash(cfg)
    if not was_cached and train_hash is not None and spec.model_subdir is not None:
        record_training_cost(
            cfg,
            train_hash,
            train_wall_s,
            device,
            registry.artefact_dir(cfg),
            n_params=int(getattr(method, "n_params", 0) or 0),
        )

    pred = method.predict(y, keep, ss, idx)
    pred.check_shapes(ds.Ny, ds.Nx)

    if save_samples is None:
        save_samples = spec.family == "diffusion" and cfg.eval_split == "test_diff"

    run_dir = run_artifact_dir(run_id, create=True)
    row_raw, row_leray = evaluate_prediction(
        pred=pred,
        truth_n=truth,
        ds=ds,
        pod=metric_pod(ds),
        cfg=cfg,
        snapshot_idx=idx,
        run_dir=run_dir,
        save_samples=bool(save_samples),
    )

    extra = {**dict(getattr(method, "extra", {}) or {}), **dict(pred.extra or {})}
    identity = {
        "run_id": run_id,
        "timestamp": _now(),
        "code_version": paths.version(),
        "dataset": cfg.dataset,
        "method": cfg.method,
        "variant_json": canonical_json(cfg.variant),
        "p": int(cfg.p),
        "p_effective": p_eff,
        "placement": cfg.placement,
        "placement_seed": int(cfg.placement_seed),
        "noise_pct": float(cfg.noise_pct),
        "noise_model": cfg.noise_model,
        "noise_seed": int(cfg.noise_seed),
        "dropout_pct": float(cfg.dropout_pct),
        "dropout_seed": int(cfg.dropout_seed),
        "moving": int(bool(cfg.moving)),
        "train_seed": int(cfg.train_seed),
        "n_train": -1 if cfg.n_train is None else int(cfg.n_train),
        "history": int(cfg.history),
        "eval_split": cfg.eval_split,
        "n_test": n_test,
        "family": spec.family,
        "rank_r": _f(extra.get("r", extra.get("rank_r", float("nan")))),
        "lambda_ridge": _f(extra.get("lambda_ridge", float("nan"))),
        "kappa_theta": _f(extra.get("kappa_theta", float("nan"))),
        "n_params": int(pred.n_params or 0),
        "train_gpu_s": float(train_wall_s) if str(device).startswith("cuda") else 0.0,
        "train_wall_s": float(train_wall_s),
        "train_device": str(device),
        "train_hash": "" if train_hash is None else train_hash,
        "train_cached": int(bool(was_cached)),
        "infer_s_per_snap": float(pred.infer_s_per_snap),
        "infer_device": str(pred.infer_device),
        "ens_size": int(extra.get("ens_size", 1) or 1),
        "sample_steps": int(extra.get("sample_steps", 0) or 0),
        "guidance": str(extra.get("guidance", "")),
        "zeta": _f(extra.get("zeta", float("nan"))),
        "zeta_phys": _f(extra.get("zeta_phys", float("nan"))),
        "eta": _f(extra.get("eta", float("nan"))),
        "notes": "",
        "extra": _jsonable(extra),
    }

    for leray, metrics_row in ((0, row_raw), (1, row_leray)):
        payload = {**identity, "leray": int(leray), **metrics_row}
        _atomic_write_json(row_path(run_id, leray), payload)

    clear_failure(cfg)
    wall = time.perf_counter() - t_cell
    log.info(
        "run %s %s/%s p=%d done in %.1fs: rel_l2=%.4g (raw) %.4g (leray)",
        run_id, cfg.dataset, cfg.method, cfg.p, wall,
        row_raw["rel_l2_mean"], row_leray["rel_l2_mean"],
    )
    return {
        "run_id": run_id,
        "status": "ok",
        "method": cfg.method,
        "dataset": cfg.dataset,
        "wall_s": wall,
        "rel_l2_mean": row_raw["rel_l2_mean"],
        "train_wall_s": float(train_wall_s),
        "infer_s_per_snap": float(pred.infer_s_per_snap),
        "n_test": n_test,
        "gpu_s": (float(train_wall_s) + float(pred.infer_s_per_snap) * n_test)
        if str(device).startswith("cuda")
        else 0.0,
    }


def train_one(cfg: RunConfig, device: str = "cpu", force: bool = False) -> dict[str, Any]:
    """Execute an explicit ``stage: train`` item (diffusion and the operator generalists).

    Two shapes of trainer are supported, both keyed by ``train_hash`` and both skipped when
    the ``done`` marker exists:

    * a dedicated function, declared by the method's spec (``train_ddpm`` for diffusion,
      which must never be started implicitly inside an evaluation sweep);
    * the method's own ``fit``, for the operator generalists, whose ``fit`` trains through
      ``train_operator`` and caches. Running it here, serially, keeps the GPU queue serial
      and stops N evaluation cells from each thinking they should train the same model.
    """
    cfg = canonicalise(cfg)
    spec = registry.spec(cfg.method)
    th = registry.artefact_train_hash(cfg)
    t0 = time.perf_counter()

    if not force and registry.artefact_is_complete(cfg):
        log.info("artefact %s for %s/%s already complete, skipping training",
                 th, cfg.dataset, cfg.method)
        return {"run_id": config_hash(cfg), "status": "skipped", "stage": "train",
                "method": cfg.method, "dataset": cfg.dataset, "wall_s": 0.0, "gpu_s": 0.0}

    try:
        ds = load_dataset(cfg.dataset)
        if spec.trainer is not None:
            out_dir = registry.run_trainer(cfg, ds, device)
        elif spec.model_subdir is not None:
            base_ss, _ = build_sensors(ds, cfg, n_frames=1)
            method = registry.get(cfg.method)()
            method.fit(ds, cfg, base_ss, device)
            out_dir = registry.artefact_dir(cfg)
        else:
            raise registry.MethodUnavailable(
                f"method {cfg.method!r} has no trained artefact, so it has no train stage"
            )
        wall = time.perf_counter() - t0
        if th is not None:
            record_training_cost(cfg, th, wall, device, out_dir)
        clear_failure(cfg)
        log.info("trained %s/%s (%s) in %.1fs -> %s", cfg.dataset, cfg.method, th, wall, out_dir)
        return {"run_id": config_hash(cfg), "status": "ok", "stage": "train",
                "method": cfg.method, "dataset": cfg.dataset, "wall_s": wall,
                "gpu_s": wall if str(device).startswith("cuda") else 0.0}
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        write_failure(cfg, "train", exc, device)
        return {"run_id": config_hash(cfg), "status": "failed", "stage": "train",
                "method": cfg.method, "dataset": cfg.dataset,
                "error": f"{type(exc).__name__}: {exc}",
                "wall_s": time.perf_counter() - t0, "gpu_s": 0.0}


# ======================================================================================
# Worker entry point (spawn-safe)
# ======================================================================================


def _worker(payload: tuple[dict[str, Any], str, bool, int, str | None]) -> dict[str, Any]:
    """Top-level so that ``spawn`` can pickle it, Windows).

    A spawned worker starts from a fresh import, so the parent's output-root redirect has
    to travel in the payload; otherwise a smoke sweep's workers would write into the
    production results tree.
    """
    cfg_dict, device, force, threads, out_root = payload
    set_torch_threads(threads)
    set_output_root(out_root)
    return run_one(RunConfig.from_dict(cfg_dict), device=device, force=force)


# ======================================================================================
# CLI
# ======================================================================================


def _filter_items(
    items: Iterable[SweepItem],
    priority: int | None,
    only: Sequence[str] | None,
    datasets: Sequence[str] | None,
) -> list[SweepItem]:
    out = []
    for item in items:
        if priority is not None and item.priority > priority:
            continue
        if only and item.cfg.method not in only:
            continue
        if datasets and item.cfg.dataset not in datasets:
            continue
        out.append(item)
    return out


def _summarise(results: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    for r in results:
        counts[r.get("status", "failed")] = counts.get(r.get("status", "failed"), 0) + 1
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.run_sweep",
        description="Run a sweep of benchmark cells, idempotently and resumably.",
    )
    parser.add_argument("--sweep", required=True, type=Path, help="path to a sweep YAML")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--workers", type=int, default=1,
                        help="CPU worker processes; forced to 1 on cuda (4 GB card)")
    parser.add_argument("--force", action="store_true", help="recompute finished cells")
    parser.add_argument("--dry-run", action="store_true", help="print the cells and exit")
    parser.add_argument("--max-gpu-hours", type=float, default=None,
                        help=f"stop once the GPU ledger reaches this (cap {GPU_HARD_CAP_HOURS} h)")
    parser.add_argument("--priority", type=int, default=None,
                        help="run only items with priority <= this (P0=0, P1=1, P2=2)")
    parser.add_argument("--only", default=None, help="comma-separated method keys")
    parser.add_argument("--datasets", default=None, help="comma-separated dataset names")
    parser.add_argument("--limit", type=int, default=None, help="stop after N items")
    parser.add_argument("--reverse", action="store_true",
                        help="run the evaluation cells in reverse order, so a second process "
                             "can work the same list from the other end (each cell is skipped "
                             "once done, so the two meet in the middle)")
    parser.add_argument("--results-dir", default=None,
                        help="write rows/runs/failed/trainings under this directory "
                             "instead of results (relative paths are under results); "
                             "overrides the sweep's own `results_dir` key")
    parser.add_argument("--no-collect", action="store_true",
                        help="do not rebuild results.csv at the end")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    paths.ensure_dirs()

    device = _resolve_device(args.device)
    workers = 1 if str(device).startswith("cuda") else max(1, int(args.workers))
    set_torch_threads(max(1, (os.cpu_count() or 4) // workers))

    sweep = load_sweep(args.sweep)
    set_output_root(args.results_dir if args.results_dir is not None else sweep.results_dir)
    if _OUTPUT_ROOT is not None:
        log.info("sweep %s writes to its own results tree at %s", sweep.name, _OUTPUT_ROOT)

    only = [s.strip() for s in args.only.split(",")] if args.only else None
    dsets = [s.strip() for s in args.datasets.split(",")] if args.datasets else None

    train_items = _filter_items(sweep.train_items, args.priority, only, dsets)
    select_items = _filter_items(sweep.select_items, args.priority, only, dsets)
    eval_items = _filter_items(sweep.eval_items, args.priority, only, dsets)
    if args.limit is not None:
        eval_items = eval_items[: args.limit]

    todo = [i for i in eval_items if args.force or not is_done(i.cfg)]
    if args.reverse:
        todo = todo[::-1]
    log.info(
        "sweep %s: %d train, %d select, %d eval cells (%d already complete), device=%s",
        sweep.name, len(train_items), len(select_items), len(eval_items),
        len(eval_items) - len(todo), device,
    )
    unavail = registry.unavailable()
    for key, why in unavail.items():
        log.warning("method %s is unavailable: %s", key, why)

    if args.dry_run:
        for item in train_items + select_items + eval_items:
            state = "done" if (item.stage == "eval" and is_done(item.cfg)) else "todo"
            log.info("  [%s] %s%s", state, item.describe(),
                     " (expected failure)" if item.expect_fail else "")
        ledger = ledger_gpu_hours()
        log.info("GPU ledger so far: %.2f h train + %.2f h infer = %.2f h",
                 ledger["train_h"], ledger["infer_h"], ledger["total_h"])
        return 0

    for d in (rows_dir(), runs_dir(), failed_dir(), trainings_dir()):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    expected_fail_keys = {i.run_id for i in sweep.items if i.expect_fail}
    budget_stop = False

    # -- training stage, always serial (one GPU job at a time ---------
    # Nothing else runs alongside it, so it gets more threads than a pool worker would,
    # capped at 6 because the grids here are too small to scale past that.
    if train_items:
        set_torch_threads(min(6, os.cpu_count() or 4))
    for item in train_items:
        if args.max_gpu_hours is not None and str(device).startswith("cuda"):
            spent = ledger_gpu_hours()["total_h"]
            if spent >= args.max_gpu_hours:
                log.warning("GPU budget reached (%.2f h >= %.2f h), stopping before %s",
                            spent, args.max_gpu_hours, item.describe())
                budget_stop = True
                break
        results.append(train_one(item.cfg, device=device, force=args.force))

    # -- selection stage: tune the guidance strength on the validation split ------------
    # It runs after training and before evaluation, because every headline diffusion cell
    # that writes zeta: auto reads the file this stage produces.
    if select_items and not budget_stop:
        set_torch_threads(max(1, (os.cpu_count() or 4) // max(1, args.workers)))
        for item in select_items:
            if args.force or not is_done(item.cfg):
                results.append(run_one(item.cfg, device=device, force=args.force))
        write_zeta_selection()

    # -- evaluation stage ----------------------------------------------------------------
    if not budget_stop:
        use_gpu = str(device).startswith("cuda")
        threads = max(1, (os.cpu_count() or 4) // workers)
        set_torch_threads(threads)
        if use_gpu and args.workers > 1:
            log.warning("--workers %d ignored: the GPU queue is serial", args.workers)

        if workers == 1:
            for item in todo:
                if args.max_gpu_hours is not None and use_gpu:
                    spent = ledger_gpu_hours()["total_h"]
                    if spent >= args.max_gpu_hours:
                        log.warning("GPU budget reached (%.2f h >= %.2f h), stopping",
                                    spent, args.max_gpu_hours)
                        budget_stop = True
                        break
                results.append(run_one(item.cfg, device=device, force=args.force))
        else:
            ctx = mp.get_context("spawn")
            root_arg = None if _OUTPUT_ROOT is None else str(_OUTPUT_ROOT)
            payloads = [(i.cfg.to_dict(), device, args.force, threads, root_arg) for i in todo]
            with futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                for res in pool.map(_worker, payloads):
                    results.append(res)

    counts = _summarise(results)
    failures = [r for r in results if r.get("status") == "failed"]
    unexpected = [r for r in failures if r["run_id"] not in expected_fail_keys]

    if not args.no_collect:
        try:
            from src.collect_results import collect

            df = collect(rows_dir(), output_root() / "results.csv")
            log.info("results.csv rebuilt: %d rows", len(df))
        except Exception as exc:  # noqa: BLE001
            log.error("collect_results failed: %s", exc)

    ledger = ledger_gpu_hours()
    log.info(
        "sweep %s finished in %.1f s: %d ok, %d skipped, %d failed (%d unexpected)",
        sweep.name, time.perf_counter() - t_start,
        counts.get("ok", 0), counts.get("skipped", 0), counts.get("failed", 0), len(unexpected),
    )
    for r in failures:
        tag = "expected" if r["run_id"] in expected_fail_keys else "UNEXPECTED"
        log.warning("  %s failure %s %s/%s: %s", tag, r["run_id"], r["dataset"],
                    r["method"], r.get("error"))
    log.info("GPU ledger: %.2f h train + %.2f h infer = %.2f h (planned total 18.9 h, cap %.1f h)",
             ledger["train_h"], ledger["infer_h"], ledger["total_h"], GPU_HARD_CAP_HOURS)

    if budget_stop:
        return 2
    return 1 if unexpected else 0


if __name__ == "__main__":
    raise SystemExit(main())
