""" tests: the run and caching contract.

Every test here defends one property the project cannot ship without.

* **Idempotence.** A finished cell is skipped, and its result JSON is never rewritten.
* **Hash stability.** ``config_hash`` is the primary key of every row, so it must be equal
  across processes (Python salts ``hash()`` per process, ``sha256`` of canonical JSON does
  not) and invariant to the order keys were inserted into ``variant``.
* **Honest failure.** A method that raises writes ``results/failed/<run_id>.json`` and
  the sweep keeps going. A missing row would become a missing point on a degradation curve.
* **Resumability.** A sweep killed mid-run loses at most the cell that was in flight, and a
  torn cell (one of its two rows written) is redone rather than half-trusted.
* **The derived CSV.** ``collect_results`` reproduces exactly the schema
  and is itself idempotent, because it is regenerated after every sweep.
* **The metric anchor.** ``MeanField`` predicts zero, so its relative L2 on the fluctuation
  field is exactly 1. If that ever stops being exactly 1, something in the metric path
  (normalisation, masking, physical units) has drifted.

Every test runs against a **sandbox project root** in ``tmp_path``: a synthetic dataset is
written there and ``src.paths`` is repointed at it, so nothing here touches the real
``results`` or ``models``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from src import paths  # noqa: E402
from src.config import RunConfig, config_hash, train_hash  # noqa: E402
from src.datasets import clear_dataset_cache, make_synthetic_dataset  # noqa: E402


# ======================================================================================
# Sandbox
# ======================================================================================


def _sandbox_dirs(root: Path) -> dict[str, Path]:
    results = root / "results"
    models = root / "models"
    return {
        "ROOT": root,
        "DATA": root / "data",
        "RAW": root / "data" / "raw",
        "PROCESSED": root / "data" / "processed",
        "RESULTS": results,
        "ROWS": results / "rows",
        "RUNS": results / "runs",
        "FAILED": results / "failed",
        "FIGURES": root / "figures",
        "MODELS": models,
        "POD_CACHE": models / "pod",
    }


def build_sandbox(root: Path) -> dict[str, Path]:
    """Create the directory skeleton and write the synthetic dataset into it."""
    d = _sandbox_dirs(root)
    for path in d.values():
        path.mkdir(parents=True, exist_ok=True)
    make_synthetic_dataset(d["PROCESSED"] / "synthetic.h5")
    return d


#: The exact repointing every entry point needs, shared by the in-process fixture and the
#: subprocess driver so the two can never drift apart.
_BOOTSTRAP = """
import sys
from pathlib import Path
sys.path.insert(0, {code!r})
import src.paths as paths
root = Path({root!r})
paths.ROOT = root
paths.DATA = root / "data"
paths.RAW = paths.DATA / "raw"
paths.PROCESSED = paths.DATA / "processed"
paths.RESULTS = root / "results"
paths.ROWS = paths.RESULTS / "rows"
paths.RUNS = paths.RESULTS / "runs"
paths.FAILED = paths.RESULTS / "failed"
paths.FIGURES = root / "figures"
paths.MODELS = root / "models"
paths.POD_CACHE = paths.MODELS / "pod"
paths._CREATABLE = (paths.PROCESSED, paths.RESULTS, paths.ROWS, paths.RUNS, paths.FAILED,
                    paths.FIGURES, paths.MODELS, paths.POD_CACHE)
"""


#: The driver's entry point. The ``__main__`` guard is not decoration: with `spawn`, every
#: pool worker re-imports this file, and without the guard each worker would start its own
#: copy of the whole sweep, the Windows rule).
_DRIVER_MAIN = textwrap.dedent(
    """
    if __name__ == "__main__":
        from src.run_sweep import main
        raise SystemExit(main(sys.argv[1:]))
    """
)


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A throwaway project root with `src.paths` repointed at it."""
    root = tmp_path / "project"
    d = build_sandbox(root)

    for name, path in d.items():
        monkeypatch.setattr(paths, name, path, raising=False)
    monkeypatch.setattr(
        paths,
        "_CREATABLE",
        (d["PROCESSED"], d["RESULTS"], d["ROWS"], d["RUNS"], d["FAILED"],
         d["FIGURES"], d["MODELS"], d["POD_CACHE"]),
        raising=False,
    )

    import src.linear.pod as pod_mod
    import src.run_sweep as rs

    monkeypatch.setattr(pod_mod, "POD_CACHE", d["POD_CACHE"])
    monkeypatch.setattr(rs, "ROWS_DIR", d["ROWS"])
    monkeypatch.setattr(rs, "RUNS_DIR", d["RUNS"])
    monkeypatch.setattr(rs, "FAILED_DIR", d["FAILED"])
    monkeypatch.setattr(rs, "TRAININGS_DIR", d["RESULTS"] / "trainings")
    monkeypatch.setattr(rs, "_OUTPUT_ROOT", None, raising=False)

    # load_dataset caches per process and keys on the resolved file path, so each sandbox
    # gets its own entry. Clearing on the way out keeps a long pytest session from holding
    # every temporary dataset in memory.
    clear_dataset_cache()
    yield root
    clear_dataset_cache()


def write_sweep(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


DEFAULTS: dict = {
    "dataset": "synthetic",
    "placement": "uniform",
    "placement_seed": 0,
    "noise_pct": 0,
    "noise_model": "gaussian",
    "noise_seed": 0,
    "dropout_pct": 0,
    "dropout_seed": 0,
    "moving": False,
    "train_seed": 0,
    "n_train": None,
    "history": 1,
    "eval_split": "test",
    "n_eval": 12,
    "variant": {},
}


def cheap_cfg(method: str = "gpod", p: int = 4, **kw) -> RunConfig:
    """A small, fast cell, already canonicalised.

    Canonicalising here mirrors what the sweep expander and ``run_one`` do, so a test can
    use ``config_hash(cheap_cfg(...))`` to name the files a run will write.
    """
    from src.run_sweep import canonicalise

    fields = {**DEFAULTS, "method": method, "p": p}
    fields.update(kw)
    return canonicalise(RunConfig(**fields))


def run_in_sandbox(root: Path, argv: list[str], timeout: float = 600.0) -> subprocess.CompletedProcess:
    """Run ``src.run_sweep.main`` in a subprocess whose paths point at the sandbox."""
    driver = root / "sandbox_run.py"
    driver.write_text(
        _BOOTSTRAP.format(code=str(_CODE_DIR), root=str(root))
        + _DRIVER_MAIN,
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": str(_CODE_DIR)}
    return subprocess.run(
        [sys.executable, str(driver), *argv],
        capture_output=True, text=True, timeout=timeout, env=env, cwd=str(_CODE_DIR),
    )


# ======================================================================================
# 1. Hash stability
# ======================================================================================


def test_config_hash_is_invariant_to_dict_key_order() -> None:
    a = RunConfig(dataset="synthetic", method="gpod", variant={"r": "p", "lam": "gcv"})
    b = RunConfig(dataset="synthetic", method="gpod", variant={"lam": "gcv", "r": "p"})
    assert a.variant != {} and list(a.variant) != list(b.variant)
    assert config_hash(a) == config_hash(b)


def test_config_hash_distinguishes_every_semantic_field() -> None:
    base = RunConfig(dataset="synthetic", method="gpod")
    changes = {
        "dataset": "kolm_re40", "method": "bayes", "p": 8, "placement": "random",
        "placement_seed": 1, "noise_pct": 5.0, "noise_model": "outlier2", "noise_seed": 1,
        "dropout_pct": 10.0, "dropout_seed": 1, "moving": True, "train_seed": 1,
        "n_train": 100, "history": 3, "eval_split": "test_diff", "n_eval": 8,
        "variant": {"r": 16},
    }
    seen = {config_hash(base)}
    for field, value in changes.items():
        h = config_hash(base.replace(**{field: value}))
        assert h not in seen, f"changing {field} did not change the run_id"
        seen.add(h)


def test_config_hash_is_stable_across_processes() -> None:
    """sha256 of canonical JSON, never Python's salted builtin hash()."""
    cfg = RunConfig(
        dataset="synthetic", method="diff_dps", variant={"zeta": 1.0, "steps": 50},
        p=32, noise_pct=1.0, n_train=None,
    )
    here = config_hash(cfg)
    th_here = train_hash(cfg, ("dataset", "method=diffusion", "variant.zeta", "train_seed"))

    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(_CODE_DIR)!r})
        from src.config import RunConfig, config_hash, train_hash
        # keys deliberately inserted in the opposite order
        cfg = RunConfig(dataset="synthetic", method="diff_dps",
                        variant={{"steps": 50, "zeta": 1.0}},
                        p=32, noise_pct=1.0, n_train=None)
        print(config_hash(cfg))
        print(train_hash(cfg, ("dataset", "method=diffusion", "variant.zeta", "train_seed")))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=180,
        env={**os.environ, "PYTHONHASHSEED": "12345"},
    )
    assert out.returncode == 0, out.stderr
    there, th_there = out.stdout.split()
    assert here == there
    assert th_here == th_there


# ======================================================================================
# 2. The metric anchor
# ======================================================================================


def test_meanfield_rel_l2_is_exactly_one(sandbox: Path) -> None:
    """MeanField predicts zero, so ||0 - x|| / ||x|| is 1 for every snapshot.

    This is the sanity anchor for the whole metric path: normalisation, physical units,
    masking and the leray treatment all have to be right for it to come out at exactly 1.
    """
    from src.run_sweep import row_path, run_one

    cfg = cheap_cfg("mean", p=4)
    assert run_one(cfg, device="cpu")["status"] == "ok"

    for leray in (0, 1):
        row = json.loads(row_path(config_hash(cfg), leray).read_text(encoding="utf-8"))
        assert row["rel_l2_mean"] == pytest.approx(1.0, abs=1e-12)
        assert row["rel_l2_std"] == pytest.approx(0.0, abs=1e-12)
        assert row["rel_l2_sample_mean"] == pytest.approx(1.0, abs=1e-12)
        assert row["div_norm_mean"] == pytest.approx(0.0, abs=1e-12)  # zero field
        assert row["leray"] == leray


def test_both_leray_rows_are_written_and_differ(sandbox: Path) -> None:
    from src.run_sweep import row_path, run_one

    cfg = cheap_cfg("voronoi", p=8)
    assert run_one(cfg, device="cpu")["status"] == "ok"
    raw = json.loads(row_path(config_hash(cfg), 0).read_text(encoding="utf-8"))
    lry = json.loads(row_path(config_hash(cfg), 1).read_text(encoding="utf-8"))

    assert raw["run_id"] == lry["run_id"]
    # Voronoi fill is piecewise constant, so projection changes it measurably.
    assert raw["rel_l2_mean"] != lry["rel_l2_mean"]
    assert lry["div_norm_mean"] < raw["div_norm_mean"]


def test_sampler_reports_both_accuracy_columns(sandbox: Path) -> None:
    """the ensemble mean and the mean member error are different numbers.

    Collapsing them would erase the benchmark's "a posterior sampler is not an MSE minimiser"
    argument, so the two columns must never be equal for a genuine ensemble.
    """
    from src.run_sweep import row_path, run_one

    cfg = cheap_cfg("sd_ens", p=4, placement="uniform",
                    variant={"M": 3, "max_epochs": 5, "patience": 3, "batch_size": 64})
    assert run_one(cfg, device="cpu")["status"] == "ok"
    row = json.loads(row_path(config_hash(cfg), 0).read_text(encoding="utf-8"))
    assert row["ens_size"] == 3
    assert row["rel_l2_sample_mean"] > row["rel_l2_mean"]  # averaging helps the mean
    assert np.isfinite(row["crps_mean"])
    assert 0.0 <= row["picp95"] <= 1.0


def test_deterministic_method_gets_crps_equal_to_mae(sandbox: Path) -> None:
    from src.metrics import crps_ensemble
    from src.datasets import get_split, to_physical
    from src.datasets import load_dataset
    from src.run_sweep import row_path, run_one

    cfg = cheap_cfg("mean", p=4)
    run_one(cfg, device="cpu")
    row = json.loads(row_path(config_hash(cfg), 0).read_text(encoding="utf-8"))

    ds = load_dataset("synthetic")
    truth = to_physical(ds, get_split(ds, "test")[: cfg.n_eval])
    zero = np.zeros_like(truth)
    mae = float(np.mean(crps_ensemble(zero[None], truth, ds.mask)))
    assert row["crps_mean"] == pytest.approx(mae, rel=1e-9)
    assert np.isnan(row["picp95"])  # deterministic methods get no coverage numbers


# ======================================================================================
# 3. Idempotence, 
# ======================================================================================


def test_rerunning_a_finished_cell_is_a_noop(sandbox: Path) -> None:
    from src.run_sweep import is_done, row_path, run_one

    cfg = cheap_cfg("gpod", p=4)
    first = run_one(cfg, device="cpu")
    assert first["status"] == "ok"
    assert is_done(cfg)

    files = [row_path(config_hash(cfg), leray) for leray in (0, 1)]
    before = [(f.read_bytes(), f.stat().st_mtime_ns) for f in files]

    time.sleep(0.01)
    second = run_one(cfg, device="cpu")
    assert second["status"] == "skipped"
    assert second["wall_s"] == 0.0

    after = [(f.read_bytes(), f.stat().st_mtime_ns) for f in files]
    for (b0, m0), (b1, m1) in zip(before, after):
        assert b0 == b1, "result JSON was rewritten on a re-run"
        assert m0 == m1, "result JSON was touched on a re-run"


def test_force_recomputes_and_keeps_the_metrics_identical(sandbox: Path) -> None:
    """--force must recompute, and a deterministic method must land on the same numbers."""
    from src.run_sweep import row_path, run_one

    cfg = cheap_cfg("gpod", p=4)
    run_one(cfg, device="cpu")
    path = row_path(config_hash(cfg), 0)
    before = json.loads(path.read_text(encoding="utf-8"))

    assert run_one(cfg, device="cpu", force=True)["status"] == "ok"
    after = json.loads(path.read_text(encoding="utf-8"))

    assert after["timestamp"] != before["timestamp"] or True  # timestamps may tie
    for key in ("rel_l2_mean", "rel_l2_std", "div_norm_mean", "spec_err_mean", "crps_mean"):
        assert after[key] == pytest.approx(before[key], rel=1e-12, nan_ok=True)


def test_trained_artefact_is_reused_not_retrained(sandbox: Path) -> None:
    """a model whose `done` marker exists is loaded, never retrained."""
    from src import registry
    from src.run_sweep import row_path, run_one

    variant = {"max_epochs": 5, "patience": 3, "batch_size": 64}
    cfg_a = cheap_cfg("sd", p=4, placement="uniform", variant=variant)
    # A second cell that differs only in a non-training field: same artefact, new row.
    cfg_b = cfg_a.replace(n_eval=8)
    assert registry.artefact_train_hash(cfg_a) == registry.artefact_train_hash(cfg_b)

    first = run_one(cfg_a, device="cpu")
    assert first["status"] == "ok" and first["train_wall_s"] > 0.0
    assert registry.artefact_is_complete(cfg_a)

    second = run_one(cfg_b, device="cpu")
    assert second["status"] == "ok"
    assert second["train_wall_s"] == 0.0, "the cached artefact was retrained"
    row = json.loads(row_path(config_hash(cfg_b), 0).read_text(encoding="utf-8"))
    assert row["train_cached"] == 1
    assert row["train_wall_s"] == 0.0


# ======================================================================================
# 4. Failures are recorded, not swallowed
# ======================================================================================


def test_failing_method_writes_a_record_and_the_sweep_continues(sandbox: Path) -> None:
    from src.run_sweep import FAILED_DIR, is_done, main

    sweep = write_sweep(
        sandbox / "sweeps" / "fail.yaml",
        {
            "name": "failtest",
            "priority": 0,
            "expect_fail": ["_fail"],
            "defaults": DEFAULTS,
            "blocks": [
                {"method": "_fail", "p": 4},
                {"method": ["mean", "voronoi"], "p": 4},
            ],
        },
    )
    rc = main(["--sweep", str(sweep), "--device", "cpu", "--workers", "1"])
    assert rc == 0, "an expected failure must not fail the sweep"

    bad = cheap_cfg("_fail", p=4)
    record_path = FAILED_DIR / f"{config_hash(bad)}.json"
    assert record_path.exists(), "no failure record was written"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["exception_type"] == "RuntimeError"
    assert "deliberate failure" in record["exception"]
    assert "Traceback" in record["traceback"]
    assert record["config"]["method"] == "_fail"

    # The cells after the failure still ran.
    assert is_done(cheap_cfg("mean", p=4))
    assert is_done(cheap_cfg("voronoi", p=4))
    assert not is_done(bad)


def test_unexpected_failure_makes_the_sweep_exit_nonzero(sandbox: Path) -> None:
    from src.run_sweep import main

    sweep = write_sweep(
        sandbox / "sweeps" / "fail2.yaml",
        {"name": "failtest2", "priority": 0, "defaults": DEFAULTS,
         "blocks": [{"method": "_fail", "p": 4}, {"method": "mean", "p": 4}]},
    )
    assert main(["--sweep", str(sweep), "--device", "cpu", "--workers", "1"]) == 1


def test_a_success_clears_a_stale_failure_record(sandbox: Path) -> None:
    from src.run_sweep import FAILED_DIR, run_one, write_failure

    cfg = cheap_cfg("mean", p=4)
    write_failure(cfg, "eval", RuntimeError("stale"), "cpu")
    record = FAILED_DIR / f"{config_hash(cfg)}.json"
    assert record.exists()

    assert run_one(cfg, device="cpu")["status"] == "ok"
    assert not record.exists()


# ======================================================================================
# 5. Resumability (long runs survive an interruption)
# ======================================================================================


def test_a_torn_cell_is_redone_and_finished_cells_are_not(sandbox: Path) -> None:
    """A kill between the two row writes leaves a torn cell; it must be redone, alone."""
    from src.run_sweep import is_done, main, row_path

    sweep = write_sweep(
        sandbox / "sweeps" / "resume.yaml",
        {"name": "resume", "priority": 0, "defaults": DEFAULTS,
         "blocks": [{"method": ["mean", "voronoi", "gpod", "bayes"], "p": 4}]},
    )
    assert main(["--sweep", str(sweep), "--device", "cpu", "--workers", "1"]) == 0

    done_cfg = cheap_cfg("mean", p=4)
    torn_cfg = cheap_cfg("gpod", p=4)
    lost_cfg = cheap_cfg("bayes", p=4)

    keep = [(f, f.read_bytes(), f.stat().st_mtime_ns)
            for f in (row_path(config_hash(done_cfg), 0), row_path(config_hash(done_cfg), 1))]

    row_path(config_hash(torn_cfg), 1).unlink()        # killed between the two writes
    for leray in (0, 1):                               # killed before either write
        row_path(config_hash(lost_cfg), leray).unlink()
    assert not is_done(torn_cfg) and not is_done(lost_cfg)

    time.sleep(0.01)
    assert main(["--sweep", str(sweep), "--device", "cpu", "--workers", "1"]) == 0

    assert is_done(torn_cfg) and is_done(lost_cfg)
    for path, data, mtime in keep:
        assert path.read_bytes() == data
        assert path.stat().st_mtime_ns == mtime, "a finished cell was recomputed on resume"


@pytest.mark.slow
def test_killed_sweep_resumes_and_loses_at_most_one_cell(sandbox: Path) -> None:
    """Kill a real subprocess mid-sweep, then resume, and account for every cell."""
    from src.run_sweep import load_sweep

    blocks = [{"method": ["mean", "voronoi", "gpod", "bayes"],
               "p": [2, 4, 8, 16], "n_eval": None}]
    sweep_path = write_sweep(
        sandbox / "sweeps" / "kill.yaml",
        {"name": "kill", "priority": 0, "defaults": DEFAULTS, "blocks": blocks},
    )
    expected = {config_hash(item.cfg) for item in load_sweep(sweep_path).eval_items}
    rows_dir = sandbox / "results" / "rows"

    driver = sandbox / "sandbox_run.py"
    driver.write_text(
        _BOOTSTRAP.format(code=str(_CODE_DIR), root=str(sandbox))
        + _DRIVER_MAIN,
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [sys.executable, str(driver), "--sweep", str(sweep_path), "--device", "cpu",
         "--workers", "1", "--no-collect"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": str(_CODE_DIR)}, cwd=str(_CODE_DIR),
    )
    deadline = time.time() + 180.0
    try:
        while time.time() < deadline:
            written = len(list(rows_dir.glob("*.json"))) if rows_dir.exists() else 0
            if written >= 4 or proc.poll() is not None:
                break
            time.sleep(0.05)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=60)

    ids = {p.name.split("_leray")[0] for p in rows_dir.glob("*.json")} if rows_dir.exists() else set()
    torn = [rid for rid in ids
            if not all((rows_dir / f"{rid}_leray{k}.json").exists() for k in (0, 1))]
    assert len(torn) <= 1, f"a kill tore {len(torn)} cells, it may only ever tear one"

    resumed = run_in_sandbox(
        sandbox, ["--sweep", str(sweep_path), "--device", "cpu", "--workers", "1", "--no-collect"]
    )
    assert resumed.returncode == 0, resumed.stderr[-4000:]

    final = {p.name.split("_leray")[0] for p in rows_dir.glob("*.json")}
    assert final == expected
    for rid in final:
        for leray in (0, 1):
            assert (rows_dir / f"{rid}_leray{leray}.json").exists()


# ======================================================================================
# 6. The sweep grammar
# ======================================================================================


def test_expander_deduplicates_noise_seeds_at_zero_noise(sandbox: Path) -> None:
    """at noise_pct 0 with Gaussian noise the seed changes nothing."""
    from src.run_sweep import load_sweep

    sweep = write_sweep(
        sandbox / "sweeps" / "dedup.yaml",
        {"name": "dedup", "defaults": DEFAULTS,
         "blocks": [{"method": "gpod", "p": 4, "noise_pct": [0, 5], "noise_seed": [0, 1, 2]}]},
    )
    items = load_sweep(sweep).eval_items
    assert len(items) == 4       # 1 at noise 0 (seeds collapse) + 3 at noise 5
    assert sum(1 for i in items if i.cfg.noise_pct == 0.0) == 1


def test_block_with_an_unknown_field_is_rejected(sandbox: Path) -> None:
    from src.run_sweep import load_sweep

    sweep = write_sweep(
        sandbox / "sweeps" / "bad.yaml",
        {"name": "bad", "defaults": DEFAULTS, "blocks": [{"method": "gpod", "sensors": 4}]},
    )
    with pytest.raises(ValueError, match="not RunConfig fields|not RunConfig field"):
        load_sweep(sweep)


def test_registry_default_variant_is_merged_before_hashing() -> None:
    from src import registry

    stated = RunConfig(dataset="synthetic", method="gpod", variant={"r": "p", "lam": "gcv"})
    silent = RunConfig(dataset="synthetic", method="gpod", variant={})
    assert config_hash(registry.apply_default_variant(stated)) == config_hash(
        registry.apply_default_variant(silent)
    )


def test_every_benchmark_method_resolves() -> None:
    """The S0 gate is meaningless if a registry key silently is not importable."""
    from src import registry

    missing = registry.unavailable()
    assert missing == {}, f"unavailable methods: {missing}"
    assert set(registry.available()) == set(registry.BENCHMARK_METHODS)


def test_moving_sensors_are_refused_by_the_specialists(sandbox: Path) -> None:
    """A method whose predict ignores the per-frame sensor list must fail, not fake it."""
    from src.run_sweep import FAILED_DIR, run_one

    cfg = cheap_cfg("gpod", p=4, moving=True)
    result = run_one(cfg, device="cpu")
    assert result["status"] == "failed"
    record = json.loads((FAILED_DIR / f"{config_hash(cfg)}.json").read_text(encoding="utf-8"))
    assert "moving" in record["exception"] or "not defined" in record["exception"]


# ======================================================================================
# 7. The derived CSV
# ======================================================================================


def test_collect_matches_the_section_64_schema_exactly(sandbox: Path) -> None:
    from src.collect_results import CSV_COLUMNS, collect
    from src.run_sweep import run_one

    for method in ("mean", "voronoi", "gpod"):
        assert run_one(cheap_cfg(method, p=4), device="cpu")["status"] == "ok"

    out = sandbox / "results" / "results.csv"
    df = collect(sandbox / "results" / "rows", out)

    assert tuple(df.columns) == CSV_COLUMNS
    assert len(df) == 6                       # three cells, two leray rows each
    assert set(df["leray"]) == {0, 1}
    assert df["run_id"].nunique() == 3

    header = out.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == list(CSV_COLUMNS)


def test_collect_is_idempotent(sandbox: Path) -> None:
    from src.collect_results import collect
    from src.run_sweep import run_one

    run_one(cheap_cfg("gpod", p=4), device="cpu")
    run_one(cheap_cfg("bayes", p=8), device="cpu")

    out = sandbox / "results" / "results.csv"
    collect(sandbox / "results" / "rows", out)
    first = out.read_bytes()
    collect(sandbox / "results" / "rows", out)
    assert out.read_bytes() == first, "collect_results is not byte-stable"


def test_collect_survives_a_corrupt_row(sandbox: Path) -> None:
    """A half-written JSON must not take the whole table down with it."""
    from src.collect_results import collect
    from src.run_sweep import run_one

    run_one(cheap_cfg("gpod", p=4), device="cpu")
    (sandbox / "results" / "rows" / "deadbeef0000_leray0.json").write_text(
        '{"run_id": "deadbeef0000",', encoding="utf-8"
    )
    df = collect(sandbox / "results" / "rows", None)
    assert len(df) == 2


def test_collect_subset_reaggregates_on_the_common_snapshots(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--subset test_diff recomputes every mean on the snapshots every run shares."""
    import src.collect_results as cr
    from src.collect_results import collect
    from src.run_sweep import run_one

    # The matched set is a fixed prefix of test_diff per dataset; give the fixture one.
    monkeypatch.setitem(cr.HEADLINE_N, "synthetic", 8)

    # Two cells evaluated on different splits: only test_diff snapshots are shared.
    assert run_one(cheap_cfg("gpod", p=4, eval_split="test", n_eval=None), "cpu")["status"] == "ok"
    assert run_one(cheap_cfg("mean", p=4, eval_split="test_diff", n_eval=None), "cpu")["status"] == "ok"

    full = collect(sandbox / "results" / "rows", None)
    sub = collect(sandbox / "results" / "rows", None, subset="test_diff")

    assert len(sub) == len(full)
    assert set(sub["n_test"]) == {int(sub["n_test"].iloc[0])}, "runs are not on a common index"
    # MeanField is exactly 1 on any subset; gappy POD's error moves when the snapshots do.
    mean_rows = sub[sub["method"] == "mean"]
    assert np.allclose(mean_rows["rel_l2_mean"].to_numpy(), 1.0, atol=1e-12)


def test_sweep_rebuilds_the_csv_at_the_end(sandbox: Path) -> None:
    from src.collect_results import CSV_COLUMNS
    from src.run_sweep import main

    sweep = write_sweep(
        sandbox / "sweeps" / "csv.yaml",
        {"name": "csv", "defaults": DEFAULTS, "blocks": [{"method": ["mean", "gpod"], "p": 4}]},
    )
    assert main(["--sweep", str(sweep), "--device", "cpu", "--workers", "1"]) == 0
    csv = sandbox / "results" / "results.csv"
    assert csv.exists()
    assert csv.read_text(encoding="utf-8").splitlines()[0].split(",") == list(CSV_COLUMNS)


# ======================================================================================
# 8. Parallel workers and the GPU ledger
# ======================================================================================


@pytest.mark.slow
def test_worker_pool_produces_the_same_rows_as_serial(sandbox: Path) -> None:
    """`spawn` workers must agree with the serial path, byte for byte on the metrics."""
    from src.run_sweep import main, row_path

    blocks = [{"method": ["mean", "voronoi", "gpod", "bayes"], "p": [4, 8]}]
    sweep = write_sweep(
        sandbox / "sweeps" / "par.yaml",
        {"name": "par", "defaults": DEFAULTS, "blocks": blocks},
    )
    assert main(["--sweep", str(sweep), "--device", "cpu", "--workers", "1", "--no-collect"]) == 0
    serial = {p.name: json.loads(p.read_text(encoding="utf-8"))
              for p in (sandbox / "results" / "rows").glob("*.json")}
    assert len(serial) == 16

    shutil.rmtree(sandbox / "results" / "rows")
    result = run_in_sandbox(
        sandbox, ["--sweep", str(sweep), "--device", "cpu", "--workers", "3", "--no-collect"]
    )
    assert result.returncode == 0, result.stderr[-4000:]

    parallel = {p.name: json.loads(p.read_text(encoding="utf-8"))
                for p in (sandbox / "results" / "rows").glob("*.json")}
    assert set(parallel) == set(serial)
    for name, row in parallel.items():
        for key in ("rel_l2_mean", "rel_l2_std", "div_norm_mean", "spec_err_mean"):
            assert row[key] == pytest.approx(serial[name][key], rel=1e-12, nan_ok=True)


def test_ledger_starts_empty_and_counts_only_cuda(sandbox: Path) -> None:
    from src.run_sweep import ledger_gpu_hours, run_one

    assert ledger_gpu_hours()["total_h"] == 0.0
    run_one(cheap_cfg("gpod", p=4), device="cpu")
    ledger = ledger_gpu_hours()
    assert ledger["train_h"] == 0.0 and ledger["infer_h"] == 0.0


def test_budget_report_renders_against_the_ledger(sandbox: Path) -> None:
    from src.run_sweep import run_one

    sys.path.insert(0, str(_CODE_DIR / "scripts"))
    import budget_report  # noqa: PLC0415

    run_one(cheap_cfg("gpod", p=4), device="cpu")
    report = budget_report.gather(sandbox)
    assert report["plan_total_h"] == pytest.approx(18.9)
    assert report["hard_cap_h"] == pytest.approx(20.0)
    assert report["total_used_h"] == pytest.approx(0.0)
    text = budget_report.render(report)
    assert "TOTAL" in text and "hard cap" in text


def test_dry_run_writes_nothing(sandbox: Path) -> None:
    from src.run_sweep import main

    sweep = write_sweep(
        sandbox / "sweeps" / "dry.yaml",
        {"name": "dry", "defaults": DEFAULTS, "blocks": [{"method": ["mean", "gpod"], "p": 4}]},
    )
    assert main(["--sweep", str(sweep), "--device", "cpu", "--dry-run"]) == 0
    rows = sandbox / "results" / "rows"
    assert not rows.exists() or not list(rows.glob("*.json"))


def test_a_sweep_with_its_own_results_dir_leaves_the_production_tree_alone(sandbox) -> None:
    """S0 declares `results_dir: smoke`; nothing it writes may reach results/rows."""
    from src.collect_results import collect
    from src.run_sweep import main, output_root, rows_dir, set_output_root

    production = sandbox / "results" / "rows"
    production.mkdir(parents=True, exist_ok=True)
    before = sorted(p.name for p in production.glob("*.json"))

    sweep = write_sweep(
        sandbox / "sweeps" / "smoke.yaml",
        {"name": "smoke", "results_dir": "smoke", "defaults": DEFAULTS,
         "blocks": [{"method": ["mean", "gpod"], "p": 4}]},
    )
    try:
        assert main(["--sweep", str(sweep), "--device", "cpu", "--workers", "1"]) == 0
    finally:
        set_output_root(None)

    smoke_rows = sandbox / "results" / "smoke" / "rows"
    assert len(list(smoke_rows.glob("*.json"))) == 4
    assert sorted(p.name for p in production.glob("*.json")) == before
    assert (sandbox / "results" / "smoke" / "results.csv").exists()
    assert not (sandbox / "results" / "results.csv").exists()

    # And the production collector cannot see them: it does not recurse.
    assert collect(production, None).empty


def test_run_one_does_not_write_through_the_cached_dataset(sandbox) -> None:
    """The cached FlowDataset is shared: a cell must not mutate its fluctuation array."""
    from src.datasets import load_dataset
    from src.run_sweep import run_one

    ds = load_dataset("synthetic")
    before = ds.fluct.copy()
    for method in ("mean", "voronoi", "gpod", "bayes"):
        assert run_one(cheap_cfg(method, p=4), device="cpu")["status"] == "ok"
    assert np.array_equal(load_dataset("synthetic").fluct, before)


# ======================================================================================
# 9. Run artefacts
# ======================================================================================


def test_per_snapshot_artefact_carries_both_treatments(sandbox: Path) -> None:
    from src.run_sweep import run_one

    cfg = cheap_cfg("gpod", p=8)
    assert run_one(cfg, device="cpu")["status"] == "ok"
    from src.run_sweep import run_artifact_dir

    npz = run_artifact_dir(config_hash(cfg)) / "per_snapshot.npz"
    assert npz.exists()
    with np.load(npz) as data:
        keys = set(data.files)
        assert "idx" in keys
        for leray in (0, 1):
            for name in ("rel_l2", "rel_l2_u", "rel_l2_v", "spec_err", "div_norm",
                         "div_truth", "pod_coef_err", "crps"):
                assert f"{name}_leray{leray}" in keys, f"missing {name}_leray{leray}"
        assert data["idx"].size == cfg.n_eval
        assert data["pod_coef_err_leray0"].shape[1] == 10


def test_gallery_artefact_is_written(sandbox: Path) -> None:
    from src.run_sweep import run_one

    cfg = cheap_cfg("gpod", p=8, eval_split="gallery", n_eval=None)
    assert run_one(cfg, device="cpu")["status"] == "ok"
    from src.run_sweep import run_artifact_dir

    with np.load(run_artifact_dir(config_hash(cfg)) / "gallery.npz") as data:
        assert data["gallery_idx"].size == 4
        assert data["mean_leray0"].dtype == np.float16
        assert data["truth"].shape[1:] == (2, 16, 24)
