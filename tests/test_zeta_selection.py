"""The guidance-scale selection must say whether it actually found a minimum.

On 2026-10-02 the first selection run picked the largest zeta in its grid on every dataset,
with the error still falling, and headline cells started on that value. These tests pin the
guard added afterwards: an edge minimum is flagged as not bracketed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import run_sweep


def _write_rows(root: Path, dataset: str, curve: dict[float, float]) -> None:
    rows = root / "rows"
    rows.mkdir(parents=True, exist_ok=True)
    for i, (zeta, err) in enumerate(curve.items()):
        rec = {"family": run_sweep.DIFFUSION_FAMILY, "method": "diff_dps", "eval_split": "val", "dataset": dataset,
               "zeta": zeta, "rel_l2_mean": err, "run_id": f"{dataset}{i}", "n_test": 8, "p": 32}
        (rows / f"{dataset}{i}_leray0.json").write_text(json.dumps(rec), encoding="utf-8")


@pytest.fixture
def tmp_root(tmp_path: Path):
    run_sweep.set_output_root(tmp_path)
    yield tmp_path
    run_sweep.set_output_root(None)


def test_interior_minimum_is_bracketed(tmp_root: Path) -> None:
    _write_rows(tmp_root, "a", {1.0: 0.8, 10.0: 0.4, 100.0: 0.6})
    sel = run_sweep.write_zeta_selection()["datasets"]["a"]
    assert sel["zeta"] == 10.0
    assert sel["bracketed"] is True


@pytest.mark.parametrize("curve", [{0.1: 0.9, 1.0: 0.7, 3.0: 0.5},
                                   {0.1: 0.3, 1.0: 0.7, 3.0: 0.9}])
def test_edge_minimum_is_not_bracketed(tmp_root: Path, curve: dict[float, float]) -> None:
    _write_rows(tmp_root, "b", curve)
    sel = run_sweep.write_zeta_selection()["datasets"]["b"]
    assert sel["bracketed"] is False


def test_rows_at_other_budgets_are_not_pooled(tmp_root: Path) -> None:
    _write_rows(tmp_root, "c", {1.0: 0.8, 10.0: 0.4, 100.0: 0.6})
    # A sensitivity row at p = 4 with a lower error must not become the selection.
    rec = {"family": run_sweep.DIFFUSION_FAMILY, "method": "diff_dps", "eval_split": "val", "dataset": "c",
           "zeta": 1000.0, "rel_l2_mean": 0.01, "run_id": "c_p4", "n_test": 8, "p": 4}
    (tmp_root / "rows" / "c_p4_leray0.json").write_text(json.dumps(rec), encoding="utf-8")
    sel = run_sweep.write_zeta_selection()["datasets"]["c"]
    assert sel["zeta"] == 10.0
    assert len(sel["curve"]) == 3


def test_physics_guided_rows_are_not_pooled(tmp_root: Path) -> None:
    _write_rows(tmp_root, "d", {1.0: 0.8, 10.0: 0.4, 100.0: 0.6})
    rec = {"family": run_sweep.DIFFUSION_FAMILY, "method": "diff_phys", "eval_split": "val",
           "dataset": "d", "zeta": 30.0, "rel_l2_mean": 0.01, "run_id": "d_phys", "n_test": 8,
           "p": 32}
    (tmp_root / "rows" / "d_phys_leray0.json").write_text(json.dumps(rec), encoding="utf-8")
    sel = run_sweep.write_zeta_selection()["datasets"]["d"]
    assert sel["zeta"] == 10.0 and len(sel["curve"]) == 3
