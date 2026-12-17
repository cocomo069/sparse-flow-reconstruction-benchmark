"""Shared pytest fixtures for every test module.

The synthetic dataset is the fixture with a known answer: exactly rank 6, exactly
divergence-free modes built from a streamfunction, smooth time coefficients, and a mask
with 5 invalid pixels. See ``src.datasets.make_synthetic_dataset`` for the guarantees.

Fixtures
--------------------------------------
``synthetic_path``   session-scoped Path to a written ``.h5`` (sidecar next to it)
``synthetic_ds``     a freshly loaded :class:`~src.datasets.FlowDataset` (function scope,
                     so a test may mutate it without affecting other tests)
``synthetic_truth``  dict with ``rank``, ``modes`` (normalised, mask applied),
                     ``modes_phys``, ``modes_unmasked_phys``, ``coeffs``, ``wavenumbers``.
                     ``ds.fluct[t] == sum_j coeffs[t, j] * modes[j]`` to float32 round-off.
``synthetic_factory`` callable ``(**kwargs) -> Path`` to build variants (other rank, noise)
``project_root``     the derived project root
``real_datasets``    names of processed real datasets present on disk (may be empty)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import pytest

# Make `src.*` and `data.*` importable no matter where pytest is invoked from.
_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from src import paths  # noqa: E402
from src.datasets import FlowDataset, load_dataset, make_synthetic_dataset  # noqa: E402

REAL_DATASET_NAMES: tuple[str, ...] = ("piv_tsb", "cyl_re100", "cyl_re200", "kolm_re40")


def pytest_configure(config: pytest.Config) -> None:
    for marker in (
        "slow: long-running test, deselect with -m 'not slow'",
        "real_data: needs a processed real dataset in data/processed, skipped if absent",
        "gpu: needs CUDA",
    ):
        config.addinivalue_line("markers", marker)


@pytest.fixture(scope="session")
def project_root() -> Path:
    return paths.ROOT


@pytest.fixture(scope="session")
def synthetic_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the canonical synthetic dataset once per test session."""
    out = tmp_path_factory.mktemp("processed") / "synthetic.h5"
    return make_synthetic_dataset(out)


@pytest.fixture
def synthetic_ds(synthetic_path: Path) -> FlowDataset:
    """A freshly loaded synthetic FlowDataset (all invariants already asserted).

    ``use_cache=False`` is deliberate and load-bearing. ``load_dataset`` memoises by file,
    which is what makes a multi-thousand-cell sweep affordable, but it means two callers
    receive the *same object*. Tests legitimately mutate their fixture (one sets
    ``wall_row`` to exercise wall-constrained placement), and with a shared object that
    mutation leaks into every later test in the session, which is exactly the failure this
    argument prevents. A per-test fresh load costs milliseconds on a 16 x 24 grid.
    """
    return load_dataset(str(synthetic_path), use_cache=False)


@pytest.fixture
def synthetic_truth(synthetic_ds: FlowDataset) -> dict[str, Any]:
    """Exact ground truth of the synthetic fixture: rank, modes and coefficients."""
    return synthetic_ds.meta["synthetic"]


@pytest.fixture(scope="session")
def synthetic_factory(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., Path]:
    """Build synthetic variants, for example ``synthetic_factory(rank=3, noise=0.05)``."""
    counter = {"n": 0}
    base = tmp_path_factory.mktemp("synthetic_variants")

    def _make(**kwargs: Any) -> Path:
        counter["n"] += 1
        return make_synthetic_dataset(base / f"synthetic_{counter['n']}.h5", **kwargs)

    return _make


@pytest.fixture(scope="session")
def real_datasets() -> list[str]:
    """Names of processed real datasets that exist on disk (empty when none have been generated)."""
    return [n for n in REAL_DATASET_NAMES if paths.processed_h5(n).exists()]


@pytest.fixture(params=REAL_DATASET_NAMES)
def real_dataset(request: pytest.FixtureRequest) -> FlowDataset:
    """Parametrised over the real datasets; skips the ones that are not written yet."""
    name = request.param
    if not paths.processed_h5(name).exists():
        pytest.skip(f"processed dataset {name} is not on disk yet")
    return load_dataset(name)
