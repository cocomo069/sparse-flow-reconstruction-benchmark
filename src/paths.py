"""Project paths and process-wide environment setup.

Importing this module has three deliberate side effects:

1. ``HDF5_USE_FILE_LOCKING`` is set to ``"FALSE"`` **before** anything imports h5py
   (Windows plus multiprocessing plus HDF5 file locks can otherwise deadlock).
2. ``ROOT`` is derived from ``__file__``, never from the current working directory and
   never from an absolute literal. ``ROOT`` is the repository root, the folder that holds
   ``src``, ``data``, ``results``, ``figures``, ``docs`` and ``models``.
3. ``ROOT`` is prepended to ``sys.path`` if it is not already there, so that
   ``import src.datasets`` and ``import data.preprocess_common`` work from any
   working directory (the two top level module folders are not installed packages).

Two environment variables move the large, untracked inputs without touching the code:

``SFR_PROCESSED_DIR``  folder holding the processed ``<name>.h5`` and ``<name>.json`` files
                       (default ``data/processed``).
``SFR_RAW_DIR``        folder holding the raw downloads, for example ``data_tsb.mat``
                       (default ``data/raw``).

Every other module should import paths first, so rule 1 is always satisfied:

    from src.paths import PROCESSED, ROOT
"""

from __future__ import annotations

import os

# Rule 1: must happen before h5py is imported anywhere in the process.
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# Expandable segments let the CUDA caching allocator grow and reuse one region instead of
# fragmenting into fixed blocks. On a 4.29 GB card, where a diffusion training run sits at
# roughly 80 % of capacity, fragmentation is the difference between finishing and dying
# with an out-of-memory error thousands of steps after the allocation that caused it.
# Set before torch is imported, which is why it lives here rather than in the trainer.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import logging  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Directory layout
# --------------------------------------------------------------------------------------

SRC: Path = Path(__file__).resolve().parent          # <repo>/src
ROOT: Path = SRC.parent                              # repository root
CODE: Path = ROOT                                    # kept as an alias: code and root coincide

DATA: Path = ROOT / "data"
RAW: Path = Path(os.environ.get("SFR_RAW_DIR") or DATA / "raw")
PROCESSED: Path = Path(os.environ.get("SFR_PROCESSED_DIR") or DATA / "processed")

RESULTS: Path = ROOT / "results"
ROWS: Path = RESULTS / "rows"
RUNS: Path = RESULTS / "runs"
FAILED: Path = RESULTS / "failed"

FIGURES: Path = ROOT / "figures"
DOCS: Path = ROOT / "docs"

MODELS: Path = ROOT / "models"
POD_CACHE: Path = MODELS / "pod"

CONFIGS: Path = CODE / "configs"
SCRIPTS: Path = CODE / "scripts"
TESTS: Path = CODE / "tests"
DATA_CODE: Path = CODE / "data"

VERSION_FILE: Path = CODE / "VERSION"

#: Directories that any entry point may create on demand.
_CREATABLE: tuple[Path, ...] = (
    PROCESSED,
    RESULTS,
    ROWS,
    RUNS,
    FAILED,
    FIGURES,
    MODELS,
    POD_CACHE,
)

# Rule 3: make `src.*` and `data.*` importable from any cwd.
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def resolve_root(root: Path | str | None = None) -> Path:
    """Return ``root`` as a Path, or the derived project ``ROOT`` when None."""
    if root is None:
        return ROOT
    return Path(root)


def version() -> str:
    """Contents of ``VERSION`` (the ``code_version`` recorded in every sidecar)."""
    try:
        return VERSION_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        log.warning("VERSION file not found at %s", VERSION_FILE)
        return "unknown"


def processed_dir(root: Path | str | None = None) -> Path:
    """``<root>/data/processed``, or ``SFR_PROCESSED_DIR`` for the default root."""
    if root is None:
        return PROCESSED
    return Path(root) / "data" / "processed"


def processed_h5(name: str, root: Path | str | None = None) -> Path:
    """Path of the canonical HDF5 file of dataset ``name``."""
    return processed_dir(root) / f"{name}.h5"


def processed_json(name: str, root: Path | str | None = None) -> Path:
    """Path of the JSON sidecar of dataset ``name``."""
    return processed_dir(root) / f"{name}.json"


def model_dir(
    method: str,
    train_hash: str,
    root: Path | str | None = None,
    create: bool = False,
) -> Path:
    """``<root>/models/<method>/<train_hash>``."""
    d = resolve_root(root) / "models" / method / train_hash
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def run_dir(run_id: str, root: Path | str | None = None, create: bool = False) -> Path:
    """``<root>/results/runs/<run_id>``."""
    d = resolve_root(root) / "results" / "runs" / run_id
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_dirs(root: Path | str | None = None) -> None:
    """Create the output directories that scripts write into."""
    base = resolve_root(root)
    for d in _CREATABLE:
        (base / d.relative_to(ROOT)).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log.info("ROOT           = %s", ROOT)
    log.info("code version   = %s", version())
    log.info("processed dir  = %s", PROCESSED)
    log.info("models dir     = %s", MODELS)
    log.info("HDF5 locking   = %s", os.environ["HDF5_USE_FILE_LOCKING"])
