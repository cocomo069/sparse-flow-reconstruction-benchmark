"""CLI: precompute and cache the POD basis of a processed dataset.

Usage (from the repository root)::

    python -m scripts.make_pod_cache --dataset synthetic --r-max 512
    python -m scripts.make_pod_cache --dataset piv_tsb cyl_re100 cyl_re200 kolm_re40

Writes ``models/pod/<name>_r<r_max>_n<n_train>.npz`` for each dataset named, via
:func:`src.linear.pod.get_pod` (idempotent: a cache already on disk is left untouched
unless ``--force`` is given).
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

from src import paths  # noqa: F401  (sets HDF5_USE_FILE_LOCKING and sys.path)
from src.datasets import load_dataset
from src.linear.pod import get_pod, _cache_path

log = logging.getLogger(__name__)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Precompute and cache POD bases.")
    parser.add_argument("--dataset", nargs="+", required=True, help="one or more dataset names")
    parser.add_argument("--r-max", type=int, default=512)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="recompute even if cached")
    args = parser.parse_args(argv)

    for name in args.dataset:
        ds = load_dataset(name)
        cache_path = _cache_path(ds, args.r_max, args.n_train)
        if args.force and cache_path.exists():
            cache_path.unlink()
        pod = get_pod(ds, r_max=args.r_max, n_train=args.n_train)
        energy = float(pod.energy_frac[-1]) if pod.r_max else 0.0
        log.info(
            "%s: r_max=%d (requested %d) n_train=%d energy@r_max=%.6f -> %s",
            ds.name,
            pod.r_max,
            args.r_max,
            pod.n_train,
            energy,
            cache_path,
        )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(_main())
