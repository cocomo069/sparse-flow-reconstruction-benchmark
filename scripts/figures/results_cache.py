"""Incremental cache over ``results/rows/*.json`` for the figure and table scripts.

``data_io.load_results()`` re-reads every row file on every call. With about 20,000 rows on
a busy Windows machine that takes minutes per script, which is why this module exists: it
keeps the coerced records in a pickle next to the figure scripts and re-reads only the row
files that are new or whose size or modification time changed. Rows are written once and not
modified, but the stat check means a rewritten row is still picked up.

The result is the same frame ``src.collect_results.collect`` builds (same coercion, same
column order, same sort key), so a number drawn from here is the number ``results.csv``
would hold. Nothing here writes to ``results``.

If the cache file is absent or unreadable the loader simply reads every row (slow, correct).
If the ``rows`` folder is absent altogether (it is not part of the repository), the loader reads
the committed ``results/results.csv`` instead, which holds the same records.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from src import paths
from src.collect_results import CSV_COLUMNS, SORT_KEY, _coerce

log = logging.getLogger(__name__)

CACHE_PATH: Path = Path(__file__).resolve().parent / "_cache" / "rows_cache.pkl"


def _scan(rows_dir: Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    with os.scandir(rows_dir) as it:
        for entry in it:
            if entry.name.endswith(".json"):
                st = entry.stat()
                out[entry.name] = (st.st_mtime_ns, st.st_size)
    return out


def _load_cache() -> dict[str, tuple[tuple[int, int], dict[str, Any]]]:
    try:
        with open(CACHE_PATH, "rb") as fh:
            obj = pickle.load(fh)
        return obj if isinstance(obj, dict) else {}
    except Exception:  # noqa: BLE001 - a missing or corrupt cache just means a full read
        return {}


def _save_cache(cache: dict[str, tuple[tuple[int, int], dict[str, Any]]]) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_name(f"{CACHE_PATH.name}.tmp{os.getpid()}")
        with open(tmp, "wb") as fh:
            pickle.dump(cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(CACHE_PATH)
    except OSError as exc:
        log.warning("could not write rows cache: %s", exc)


def _load_from_csv() -> pd.DataFrame:
    """Read ``results/results.csv`` with the same column types ``_coerce`` produces."""
    from src.collect_results import _INT_COLUMNS, _STR_COLUMNS

    csv = Path(paths.RESULTS) / "results.csv"
    if not csv.exists():
        return pd.DataFrame()
    dtypes: dict[str, Any] = {}
    for col in CSV_COLUMNS:
        dtypes[col] = str if col in _STR_COLUMNS else ("int64" if col in _INT_COLUMNS else "float64")
    df = pd.read_csv(csv, dtype=dtypes, keep_default_na=False, na_values={c: [""] for c in CSV_COLUMNS if c not in _STR_COLUMNS})
    df = df[list(CSV_COLUMNS)]
    return df.sort_values(list(SORT_KEY), kind="mergesort").reset_index(drop=True)


def load_results_cached() -> pd.DataFrame:
    """The master results frame (all eval splits, both leray values), incrementally cached."""
    rows_dir = Path(paths.ROWS)
    if not rows_dir.exists():
        return _load_from_csv()
    present = _scan(rows_dir)
    cache = _load_cache()
    stale = [n for n, sig in present.items() if n not in cache or cache[n][0] != sig]
    if stale:
        print(f"[CACHE] reading {len(stale)} new or changed row files of {len(present)}")
    for name in stale:
        try:
            rec = json.loads((rows_dir / name).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("skipping unreadable row %s: %s", name, exc)
            cache.pop(name, None)
            continue
        cache[name] = (present[name], _coerce(rec))
    for name in [n for n in cache if n not in present]:
        del cache[name]
    if stale:
        _save_cache(cache)
    records = [cache[n][1] for n in sorted(cache)]
    df = pd.DataFrame.from_records(records, columns=list(CSV_COLUMNS))
    if not df.empty:
        df = df.sort_values(list(SORT_KEY), kind="mergesort").reset_index(drop=True)
    return df
