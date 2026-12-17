"""Run configuration, config hashing and trained-artefact hashing.

The two identities of the project:

* ``config_hash(cfg)``  -> ``run_id``: the primary key of a result row, together with the
  ``leray`` flag. Every semantic field of :class:`RunConfig` enters it; nothing else does.
* ``train_hash(cfg, TRAIN_KEYS)``: the key of a trained artefact under
  ``models/<method>/<train_hash>/``. Only the fields a method declares in its
  ``TRAIN_KEYS`` enter it, so one training serves many evaluation cells.

Both hashes are **stable across processes and Python runs**: they are ``sha256`` over a
canonical JSON string with sorted keys, never Python's builtin ``hash()`` (which is salted
per process for str and bytes).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

log = logging.getLogger(__name__)

HASH_LEN: int = 12
"""Number of hex characters kept from the sha256 digest: 12-hex)."""


# --------------------------------------------------------------------------------------
# RunConfig
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunConfig:
    """One benchmark cell.

    Field order and names are the integration contract. Defaults reproduce the baseline
    cell: p = 32 sensors, QR placement, Gaussian noise at 1 % of the
    local RMS, no dropout, single frame, static sensors, evaluation on the test split.

    Notes
    -----
    * ``variant`` holds the per-method hyperparameters (for example ``{'r': 'p',
      'lam': 'gcv'}`` for gappy POD). It is a plain dict; it is canonicalised at hash time,
      so key insertion order never changes the hash.
    * ``n_train`` and ``n_eval`` use ``None`` for "all". The CSV writes -1 for the same
      thing, so -1 is normalised back to ``None`` on construction.
    * ``periodic``-style tuples, devices, worker counts, timestamps, paths and notes are
      **not** part of a RunConfig: non-semantic fields are never hashed.
    """

    dataset: str
    method: str
    variant: dict = field(default_factory=dict)
    p: int = 32
    placement: str = "qr"
    placement_seed: int = 0
    noise_pct: float = 1.0
    noise_model: str = "gaussian"
    noise_seed: int = 0
    dropout_pct: float = 0.0
    dropout_seed: int = 0
    moving: bool = False
    train_seed: int = 0
    n_train: int | None = None
    history: int = 1
    eval_split: str = "test"
    n_eval: int | None = None

    def __post_init__(self) -> None:
        # Type coercion so that p=32 and p=32.0, or moving=0 and moving=False, hash alike.
        object.__setattr__(self, "dataset", str(self.dataset))
        object.__setattr__(self, "method", str(self.method))
        object.__setattr__(self, "variant", dict(self.variant or {}))
        object.__setattr__(self, "p", int(self.p))
        object.__setattr__(self, "placement", str(self.placement))
        object.__setattr__(self, "placement_seed", int(self.placement_seed))
        object.__setattr__(self, "noise_pct", float(self.noise_pct))
        object.__setattr__(self, "noise_model", str(self.noise_model))
        object.__setattr__(self, "noise_seed", int(self.noise_seed))
        object.__setattr__(self, "dropout_pct", float(self.dropout_pct))
        object.__setattr__(self, "dropout_seed", int(self.dropout_seed))
        object.__setattr__(self, "moving", bool(self.moving))
        object.__setattr__(self, "train_seed", int(self.train_seed))
        object.__setattr__(self, "history", int(self.history))
        object.__setattr__(self, "eval_split", str(self.eval_split))
        for name in ("n_train", "n_eval"):
            value = getattr(self, name)
            if value is None:
                continue
            value = int(value)
            object.__setattr__(self, name, None if value < 0 else value)

    # -- serialisation ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Plain dict of every semantic field, in declaration order."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RunConfig":
        """Build from a mapping, ignoring keys that are not semantic fields."""
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            log.debug("RunConfig.from_dict ignoring non-semantic keys: %s", sorted(unknown))
        return cls(**{k: v for k, v in d.items() if k in known})

    def replace(self, **changes: Any) -> "RunConfig":
        """Copy with fields replaced (``dataclasses.replace``)."""
        return dataclasses.replace(self, **changes)


SEMANTIC_FIELDS: tuple[str, ...] = tuple(f.name for f in dataclasses.fields(RunConfig))
"""The only fields that ever enter ``config_hash``."""


# --------------------------------------------------------------------------------------
# Canonicalisation and hashing
# --------------------------------------------------------------------------------------


def _canonical(obj: Any) -> Any:
    """Convert ``obj`` into a JSON-safe value with a process-independent representation.

    Floats become the string ``"float:<repr>"``. ``repr`` of a Python float round-trips
    exactly and is identical on every platform and run, so 0.1 never collides with a
    nearby double and 1.0 never collides with the integer 1 or the string "1.0".
    """
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):  # before int: bool is an int subclass
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return "float:" + repr(float(obj))
    if isinstance(obj, str):
        return obj
    if isinstance(obj, bytes):
        return "bytes:" + obj.hex()
    if isinstance(obj, Path):
        return "path:" + obj.as_posix()
    if isinstance(obj, Mapping):
        return {str(k): _canonical(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return _canonical(obj.tolist())
    if isinstance(obj, (set, frozenset)):
        return {"__set__": sorted(canonical_json(v) for v in obj)}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _canonical(dataclasses.asdict(obj))
    raise TypeError(f"cannot canonicalise object of type {type(obj)!r} for hashing")


def canonical_json(obj: Any) -> str:
    """Canonical JSON string: sorted keys at every level, no whitespace, ASCII only."""
    return json.dumps(
        _canonical(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def _digest(payload: Any, length: int = HASH_LEN) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:length]


def config_hash(cfg: RunConfig, length: int = HASH_LEN) -> str:
    """``run_id``: 12 hex characters of sha256 over the canonical JSON of ``cfg``.

    Invariant to dict key insertion order inside ``variant`` and to any non-semantic
    attribute that may be attached to the object; changes when any semantic field changes.
    """
    payload = {name: getattr(cfg, name) for name in SEMANTIC_FIELDS}
    return _digest(payload, length)


def train_hash(
    cfg: RunConfig,
    train_keys: Iterable[str],
    extra: Mapping[str, Any] | None = None,
    length: int = HASH_LEN,
) -> str:
    """Key of the trained artefact of a method.

    ``train_keys`` is the method's ``TRAIN_KEYS``. Each entry is resolved as:

    * ``"<field>"``            a semantic RunConfig field, for example ``"p"``;
    * ``"variant.<key>"``      one key inside ``cfg.variant``;
    * ``"<name>=<literal>"``   a constant, used when several registry keys must share one
      artefact. The three diffusion methods declare ``"method=diffusion"`` so that
      ``diff_dps``, ``diff_replace`` and ``diff_phys`` resolve to the same trained model.

    ``extra`` merges additional key/value pairs into the payload (same purpose as the
    literal form, for callers that build the pairs programmatically).
    """
    payload: dict[str, Any] = {}
    for key in train_keys:
        if "=" in key:
            name, literal = key.split("=", 1)
            payload[name] = literal
        elif key.startswith("variant."):
            sub = key.split(".", 1)[1]
            if sub not in cfg.variant:
                raise KeyError(f"train key {key!r}: {sub!r} not in cfg.variant")
            payload[key] = cfg.variant[sub]
        elif key in SEMANTIC_FIELDS:
            payload[key] = getattr(cfg, key)
        else:
            raise KeyError(
                f"train key {key!r} is not a RunConfig field, not 'variant.<key>' "
                "and not a '<name>=<literal>' constant"
            )
    if extra:
        payload.update(dict(extra))
    return _digest(payload, length)


def derived_seed(cfg: RunConfig, purpose: str, length: int = 8) -> int:
    """A reproducible non-negative 31-bit seed derived from the config and a purpose tag.

    all randomness comes from explicit seeds derived from the run
    config, never from process state.
    """
    h = _digest({"run_id": config_hash(cfg), "purpose": str(purpose)}, length=length)
    return int(h, 16) % (2**31)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    demo = RunConfig(dataset="synthetic", method="gpod", variant={"r": "p", "lam": "gcv"})
    log.info("config      = %s", demo)
    log.info("run_id      = %s", config_hash(demo))
    log.info("train_hash  = %s", train_hash(demo, ("dataset", "method", "variant", "p")))
    log.info("derived seed= %d", derived_seed(demo, "placement"))
