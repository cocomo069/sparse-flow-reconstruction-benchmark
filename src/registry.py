"""The method registry.

Every benchmark method is addressed by a short registry key that appears verbatim in the
``method`` column of ``results/results.csv``:

``mean``, ``voronoi``, ``gpod``, ``bayes``, ``sd``, ``sd_ens``, ``deeponet``, ``fno``,
``fno_spec``, ``diff_dps``, ``diff_replace``, ``diff_phys``.

Two properties of this module matter to the runner and are worth stating up front.

1. **Resolution is lazy.** Importing ``src.registry`` imports neither torch nor any
   method module. A key resolves to a class only when it is asked for, so a sweep of linear
   methods never pays for the diffusion import, and a method whose module is missing or fails to import
   does not break the whole runner: its keys
   raise :class:`MethodUnavailable`, which ``run_sweep`` records as an ordinary failure.
2. **The spec carries everything the runner needs to schedule a method**: which family it
   belongs to, whether it produces an ensemble, whether it wants the GPU, where its trained
   artefact lives, and which callable trains it when training is an explicit sweep stage
   rather than something ``fit()`` does on its own.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

from src import paths

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.base import Reconstructor
    from src.config import RunConfig
    from src.datasets import FlowDataset

log = logging.getLogger(__name__)


class MethodUnavailable(RuntimeError):
    """A registry key is known but its implementing module cannot be imported."""


class UnknownMethod(KeyError):
    """A registry key is not part of the benchmark at all."""


# --------------------------------------------------------------------------------------
# Specs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MethodSpec:
    """Everything the runner needs to know about one registry key.

    Attributes
    ----------
    key
        The registry key, and the ``method`` column of the CSV.
    module, cls_name
        Where the :class:`~src.base.Reconstructor` implementation lives.
    family
        ``'control' | 'linear' | 'decoder' | 'operator' | 'diffusion' | 'debug'``.
    label
        Human-readable name for figures and tables.
    is_sampler
        True when ``predict`` returns ``samples``, so the row carries both accuracy
        columns and the calibration columns.
    per_sensor_set
        True when the trained artefact depends on the sensor set (``sd``, ``sd_ens``,
        ``fno_spec``). Used only for reporting and for the moving-sensor guard.
    supports_moving
        False for the specialists, which are undefined when the sensors move (they are reported as "not applicable").
    prefers_gpu
        The method should be scheduled on the serial GPU queue.
    model_subdir
        Sub-folder of ``models`` holding the trained artefact, or None when there is no
        artefact at all.
    trainer
        ``(module, function)`` invoked by an explicit ``stage: train`` sweep block. None
        means ``fit()`` trains (or loads) on its own, which is the case for every CPU
        method: ``sd`` and ``sd_ens`` train inside ``fit`` and cache by ``train_hash``.
    default_variant
        Merged under the sweep's own variant before the config is hashed, so that a
        registry key which implies a variant key (the three diffusion guidance modes, the
        ensemble size of ``sd_ens``) never depends on the sweep remembering to set it.
    """

    key: str
    module: str
    cls_name: str
    family: str
    label: str
    is_sampler: bool = False
    per_sensor_set: bool = False
    supports_moving: bool = True
    prefers_gpu: bool = False
    model_subdir: str | None = None
    trainer: tuple[str, str] | None = None
    default_variant: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_training_stage(self) -> bool:
        """True when a sweep should train this method before any evaluation cell runs.

        Either the method has a dedicated trainer (diffusion), or it caches an artefact
        that its own ``fit`` produces (the operator generalists), in which case the train
        stage is just "construct and fit once, serially, on the GPU".
        """
        return self.trainer is not None or self.model_subdir is not None


SPECS: dict[str, MethodSpec] = {
    "mean": MethodSpec(
        key="mean",
        module="src.linear.controls",
        cls_name="MeanField",
        family="control",
        label="Mean field",
    ),
    "voronoi": MethodSpec(
        key="voronoi",
        module="src.linear.controls",
        cls_name="VoronoiFill",
        family="control",
        label="Voronoi fill",
    ),
    "gpod": MethodSpec(
        key="gpod",
        module="src.linear.gappy_pod",
        cls_name="GappyPOD",
        family="linear",
        label="Gappy POD (ridge, GCV)",
        #  GappyPOD.predict ignores its ``ss`` argument and reuses the Theta built in
        # fit(), so a per-frame sensor list would silently score readings from the moved
        # sensors against the base positions. Until that is addressed upstream, a moving
        # cell fails loudly instead of writing a wrong number.
        supports_moving=False,
        default_variant={"r": "p", "lam": "gcv"},
    ),
    "bayes": MethodSpec(
        key="bayes",
        module="src.linear.bayes_linear",
        cls_name="BayesLinear",
        family="linear",
        label="Bayesian linear",
        is_sampler=False,
        supports_moving=False,   # same upstream limitation as gpod, see the note above
        default_variant={"r": 256},
    ),
    "sd": MethodSpec(
        key="sd",
        module="src.decoders.shallow_decoder",
        cls_name="ShallowDecoder",
        family="decoder",
        label="Shallow decoder",
        per_sensor_set=True,
        supports_moving=False,
        model_subdir="sd",
    ),
    "sd_ens": MethodSpec(
        key="sd_ens",
        module="src.decoders.ensemble",
        cls_name="DeepEnsemble",
        family="decoder",
        label="Shallow decoder (deep ensemble)",
        is_sampler=True,
        per_sensor_set=True,
        supports_moving=False,
        model_subdir="sd",
        default_variant={"M": 10},
    ),
    #  puts both generalists behind one class in fno.py: OperatorReconstructor branches
    # on cfg.method to build a DeepONetSet or an FNO2d, and its fit() trains through
    # train_operator and caches by train_hash. So neither key needs an explicit trainer:
    # the sweep's `stage: train` block just constructs the class and calls fit().
    "deeponet": MethodSpec(
        key="deeponet",
        module="src.operators.fno",
        cls_name="OperatorReconstructor",
        family="operator",
        label="DeepONet (generalist)",
        prefers_gpu=True,
        model_subdir="deeponet",
    ),
    "fno": MethodSpec(
        key="fno",
        module="src.operators.fno",
        cls_name="OperatorReconstructor",
        family="operator",
        label="FNO (generalist)",
        prefers_gpu=True,
        model_subdir="fno",
    ),
    "fno_spec": MethodSpec(
        key="fno_spec",
        module="src.operators.fno",
        cls_name="SpecialistFNOReconstructor",
        family="operator",
        label="FNO (specialist)",
        per_sensor_set=True,
        supports_moving=False,
        prefers_gpu=True,
        model_subdir="fno_spec",
    ),
    "diff_dps": MethodSpec(
        key="diff_dps",
        module="src.diffusion.guided_sampler",
        cls_name="DiffusionReconstructor",
        family="diffusion",
        label="Diffusion (soft DPS)",
        is_sampler=True,
        prefers_gpu=True,
        model_subdir="diffusion",
        trainer=("src.diffusion.train_ddpm", "train_ddpm"),
        default_variant={"train_variant": "default"},
    ),
    "diff_replace": MethodSpec(
        key="diff_replace",
        module="src.diffusion.guided_sampler",
        cls_name="DiffusionReconstructor",
        family="diffusion",
        label="Diffusion (hard replacement)",
        is_sampler=True,
        prefers_gpu=True,
        model_subdir="diffusion",
        trainer=("src.diffusion.train_ddpm", "train_ddpm"),
        default_variant={"train_variant": "default"},
    ),
    "diff_phys": MethodSpec(
        key="diff_phys",
        module="src.diffusion.guided_sampler",
        cls_name="DiffusionReconstructor",
        family="diffusion",
        label="Diffusion (DPS + divergence)",
        is_sampler=True,
        prefers_gpu=True,
        model_subdir="diffusion",
        trainer=("src.diffusion.train_ddpm", "train_ddpm"),
        default_variant={"train_variant": "default"},
    ),
    # Not a benchmark method. It exists so that the failure path of run_sweep can be tested
    # end to end: a failure writes a record and the sweep continues).
    "_fail": MethodSpec(
        key="_fail",
        module="src.registry",
        cls_name="FailingReconstructor",
        family="debug",
        label="Deliberate failure",
    ),
}

#: Keys in the order the results are reported.
METHOD_ORDER: tuple[str, ...] = (
    "mean",
    "voronoi",
    "gpod",
    "bayes",
    "sd",
    "sd_ens",
    "deeponet",
    "fno",
    "fno_spec",
    "diff_dps",
    "diff_replace",
    "diff_phys",
)

BENCHMARK_METHODS: tuple[str, ...] = METHOD_ORDER
"""Every key that may legitimately appear in the results (``_fail`` excluded)."""


class FailingReconstructor:
    """Raises on ``fit``. Used only by ``tests/test_run_sweep.py``."""

    TRAIN_KEYS: tuple[str, ...] = ()

    def fit(self, ds: Any, cfg: Any, ss: Any, device: str) -> None:
        raise RuntimeError(
            "deliberate failure from registry key '_fail' (this is the test hook, "
            "not a real benchmark method)"
        )

    def predict(self, y: Any, keep: Any, ss: Any, snapshot_idx: Any) -> Any:
        raise RuntimeError("FailingReconstructor never fits, so it never predicts")


# --------------------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------------------


def spec(key: str) -> MethodSpec:
    """The :class:`MethodSpec` of ``key``; raises :class:`UnknownMethod` if unregistered."""
    try:
        return SPECS[key]
    except KeyError:
        raise UnknownMethod(
            f"unknown method {key!r}; registered keys are {sorted(SPECS)}"
        ) from None


def get(key: str) -> "type[Reconstructor]":
    """Import and return the class implementing ``key``.

    Raises
    ------
    UnknownMethod
        The key is not in the registry at all.
    MethodUnavailable
        The key is registered but its module or class is missing, for example when an optional
        dependency is not installed.
    """
    sp = spec(key)
    try:
        module = importlib.import_module(sp.module)
    except Exception as exc:  # ImportError, but a broken module raises anything
        raise MethodUnavailable(
            f"method {key!r} needs {sp.module}, which failed to import: {exc}"
        ) from exc
    try:
        return getattr(module, sp.cls_name)
    except AttributeError as exc:
        raise MethodUnavailable(
            f"method {key!r} needs {sp.module}.{sp.cls_name}, which does not exist"
        ) from exc


def train_keys(key: str) -> tuple[str, ...]:
    """``TRAIN_KEYS`` of the class behind ``key``."""
    return tuple(getattr(get(key), "TRAIN_KEYS", ()))


def available() -> list[str]:
    """Benchmark keys whose implementation imports cleanly right now."""
    out = []
    for key in BENCHMARK_METHODS:
        try:
            get(key)
        except (MethodUnavailable, UnknownMethod):
            continue
        out.append(key)
    return out


def unavailable() -> dict[str, str]:
    """Benchmark keys that cannot be resolved, mapped to the reason."""
    out: dict[str, str] = {}
    for key in BENCHMARK_METHODS:
        try:
            get(key)
        except (MethodUnavailable, UnknownMethod) as exc:
            out[key] = str(exc)
    return out


class _LazyRegistry(Mapping):
    """``REGISTRY``, resolved on access rather than at import."""

    def __getitem__(self, key: str) -> "type[Reconstructor]":
        return get(key)

    def __iter__(self) -> Iterator[str]:
        return iter(METHOD_ORDER)

    def __len__(self) -> int:
        return len(METHOD_ORDER)

    def __contains__(self, key: object) -> bool:
        return key in SPECS

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<LazyRegistry keys={list(METHOD_ORDER)}>"


REGISTRY: Mapping = _LazyRegistry()
"""``dict``-like mapping of registry key to reconstructor class (imports on access)."""


# --------------------------------------------------------------------------------------
# Config-level helpers used by run_sweep
# --------------------------------------------------------------------------------------


def apply_default_variant(cfg: "RunConfig") -> "RunConfig":
    """Merge the method's ``default_variant`` under ``cfg.variant`` and return the config.

    The sweep's own values win. This runs *before* hashing, so two sweeps that spell the
    same cell differently (one relying on the default, one stating it) share a ``run_id``.
    """
    sp = spec(cfg.method)
    if not sp.default_variant:
        return cfg
    merged = {**sp.default_variant, **dict(cfg.variant or {})}
    if merged == dict(cfg.variant or {}):
        return cfg
    return cfg.replace(variant=merged)


def artefact_train_hash(cfg: "RunConfig") -> str | None:
    """``train_hash`` of the trained artefact this config uses, or None when there is none."""
    from src.config import train_hash

    keys = train_keys(cfg.method)
    if not keys:
        return None
    return train_hash(cfg, keys)


def artefact_dir(cfg: "RunConfig", create: bool = False) -> Path | None:
    """``models/<subdir>/<train_hash>`` for ``cfg``, or None when there is no artefact."""
    sp = spec(cfg.method)
    if sp.model_subdir is None:
        return None
    th = artefact_train_hash(cfg)
    if th is None:
        return None
    return paths.model_dir(sp.model_subdir, th, create=create)


def artefact_is_complete(cfg: "RunConfig") -> bool:
    """True when the trained artefact of ``cfg`` already carries its ``done`` marker.

    ``sd_ens`` has no single artefact directory (each member is its own ``sd`` artefact),
    so it reports False and lets ``fit`` decide member by member.
    """
    if cfg.method == "sd_ens":
        return False
    d = artefact_dir(cfg)
    return d is not None and (d / "done").exists()


def run_trainer(cfg: "RunConfig", ds: "FlowDataset", device: str, **overrides: Any) -> Path:
    """Execute the explicit training stage of ``cfg`` and return the artefact directory."""
    sp = spec(cfg.method)
    if sp.trainer is None:
        raise MethodUnavailable(
            f"method {cfg.method!r} has no explicit training stage; fit() trains it"
        )
    mod_name, fn_name = sp.trainer
    try:
        module = importlib.import_module(mod_name)
        fn = getattr(module, fn_name)
    except Exception as exc:
        raise MethodUnavailable(
            f"trainer {mod_name}.{fn_name} for method {cfg.method!r} is unavailable: {exc}"
        ) from exc
    log.info("training %s (%s) on %s via %s.%s", cfg.method, cfg.dataset, device, mod_name, fn_name)
    return Path(fn(ds, cfg, device=device, **overrides))


if __name__ == "__main__":  # pragma: no cover - manual inspection
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log.info("available   : %s", available())
    for key, why in unavailable().items():
        log.warning("unavailable : %-10s %s", key, why)
