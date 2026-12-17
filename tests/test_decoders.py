"""Tests for shallow decoders and deep ensembles.

Every test below builds a
lightweight, structurally-compatible stand-in via :func:`make_sensor_set` instead of
importing it: an object with the four attributes ``ShallowDecoder`` actually touches
(``pix``, ``rows``, ``p``, ``iy``, ``ix``), all derived from ``FlowDataset.valid_pix`` the
same way the real ``SensorSet`` would. Nothing in ``src/decoders`` imports ``src.sensors``.

All models here are tiny and CPU-only; ``variant['max_epochs']``/``['patience']`` are cut
well below the initial production defaults (400 / 50) to keep every test under about a
minute.
"""

from __future__ import annotations

import logging
import shutil
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src import paths
from src.config import RunConfig
from src.datasets import FlowDataset, flatten, get_split, load_dataset
from src.decoders.ensemble import DeepEnsemble
from src.decoders.shallow_decoder import (
    ShallowDecoder,
    ShallowDecoderNet,
    clean_readings,
    pod_basis_from_train,
    sigma_vector,
)
from src.decoders.train_utils import train_mlp

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Local SensorSet stand-in (see module docstring)
# --------------------------------------------------------------------------------------


def make_sensor_set(ds: FlowDataset, p: int, kind: str = "even", seed: int = 0) -> SimpleNamespace:
    """``p`` valid pixels, structurally matching.3's ``SensorSet``.

    ``kind='even'`` spreads the sensors across the valid pixels (a stand-in for QR/uniform
    placement, good enough to condition the low-order synthetic modes well);
    ``kind='random'`` draws them uniformly at random with a reproducible seed.
    """
    valid = ds.valid_pix
    if kind == "even":
        step = max(len(valid) // p, 1)
        chosen = list(range(0, len(valid), step))[:p]
        if len(chosen) < p:
            rest = [i for i in range(len(valid)) if i not in chosen]
            chosen += rest[: p - len(chosen)]
        pix = valid[np.array(sorted(chosen))]
    elif kind == "random":
        rng = np.random.default_rng(seed)
        pix = np.sort(rng.choice(valid, size=p, replace=False))
    else:
        raise ValueError(kind)
    rows = np.concatenate([pix, ds.Npix + pix]).astype(np.int64)
    iy = pix // ds.Nx
    ix = pix % ds.Nx
    return SimpleNamespace(pix=pix, rows=rows, p=p, kind=kind, seed=seed, iy=iy, ix=ix)


def rel_l2_np(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-snapshot relative L2 error in normalised units, valid pixels only (test-local)."""
    m = mask[None, None, :, :]
    num = np.sqrt(np.sum(((pred - truth) * m) ** 2, axis=(1, 2, 3)))
    den = np.sqrt(np.sum((truth * m) ** 2, axis=(1, 2, 3)))
    return num / np.maximum(den, 1e-12)


@pytest.fixture(scope="module", autouse=True)
def _cleanup_model_cache():
    """Remove the test-created models/sd(_ens) caches after this module finishes.

    Nothing else writes under these two method names, so it is safe for this
    module to own their cleanup entirely.
    """
    yield
    shutil.rmtree(paths.MODELS / "sd", ignore_errors=True)
    shutil.rmtree(paths.MODELS / "sd_ens", ignore_errors=True)


FAST_VARIANT: dict[str, Any] = {"max_epochs": 120, "patience": 25, "batch_size": 64}

# The three tests that use `big_ds` (2800 training snapshots, versus 672 for the default
# fixture) need fewer epochs at a larger batch size to stay comfortably under a minute each.
BIG_VARIANT: dict[str, Any] = {"max_epochs": 60, "patience": 15, "batch_size": 128}


@pytest.fixture(scope="module")
def big_ds(synthetic_factory) -> FlowDataset:
    """A longer-duration synthetic dataset for the three accuracy-sensitive tests below.

    The default 960-snapshot ``synthetic_ds`` fixture (raised from the documented default
    of 240 only to satisfy the split rule covers barely one and a half
    periods of its slowest time coefficient. A decoder trained on that train block sees a
    thin slice of the 6-dimensional coefficient trajectory and cannot be expected to
    interpolate accurately onto the val/test blocks' different phase, which is a data
    coverage artefact of the fixture, not a property of the decoder or the training loop
    being tested. 4000 snapshots covers enough periods that held-out accuracy is a
    meaningful signal again (verified empirically: the same architecture drops from
    rel_l2 ~0.16-0.5 at Nt=960 to ~0.01-0.2 at Nt=4000 on an otherwise identical cell).
    """
    path = synthetic_factory(Nt=4000, rank=6, seed=0)
    return load_dataset(str(path))


# --------------------------------------------------------------------------------------
# T1: fits a known low-rank map
# --------------------------------------------------------------------------------------


def test_decoder_fits_known_low_rank_map(big_ds: FlowDataset):
    """p >= rank clean sensors: the decoder must reach a small relative error on held-out data."""
    ds = big_ds
    rank = ds.meta["synthetic"]["rank"]
    p = rank + 2
    ss = make_sensor_set(ds, p, kind="even")

    cfg = RunConfig(
        dataset="synthetic", method="sd", variant=dict(BIG_VARIANT, kind="field"),
        p=p, placement="even", noise_pct=0.0, dropout_pct=0.0, train_seed=0,
    )
    dec = ShallowDecoder()
    dec.fit(ds, cfg, ss, device="cpu")

    x_test = get_split(ds, "test")
    y_test = clean_readings(ds, x_test, ss)
    keep = np.ones_like(y_test, dtype=bool)
    pred = dec.predict(y_test, keep, ss, ds.splits["test"])

    err = rel_l2_np(pred.mean, x_test, ds.mask)
    log.info("known low-rank map: p=%d rank=%d mean rel_l2=%.4g max=%.4g", p, rank, err.mean(), err.max())
    assert np.all(np.isfinite(pred.mean))
    assert pred.mean.shape == x_test.shape
    assert np.all(pred.mean[:, :, ~ds.mask] == 0.0)
    assert err.mean() < 0.05, f"decoder failed to fit the rank-{rank} map from p={p} clean sensors: {err.mean()}"


# --------------------------------------------------------------------------------------
# T2: noise augmentation demonstrably helps
# --------------------------------------------------------------------------------------


def test_noise_augmentation_helps(big_ds: FlowDataset):
    """Same architecture, trained with vs without noise augmentation, evaluated on the same
    noisy sensors: the augmented model must be more accurate."""
    ds = big_ds
    p = 4  # small p, big net relative to it: overfitting to clean readings is easy here
    ss = make_sensor_set(ds, p, kind="even")
    eval_noise_pct = 10.0

    cfg_aug = RunConfig(
        dataset="synthetic", method="sd", variant=dict(BIG_VARIANT, kind="field", tag="aug"),
        p=p, placement="even", noise_pct=eval_noise_pct, dropout_pct=0.0, train_seed=0,
    )
    cfg_clean = cfg_aug.replace(noise_pct=0.0, variant=dict(BIG_VARIANT, kind="field", tag="clean"))

    dec_aug = ShallowDecoder()
    dec_aug.fit(ds, cfg_aug, ss, device="cpu")
    dec_clean = ShallowDecoder()
    dec_clean.fit(ds, cfg_clean, ss, device="cpu")

    x_test = get_split(ds, "test")
    y_clean_test = clean_readings(ds, x_test, ss)
    sigma = sigma_vector(ds, ss, eval_noise_pct)
    rng = np.random.default_rng(12345)
    y_noisy_test = y_clean_test + rng.standard_normal(y_clean_test.shape).astype(np.float32) * sigma
    keep = np.ones_like(y_noisy_test, dtype=bool)

    pred_aug = dec_aug.predict(y_noisy_test, keep, ss, ds.splits["test"])
    pred_clean = dec_clean.predict(y_noisy_test, keep, ss, ds.splits["test"])

    err_aug = rel_l2_np(pred_aug.mean, x_test, ds.mask).mean()
    err_clean = rel_l2_np(pred_clean.mean, x_test, ds.mask).mean()
    log.info(
        "noise augmentation: with augmentation rel_l2=%.4g, without augmentation rel_l2=%.4g",
        err_aug, err_clean,
    )
    assert err_aug < err_clean, (
        f"noise-augmented model ({err_aug:.4g}) should beat the unaugmented model "
        f"({err_clean:.4g}) when both are evaluated on {eval_noise_pct}% noisy sensors"
    )


# --------------------------------------------------------------------------------------
# T3: dropout handling degrades gracefully
# --------------------------------------------------------------------------------------


def test_dropout_graceful(big_ds: FlowDataset):
    ds = big_ds
    p = 8
    ss = make_sensor_set(ds, p, kind="even")
    cfg = RunConfig(
        dataset="synthetic", method="sd", variant=dict(BIG_VARIANT, kind="field"),
        p=p, placement="even", noise_pct=1.0, dropout_pct=25.0, train_seed=0,
    )
    dec = ShallowDecoder()
    dec.fit(ds, cfg, ss, device="cpu")

    x_test = get_split(ds, "test")
    y_test = clean_readings(ds, x_test, ss)

    keep_full = np.ones_like(y_test, dtype=bool)
    pred_full = dec.predict(y_test, keep_full, ss, ds.splits["test"])

    n_drop = round(0.25 * p)
    keep_drop = np.ones_like(y_test, dtype=bool)
    keep_drop[:, :n_drop] = False
    keep_drop[:, p : p + n_drop] = False
    pred_drop = dec.predict(y_test * keep_drop, keep_drop, ss, ds.splits["test"])

    err_full = rel_l2_np(pred_full.mean, x_test, ds.mask).mean()
    err_drop = rel_l2_np(pred_drop.mean, x_test, ds.mask).mean()
    log.info("dropout: full-sensor rel_l2=%.4g, 25%% dropout rel_l2=%.4g", err_full, err_drop)

    assert np.all(np.isfinite(pred_drop.mean))
    assert pred_drop.mean.shape == x_test.shape
    # graceful: worse than full sensors, but nowhere near the mean-field floor (rel_l2 = 1)
    assert err_drop < 1.0
    assert err_drop >= err_full - 1e-6


# --------------------------------------------------------------------------------------
# T4: POD-head variant reconstructs exactly in span(Psi)
# --------------------------------------------------------------------------------------


def test_pod_head_variant_spans_basis(synthetic_ds: FlowDataset):
    ds = synthetic_ds
    p = 8
    r_head = 4
    ss = make_sensor_set(ds, p, kind="even")
    cfg = RunConfig(
        dataset="synthetic", method="sd",
        variant=dict(FAST_VARIANT, kind="pod_head", r_head=r_head),
        p=p, placement="even", noise_pct=0.0, dropout_pct=0.0, train_seed=0,
    )
    dec = ShallowDecoder()
    dec.fit(ds, cfg, ss, device="cpu")
    assert dec.n_params > 0

    x_test = get_split(ds, "test")[:16]
    y_test = clean_readings(ds, x_test, ss)
    keep = np.ones_like(y_test, dtype=bool)
    pred = dec.predict(y_test, keep, ss, ds.splits["test"][:16])

    psi = pod_basis_from_train(ds, cfg, r_head)
    psi_r = psi[:, :r_head]
    field_flat = flatten(pred.mean).astype(np.float64)
    coeffs = field_flat @ psi_r
    recon = coeffs @ psi_r.T
    residual = field_flat - recon
    rel_resid = np.linalg.norm(residual, axis=1) / np.maximum(np.linalg.norm(field_flat, axis=1), 1e-12)
    log.info("POD-head span residual: max rel residual = %.3g", rel_resid.max())
    assert np.all(rel_resid < 1e-4)


# --------------------------------------------------------------------------------------
# T5: ensemble determinism
# --------------------------------------------------------------------------------------


def test_ensemble_determinism_and_spread(synthetic_ds: FlowDataset):
    ds = synthetic_ds
    p = 8
    ss = make_sensor_set(ds, p, kind="even")
    ens_variant = dict(FAST_VARIANT, kind="field", max_epochs=40, patience=15, M=3)

    def make_cfg(train_seed: int) -> RunConfig:
        return RunConfig(
            dataset="synthetic", method="sd_ens", variant=ens_variant,
            p=p, placement="even", noise_pct=1.0, dropout_pct=0.0, train_seed=train_seed,
        )

    x_test = get_split(ds, "test")[:8]
    y_test = clean_readings(ds, x_test, ss)
    keep = np.ones_like(y_test, dtype=bool)
    idx = ds.splits["test"][:8]

    ens_seed0_a = DeepEnsemble()
    ens_seed0_a.fit(ds, make_cfg(0), ss, device="cpu")
    pred_a = ens_seed0_a.predict(y_test, keep, ss, idx)

    ens_seed0_b = DeepEnsemble()
    ens_seed0_b.fit(ds, make_cfg(0), ss, device="cpu")
    pred_b = ens_seed0_b.predict(y_test, keep, ss, idx)

    assert np.allclose(pred_a.mean, pred_b.mean, atol=1e-5, rtol=1e-4), (
        "two ensembles fit from the same RunConfig (same seed) must agree"
    )

    assert pred_a.samples is not None and pred_a.std is not None
    spread_within = float(pred_a.std.mean())
    log.info("ensemble same-seed spread (mean per-pixel std across members) = %.4g", spread_within)
    assert spread_within > 1e-6, "members of one ensemble must not be identical to each other"

    ens_seed1 = DeepEnsemble()
    ens_seed1.fit(ds, make_cfg(1), ss, device="cpu")
    pred_c = ens_seed1.predict(y_test, keep, ss, idx)
    diff = float(np.abs(pred_c.mean - pred_a.mean).max())
    log.info("ensemble cross-seed max |mean difference| = %.4g", diff)
    assert diff > 1e-4, "a different base seed must give a genuinely different ensemble"


# --------------------------------------------------------------------------------------
# T6: rel_l2 of the ensemble mean <= average member rel_l2 (Jensen / triangle inequality)
# --------------------------------------------------------------------------------------


def test_ensemble_mean_beats_average_member(synthetic_ds: FlowDataset):
    ds = synthetic_ds
    p = 8
    ss = make_sensor_set(ds, p, kind="even")
    cfg = RunConfig(
        dataset="synthetic", method="sd_ens",
        variant=dict(FAST_VARIANT, kind="field", max_epochs=40, patience=15, M=3),
        p=p, placement="even", noise_pct=1.0, dropout_pct=0.0, train_seed=2,
    )
    ens = DeepEnsemble()
    ens.fit(ds, cfg, ss, device="cpu")

    x_test = get_split(ds, "test")
    y_test = clean_readings(ds, x_test, ss)
    keep = np.ones_like(y_test, dtype=bool)
    pred = ens.predict(y_test, keep, ss, ds.splits["test"])

    rel_l2_mean = rel_l2_np(pred.mean, x_test, ds.mask)
    member_errs = np.stack(
        [rel_l2_np(pred.samples[m], x_test, ds.mask) for m in range(pred.samples.shape[0])], axis=0
    )
    rel_l2_sample_avg_per_snap = member_errs.mean(axis=0)

    log.info(
        "ensemble accuracy: rel_l2(mean)=%.4g, rel_l2_sample (mean over members)=%.4g",
        rel_l2_mean.mean(), rel_l2_sample_avg_per_snap.mean(),
    )
    assert np.all(rel_l2_mean <= rel_l2_sample_avg_per_snap + 1e-6), (
        "the ensemble mean's error must be <= the average member error at every snapshot "
        "(triangle inequality on the L2 norm)"
    )
    assert rel_l2_mean.mean() <= rel_l2_sample_avg_per_snap.mean()


# --------------------------------------------------------------------------------------
# T7: checkpoint and resume
# --------------------------------------------------------------------------------------


def test_checkpoint_resume(tmp_path):
    device = "cpu"
    p, n_out, n_samples = 3, 5, 128

    torch.manual_seed(777)
    X_all = torch.randn(n_samples, 4 * p)
    Y_all = torch.randn(n_samples, n_out)
    X_val = torch.randn(24, 4 * p)
    Y_val = torch.randn(24, n_out)

    def x_sensor_fn(idx: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        return X_all[idx]

    def make_net() -> ShallowDecoderNet:
        torch.manual_seed(4321)
        return ShallowDecoderNet(p=p, n_out=n_out)

    base_variant = {"batch_size": 16, "patience": 10_000, "lr": 1e-2}
    base_cfg = RunConfig(dataset="synthetic", method="sd", variant=base_variant, p=p)

    cfg_full = base_cfg.replace(variant=dict(base_variant, max_epochs=10))
    net_full = make_net()
    train_mlp(net_full, x_sensor_fn, Y_all, (X_val, Y_val), cfg_full, device, tmp_path / "full" / "log.csv")

    cfg_part = base_cfg.replace(variant=dict(base_variant, max_epochs=5))
    net_resume = make_net()
    train_mlp(net_resume, x_sensor_fn, Y_all, (X_val, Y_val), cfg_part, device, tmp_path / "resume" / "log.csv")

    # "kill" happened here; resume by asking for the full epoch budget at the same log path.
    cfg_resume = base_cfg.replace(variant=dict(base_variant, max_epochs=10))
    result = train_mlp(
        net_resume, x_sensor_fn, Y_all, (X_val, Y_val), cfg_resume, device, tmp_path / "resume" / "log.csv"
    )
    assert result["epochs_run"] == 10

    for (name, w_full), (_, w_resume) in zip(
        net_full.named_parameters(), net_resume.named_parameters()
    ):
        assert torch.allclose(w_full, w_resume, atol=1e-5, rtol=1e-4), (
            f"resumed weights for {name} diverge from an uninterrupted run of the same length"
        )
