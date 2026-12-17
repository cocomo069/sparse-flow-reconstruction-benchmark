"""Data contract tests.

Everything here has a known answer: the split rule numbers are fixed by the contract, the synthetic fixture has an exactly known rank and exactly zero divergence, and the
config hash is checked against a value recomputed in a separate interpreter.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from data.preprocess_common import (
    MIN_NT,
    REQUIRED_ATTRS,
    bit_reversed_permutation,
    compute_norm_stats,
    split_indices,
    bit_reversed_test_diff,
    write_dataset,
)
from src import paths
from src.base import Prediction
from src.config import RunConfig, canonical_json, config_hash, derived_seed, train_hash
from src.datasets import (
    ContractError,
    FlowDataset,
    flatten,
    get_split,
    load_dataset,
    make_synthetic_dataset,
    make_synthetic_fields,
    to_physical,
    unflatten,
)

CODE_DIR = Path(paths.CODE)


# --------------------------------------------------------------------------------------
# Split rule
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "Nt, train, val, test",
    [
        (3580, (0, 2506), (2556, 2914), (2964, 3580)),  # piv_tsb
        (3200, (0, 2240), (2290, 2610), (2660, 3200)),  # cyl_re100 / cyl_re200
        (4000, (0, 2800), (2850, 3250), (3300, 4000)),  # kolm_re40
    ],
)
def test_split_rule_matches_the_contract(Nt, train, val, test):
    sp = split_indices(Nt)
    assert (int(sp["train"][0]), int(sp["train"][-1]) + 1) == train
    assert (int(sp["val"][0]), int(sp["val"][-1]) + 1) == val
    assert (int(sp["test"][0]), int(sp["test"][-1]) + 1) == test


def test_split_rule_rejects_too_few_snapshots():
    with pytest.raises(ValueError, match="too small"):
        split_indices(240)
    split_indices(MIN_NT)  # the documented minimum works


def test_bit_reversed_permutation_is_an_involution_and_a_permutation():
    perm = bit_reversed_permutation(64)
    assert sorted(perm.tolist()) == list(range(64))
    assert np.array_equal(perm[perm], np.arange(64))
    assert perm[:4].tolist() == [0, 32, 16, 48]


@pytest.mark.parametrize("n_test", [64, 92, 100, 540, 616, 700])
def test_test_diff_prefixes_stay_evenly_spread(n_test):
    test_idx = np.arange(1000, 1000 + n_test, dtype=np.int32)
    td = bit_reversed_test_diff(test_idx)
    assert td.size == 64
    assert np.unique(td).size == 64
    assert set(td.tolist()) <= set(test_idx.tolist())
    for prefix in (64, 32, 16, 8, 4):
        gaps = np.diff(np.sort(td[:prefix]))
        assert gaps.min() > 0
        assert gaps.max() <= 2 * gaps.min(), f"prefix {prefix} is not evenly spread"


# --------------------------------------------------------------------------------------
# write_dataset / load_dataset round trip
# --------------------------------------------------------------------------------------


def _random_case(tmp_path: Path, Nt: int = 900, Ny: int = 8, Nx: int = 12) -> tuple[Path, dict]:
    rng = np.random.default_rng(3)
    uv = rng.normal(size=(Nt, 2, Ny, Nx)) * np.array([2.0, 0.5])[None, :, None, None]
    uv += np.array([7.0, -1.0])[None, :, None, None]
    mask = np.ones((Ny, Nx), dtype=np.uint8)
    mask[2, 3] = 0
    mask[5:7, 8] = 0
    x = np.arange(Nx) * 0.25
    y = np.arange(Ny) * 0.25
    t = np.arange(Nt) * 0.01
    path = write_dataset(
        name="roundtrip",
        uv=uv,
        x=x,
        y=y,
        time=t,
        mask=mask,
        dx=0.25,
        dy=0.25,
        dt=0.01,
        periodic=(False, True),
        length_unit="mm",
        velocity_unit="m/s",
        time_unit="s",
        u_ref=25.0,
        reynolds=5000.0,
        wall_row=0,
        provenance={"source": "unit test", "doi": "none"},
        path=tmp_path / "roundtrip.h5",
    )
    return path, {"uv": uv, "mask": mask, "x": x, "y": y, "time": t}


def test_write_then_load_round_trips_exactly(tmp_path):
    path, ref = _random_case(tmp_path)
    ds = load_dataset(str(path))

    train = split_indices(ds.Nt)["train"]
    mean, scale, local_rms = compute_norm_stats(ref["uv"], ref["mask"], train)
    expected = (ref["uv"] - mean) / scale[None, :, None, None]
    expected *= ref["mask"].astype(bool)[None, None, :, :]

    assert np.array_equal(ds.mean, mean.astype(np.float32))
    assert np.array_equal(ds.scale, scale.astype(np.float32))
    assert np.array_equal(ds.local_rms, local_rms.astype(np.float32))
    assert np.array_equal(ds.fluct, expected.astype(np.float32))
    assert np.array_equal(ds.mask, ref["mask"].astype(bool))
    assert np.allclose(ds.x, ref["x"], atol=1e-6)
    assert np.allclose(ds.y, ref["y"], atol=1e-6)
    assert ds.periodic == (False, True)
    assert ds.wall_row == 0
    assert ds.u_ref == 25.0
    assert ds.dx == 0.25 and ds.dy == 0.25 and ds.dt == 0.01


def test_dtypes_are_exactly_as_specified(tmp_path):
    path, _ = _random_case(tmp_path)
    with h5py.File(path, "r") as f:
        assert f["fluct"].dtype == np.float32
        assert f["mean"].dtype == np.float32
        assert f["scale"].dtype == np.float32
        assert f["mask"].dtype == np.uint8
        assert f["x"].dtype == np.float32
        assert f["y"].dtype == np.float32
        assert f["time"].dtype == np.float32
        assert f["aux/local_rms"].dtype == np.float32
        for split in ("train", "val", "test", "test_diff", "gallery"):
            assert f[f"splits/{split}"].dtype == np.int32
        assert f["fluct"].chunks == (64, 2, 8, 12)
        assert f["fluct"].compression is None


def test_all_root_attributes_present(tmp_path):
    path, _ = _random_case(tmp_path)
    with h5py.File(path, "r") as f:
        attrs = dict(f.attrs)
        for name in REQUIRED_ATTRS:
            assert name in attrs, f"missing root attribute {name}"
        assert attrs["axis_order"] == "t,c,y,x"
        assert list(attrs["components"]) == ["u", "v"]
        assert attrs["mean_block"] == "train"
        assert int(attrs["contract_version"]) == 1
        assert bool(attrs["periodic_x"]) is True
        assert bool(attrs["periodic_y"]) is False


def test_sidecar_has_every_section(tmp_path):
    path, _ = _random_case(tmp_path)
    side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    for key in ("provenance", "verification", "preprocess_log", "stats", "splits",
                "file_sha256", "code_version"):
        assert key in side
    for key in ("div_truth_norm_mean", "div_truth_norm_std", "div_truth_leray_mean",
                "div_mean_field_norm", "wall_residual_truth", "energy_first_10_modes_frac"):
        assert key in side["stats"]
    assert len(side["splits"]["test_diff"]) == 64
    assert len(side["file_sha256"]) == 64
    assert side["code_version"] == paths.version()


def test_load_dataset_by_name_and_root(tmp_path):
    path, _ = _random_case(tmp_path)
    dest = tmp_path / "root" / "data" / "processed"
    dest.mkdir(parents=True)
    shutil.copy(path, dest / "kolm_re40.h5")
    shutil.copy(path.with_suffix(".json"), dest / "kolm_re40.json")
    ds = load_dataset("kolm_re40", root=tmp_path / "root")
    assert ds.Nt == 900


# --------------------------------------------------------------------------------------
# Loader-side invariants
# --------------------------------------------------------------------------------------


def test_train_block_mean_zero_and_unit_std(synthetic_ds: FlowDataset):
    block = get_split(synthetic_ds, "train").astype(np.float64)
    valid = synthetic_ds.mask
    assert np.abs(block.mean(axis=0)[:, valid]).max() < 1e-3
    std = block[:, :, valid].std(axis=(0, 2))
    assert np.abs(std - 1.0).max() < 1e-2


def test_masked_pixels_are_exactly_zero(synthetic_ds: FlowDataset):
    invalid = ~synthetic_ds.mask
    assert invalid.sum() == 5  # 2x2 hole plus one isolated pixel
    assert np.count_nonzero(synthetic_ds.fluct[:, :, invalid]) == 0


def test_splits_are_disjoint_contiguous_and_gapped(synthetic_ds: FlowDataset):
    sp = synthetic_ds.splits
    for key in ("train", "val", "test"):
        idx = sp[key]
        assert np.array_equal(idx, np.arange(idx[0], idx[0] + idx.size))
    assert np.intersect1d(sp["train"], sp["val"]).size == 0
    assert np.intersect1d(sp["val"], sp["test"]).size == 0
    assert np.intersect1d(sp["train"], sp["test"]).size == 0
    assert int(sp["val"][0] - sp["train"][-1] - 1) >= 50
    assert int(sp["test"][0] - sp["val"][-1] - 1) >= 50
    assert sp["test"][-1] == synthetic_ds.Nt - 1


def test_test_diff_and_gallery(synthetic_ds: FlowDataset):
    sp = synthetic_ds.splits
    td = sp["test_diff"]
    assert td.size == 64
    assert np.unique(td).size == 64
    assert np.all(np.isin(td, sp["test"]))
    for prefix in (32, 16, 8, 4):
        gaps = np.diff(np.sort(td[:prefix]))
        assert gaps.max() <= 2 * gaps.min()
    assert np.array_equal(sp["gallery"], td[:4])


def test_coordinates_uniform(synthetic_ds: FlowDataset):
    for arr, step in ((synthetic_ds.x, synthetic_ds.dx), (synthetic_ds.y, synthetic_ds.dy)):
        d = np.diff(np.asarray(arr, dtype=np.float64))
        assert np.max(np.abs(d - step)) <= 1e-5 * abs(step)


def test_local_rms_floor(synthetic_ds: FlowDataset):
    floor = 0.1 * synthetic_ds.scale.astype(np.float64)
    for c in range(2):
        assert synthetic_ds.local_rms[c].min() >= floor[c] * (1 - 1e-6)
    assert synthetic_ds.local_rms.max() > floor.max()  # the floor is not the whole story
    # at a valid pixel local_rms is the RMS of the physical fluctuation over the train block
    train = get_split(synthetic_ds, "train").astype(np.float64)
    phys = train * synthetic_ds.scale[None, :, None, None]
    rms = np.sqrt((phys**2).mean(axis=0))
    at_floor = rms < floor[:, None, None]
    ok = np.isclose(rms, synthetic_ds.local_rms, rtol=1e-5) | at_floor
    assert ok[:, synthetic_ds.mask].all()


@pytest.mark.real_data
def test_invariants_on_real_datasets(real_dataset: FlowDataset):
    # load_dataset asserts everything; this simply exercises it on real data when present.
    assert real_dataset.Nt > 0
    assert real_dataset.splits["test_diff"].size == 64


# --------------------------------------------------------------------------------------
# The loader actually rejects violations
# --------------------------------------------------------------------------------------


def test_loader_rejects_nonzero_masked_pixel(tmp_path, synthetic_path: Path):
    bad = tmp_path / "bad.h5"
    shutil.copy(synthetic_path, bad)
    shutil.copy(synthetic_path.with_suffix(".json"), bad.with_suffix(".json"))
    with h5py.File(bad, "r+") as f:
        mask = f["mask"][()]
        iy, ix = np.argwhere(mask == 0)[0]
        f["fluct"][0, 0, iy, ix] = 0.5
    with pytest.raises(ContractError, match="masked pixels"):
        load_dataset(str(bad))


def test_loader_rejects_missing_attribute(tmp_path, synthetic_path: Path):
    bad = tmp_path / "bad_attr.h5"
    shutil.copy(synthetic_path, bad)
    with h5py.File(bad, "r+") as f:
        del f.attrs["mean_block"]
    with pytest.raises(ContractError, match="missing root attributes"):
        load_dataset(str(bad))


def test_loader_rejects_broken_test_diff(tmp_path, synthetic_path: Path):
    bad = tmp_path / "bad_td.h5"
    shutil.copy(synthetic_path, bad)
    with h5py.File(bad, "r+") as f:
        td = f["splits/test_diff"][()]
        td[:32] = td[0]  # duplicates, and no longer evenly spread
        f["splits/test_diff"][...] = td
    with pytest.raises(ContractError):
        load_dataset(str(bad))


# --------------------------------------------------------------------------------------
# Accessors and conventions
# --------------------------------------------------------------------------------------


def test_get_split_shapes_and_truncation(synthetic_ds: FlowDataset):
    train = get_split(synthetic_ds, "train")
    assert train.shape == (synthetic_ds.splits["train"].size, 2, 16, 24)
    first100 = get_split(synthetic_ds, "train", n_train=100)
    assert first100.shape[0] == 100
    assert np.array_equal(first100, synthetic_ds.fluct[:100])
    assert get_split(synthetic_ds, "test_diff").shape[0] == 64
    assert get_split(synthetic_ds, "gallery").shape[0] == 4
    with pytest.raises(KeyError):
        get_split(synthetic_ds, "nope")


def test_flatten_index_convention(synthetic_ds: FlowDataset):
    ds = synthetic_ds
    x = ds.fluct[:3]
    flat = flatten(x)
    assert flat.shape == (3, ds.n)
    iy, ix, c = 5, 7, 1
    assert flat[2, c * ds.Npix + iy * ds.Nx + ix] == x[2, c, iy, ix]
    assert np.array_equal(unflatten(flat, ds), x)
    assert np.array_equal(unflatten(flatten(ds.fluct[0]), ds), ds.fluct[0])


def test_valid_rows_convention(synthetic_ds: FlowDataset):
    ds = synthetic_ds
    assert ds.valid_pix.size == int(ds.mask.sum())
    assert np.array_equal(
        ds.valid_rows, np.concatenate([ds.valid_pix, ds.Npix + ds.valid_pix])
    )
    flat = flatten(ds.fluct[0])
    dropped = np.setdiff1d(np.arange(ds.n), ds.valid_rows)
    assert np.all(flat[dropped] == 0.0)


def test_to_physical(synthetic_ds: FlowDataset):
    ds = synthetic_ds
    phys = to_physical(ds, ds.fluct[:2])
    assert phys.shape == (2, 2, ds.Ny, ds.Nx)
    for c in range(2):
        assert np.allclose(phys[:, c][:, ds.mask], ds.fluct[:2, c][:, ds.mask] * ds.scale[c])
    assert np.count_nonzero(phys[:, :, ~ds.mask]) == 0


# --------------------------------------------------------------------------------------
# The synthetic fixture: known rank, known modes, zero divergence
# --------------------------------------------------------------------------------------


def test_synthetic_truth_reproduces_fluct(synthetic_ds, synthetic_truth):
    modes = np.asarray(synthetic_truth["modes"])  # normalised units, mask applied
    coeffs = np.asarray(synthetic_truth["coeffs"])
    assert int(synthetic_truth["rank"]) == 6
    assert modes.shape == (6, 2, synthetic_ds.Ny, synthetic_ds.Nx)
    assert coeffs.shape == (synthetic_ds.Nt, 6)
    recon = np.einsum("tj,jcyx->tcyx", coeffs, modes)
    assert np.abs(recon - synthetic_ds.fluct).max() < 1e-5


def test_synthetic_fluctuation_has_exactly_rank_six(synthetic_ds):
    snaps = flatten(synthetic_ds.fluct).astype(np.float64)  # (Nt, n)
    sv = np.linalg.svd(snaps, compute_uv=False)
    assert sv[5] / sv[0] > 1e-3  # six genuinely present modes
    assert sv[6] / sv[0] < 1e-7  # and nothing beyond them but float32 storage round-off
    assert np.linalg.matrix_rank(snaps, tol=1e-6 * sv[0]) == 6


def _spectral_divergence(uv: np.ndarray, dx: float, dy: float) -> np.ndarray:
    Ny, Nx = uv.shape[-2:]
    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)
    u_hat = np.fft.fft2(uv[..., 0, :, :])
    v_hat = np.fft.fft2(uv[..., 1, :, :])
    return np.real(np.fft.ifft2(1j * kx[None, :] * u_hat + 1j * ky[:, None] * v_hat))


def test_synthetic_modes_are_divergence_free_to_machine_precision(synthetic_ds, synthetic_truth):
    modes = np.asarray(synthetic_truth["modes_unmasked_phys"])
    coeffs = np.asarray(synthetic_truth["coeffs"])
    dx, dy = synthetic_ds.dx, synthetic_ds.dy
    for j in range(modes.shape[0]):
        div = _spectral_divergence(modes[j], dx, dy)
        assert np.abs(div).max() < 1e-11 * max(1.0, np.abs(modes[j]).max())
    field = np.einsum("tj,jcyx->tcyx", coeffs[:8], modes)
    div = _spectral_divergence(field, dx, dy)
    assert np.abs(div).max() < 1e-11 * np.abs(field).max()


def test_synthetic_in_memory_builder_matches_the_file(synthetic_ds):
    fields = make_synthetic_fields(Ny=16, Nx=24, Nt=synthetic_ds.Nt, rank=6, seed=0)
    train = synthetic_ds.splits["train"]
    mean, scale, _ = compute_norm_stats(fields["uv"], fields["mask"], train)
    expected = (fields["uv"] - mean) / scale[None, :, None, None]
    expected *= fields["mask"].astype(bool)[None, None, :, :]
    assert np.abs(expected.astype(np.float32) - synthetic_ds.fluct).max() == 0.0


def test_synthetic_small_nt_is_raised_to_a_legal_value(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        path = make_synthetic_dataset(tmp_path / "small.h5", Nt=240)
    assert "split rule" in caplog.text
    ds = load_dataset(str(path))
    assert ds.Nt >= MIN_NT
    assert ds.splits["test_diff"].size == 64


def test_synthetic_variants(synthetic_factory):
    noisy = load_dataset(str(synthetic_factory(rank=4, noise=0.1, seed=2)))
    assert int(noisy.meta["synthetic"]["rank"]) == 4
    sv = np.linalg.svd(flatten(noisy.fluct).astype(np.float64), compute_uv=False)
    assert sv[4] / sv[0] > 1e-3  # noise fills the trailing spectrum on purpose


# --------------------------------------------------------------------------------------
# Config hashing and the Prediction container
# --------------------------------------------------------------------------------------


def test_config_hash_is_invariant_to_key_insertion_order():
    a = RunConfig(dataset="synthetic", method="gpod", variant={"r": "p", "lam": "gcv"})
    b = RunConfig(dataset="synthetic", method="gpod", variant={"lam": "gcv", "r": "p"})
    assert config_hash(a) == config_hash(b)
    nested_a = RunConfig(dataset="s", method="m", variant={"a": {"x": 1, "y": 2}, "b": [1, 2]})
    nested_b = RunConfig(dataset="s", method="m", variant={"b": [1, 2], "a": {"y": 2, "x": 1}})
    assert config_hash(nested_a) == config_hash(nested_b)
    assert canonical_json(nested_a.variant) == canonical_json(nested_b.variant)


def test_config_hash_changes_with_every_semantic_field():
    base = RunConfig(dataset="synthetic", method="gpod")
    seen = {config_hash(base)}
    for field_name, value in [
        ("dataset", "kolm_re40"),
        ("method", "bayes"),
        ("variant", {"r": 256}),
        ("p", 8),
        ("placement", "random"),
        ("placement_seed", 1),
        ("noise_pct", 5.0),
        ("noise_model", "outlier2"),
        ("noise_seed", 2),
        ("dropout_pct", 25.0),
        ("dropout_seed", 3),
        ("moving", True),
        ("train_seed", 4),
        ("n_train", 500),
        ("history", 3),
        ("eval_split", "test_diff"),
        ("n_eval", 32),
    ]:
        h = config_hash(base.replace(**{field_name: value}))
        assert h not in seen, f"{field_name} does not change the hash"
        seen.add(h)
    assert len(config_hash(base)) == 12


def test_config_hash_normalisation():
    assert config_hash(RunConfig("s", "m", p=32)) == config_hash(RunConfig("s", "m", p=32.0))
    assert config_hash(RunConfig("s", "m", moving=False)) == config_hash(
        RunConfig("s", "m", moving=0)
    )
    assert config_hash(RunConfig("s", "m", n_train=None)) == config_hash(
        RunConfig("s", "m", n_train=-1)
    )
    assert config_hash(RunConfig("s", "m", noise_pct=1.0)) != config_hash(
        RunConfig("s", "m", noise_pct=1.0000001)
    )


def test_config_hash_is_stable_across_processes():
    cfg = RunConfig(
        dataset="piv_tsb",
        method="diff_dps",
        variant={"zeta": 1.0, "steps": 50, "guidance": "dps", "nested": {"b": 2, "a": 1}},
        p=32,
        noise_pct=1.0,
    )
    here = config_hash(cfg)
    code = (
        "from src.config import RunConfig, config_hash;"
        "cfg = RunConfig(dataset='piv_tsb', method='diff_dps',"
        " variant={'nested': {'a': 1, 'b': 2}, 'steps': 50, 'guidance': 'dps', 'zeta': 1.0},"
        " p=32, noise_pct=1.0);"
        "print(config_hash(cfg))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(CODE_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == here


def test_train_hash_keys():
    cfg = RunConfig(dataset="kolm_re40", method="sd", variant={"train_variant": "base"}, p=8)
    keys = ("dataset", "method", "p", "placement", "placement_seed", "noise_pct", "train_seed")
    h = train_hash(cfg, keys)
    assert len(h) == 12
    # a field outside TRAIN_KEYS must not change the artefact key
    assert train_hash(cfg.replace(noise_seed=7, n_eval=16), keys) == h
    # a field inside it must
    assert train_hash(cfg.replace(p=32), keys) != h
    # the literal form lets the three diffusion methods share one trained model
    dps = RunConfig(dataset="kolm_re40", method="diff_dps", variant={"train_variant": "base"})
    rep = RunConfig(dataset="kolm_re40", method="diff_replace", variant={"train_variant": "base"})
    dkeys = ("dataset", "method=diffusion", "variant.train_variant", "train_seed")
    assert train_hash(dps, dkeys) == train_hash(rep, dkeys)
    with pytest.raises(KeyError):
        train_hash(cfg, ("not_a_field",))


def test_derived_seed_is_deterministic_and_in_range():
    cfg = RunConfig(dataset="synthetic", method="sd")
    s = derived_seed(cfg, "placement")
    assert s == derived_seed(cfg, "placement")
    assert 0 <= s < 2**31
    assert s != derived_seed(cfg, "dropout")


def test_prediction_shape_checks():
    pred = Prediction(mean=np.zeros((3, 2, 16, 24)))
    pred.check_shapes(16, 24)
    pred.samples = np.zeros((8, 3, 2, 16, 24))
    pred.std = np.zeros((1, 2, 16, 24))
    pred.check_shapes(16, 24)
    with pytest.raises(ValueError):
        Prediction(mean=np.zeros((3, 2, 8, 8))).check_shapes(16, 24)
