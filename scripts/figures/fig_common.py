"""Shared helpers for the F04 / F08 to F10 / F12 figures and the T3 / T5 tables.

Everything here exists to enforce one thing: **every plotted or tabulated number is read
from one explicitly selected results row or run artefact, never from a mean over whatever
rows happened to match.**

* :func:`load_df` is the incrementally cached results frame (see ``results_cache``).
* :func:`select` and :func:`one` build the baseline-cell filter (QR placement, placement seed
  0, 1% Gaussian noise, noise seed 0, no dropout, static sensors, full training set, train
  seed 0, raw output) with a pinned method variant, and assert that exactly one row remains.
  The only place several rows legitimately survive is a sampler cell evaluated twice on
  different ``test_diff`` prefixes (a 16-snapshot sensitivity sweep and the 32-snapshot
  headline run share one variant string); there the row with the most snapshots is taken and
  the choice is printed.
* :func:`diffusion_row` pins the diffusion variant: 50 reverse steps, 8 members, default
  sample seed (no ``sample_seed`` key), and the guidance scale chosen on the validation split
  and stored in ``zeta_selection.json``.
* :func:`matched_mean` re-averages a per-snapshot metric over a fixed snapshot set so that
  methods evaluated on the full test split (the baselines) and on the ``test_diff`` prefix
  (diffusion) can be compared on identical snapshots.
* :func:`check_text` and :func:`save_checked` refuse drawn text or captions that carry an em
  dash, a raw method or dataset key, a file name or a stray backslash.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import paths
from scripts.figures import style
from scripts.figures.results_cache import load_results_cached

# --------------------------------------------------------------------------------------
# Display names (prose only; the registry key stays the key in code)
# --------------------------------------------------------------------------------------

SHORT_LABELS: dict[str, str] = {
    "mean": "Mean field",
    "voronoi": "Voronoi fill",
    "gpod": "Gappy POD",
    "bayes": "Bayesian linear",
    "sd": "Shallow decoder",
    "sd_ens": "Deep ensemble",
    "deeponet": "DeepONet",
    "fno": "FNO",
    "fno_spec": "FNO (specialist)",
    "diff_dps": "Diffusion (DPS)",
}


def short_label(key: str) -> str:
    return SHORT_LABELS.get(key, style.method_style(key).label)


#: velocity unit and vorticity conversion per dataset: (velocity label, vorticity label,
#: multiplier applied to d(velocity)/d(length) so the printed unit matches the label).
#: PIV: velocity in m/s, length in mm, so (m/s)/mm = 1000 1/s.
VORTICITY_UNITS: dict[str, tuple[str, str, float]] = {
    "piv_tsb": ("m/s", "1/s", 1.0e3),
    "cyl_re100": (r"$U_\infty$", r"$U_\infty/D$", 1.0),
    "cyl_re200": (r"$U_\infty$", r"$U_\infty/D$", 1.0),
    "kolm_re40": ("nondimensional", "nondimensional", 1.0),
}

#: The same units spelled out for captions (no mathtext, no backslashes).
VORTICITY_UNITS_PLAIN: dict[str, str] = {
    "piv_tsb": "1/s",
    "cyl_re100": "freestream velocity per cylinder diameter",
    "cyl_re200": "freestream velocity per cylinder diameter",
    "kolm_re40": "nondimensional units",
}
VELOCITY_UNITS_PLAIN: dict[str, str] = {
    "piv_tsb": "m/s",
    "cyl_re100": "freestream velocity units",
    "cyl_re200": "freestream velocity units",
    "kolm_re40": "nondimensional units",
}

#: Sensor placement and noise of the baseline cell, used in every caption.
BASELINE_TEXT = "QR-pivot placement, 1% Gaussian sensor noise, static sensors, raw (unprojected) output"

# --------------------------------------------------------------------------------------
# Results frame and row selection
# --------------------------------------------------------------------------------------

_DF: pd.DataFrame | None = None


def load_df() -> pd.DataFrame:
    """Results frame, built once per process through the incremental row cache."""
    global _DF
    if _DF is None:
        _DF = load_results_cached()
    return _DF


#: The baseline cell. ``None`` means "do not filter on this column".
BASE: dict[str, Any] = {
    "placement": "qr",
    "placement_seed": 0,
    "noise_pct": 1.0,
    "noise_model": "gaussian",
    "noise_seed": 0,
    "dropout_pct": 0.0,
    "dropout_seed": 0,
    "moving": 0,
    "n_train": -1,
    "train_seed": 0,
    "leray": 0,
}

#: Pinned variant string per method (the ``variant_json`` column) so a gappy POD cell with a
#: truncated rank, a ridge of zero, or a shallow decoder with a POD head is never mistaken
#: for the headline configuration.
VARIANT: dict[str, str] = {
    "mean": "{}",
    "voronoi": "{}",
    "gpod": '{"lam":"gcv","r":"p"}',
    "bayes": '{"r":256}',
    "sd": "{}",
    "sd_ens": '{"M":10}',
    "deeponet": "{}",
    "fno": "{}",
}

#: Evaluation split per method: samplers were scored on the ``test_diff`` prefix, everything
#: else on the full test split.
def default_split(method: str) -> str:
    return "test_diff" if method.startswith("diff_") else "test"


def selected_zeta() -> dict[str, float]:
    data = json.loads((paths.RESULTS / "zeta_selection.json").read_text(encoding="utf-8"))
    return {ds: float(v["zeta"]) for ds, v in data["datasets"].items()}


#: Training variant of the diffusion model behind the headline rows. Kolmogorov flow was
#: re-trained with circular padding on its periodic domain ("circ"); the earlier
#: zero-padded model (variant "default") is archived and must never be drawn.
DIFF_TRAIN_VARIANT: dict[str, str] = {"kolm_re40": "circ"}


def diffusion_train_variant(dataset: str) -> str:
    return DIFF_TRAIN_VARIANT.get(dataset, "default")


def _diff_variant_ok(vj: str, steps: int, zeta: float, sample_seed: int | None, train_variant: str = "default") -> bool:
    try:
        v = json.loads(vj)
    except json.JSONDecodeError:
        return False
    if v.get("steps") != steps or v.get("n_samples") != 8 or v.get("train_variant") != train_variant:
        return False
    if "zeta_phys" in v or "replace_target" in v:
        return False
    z = v.get("zeta")
    if not isinstance(z, str) or not z.startswith("float:") or abs(float(z[6:]) - zeta) > 1e-9:
        return False
    if sample_seed is None:
        return "sample_seed" not in v
    return v.get("sample_seed") == sample_seed


def select(
    df: pd.DataFrame,
    dataset: str,
    method: str,
    p: int | None,
    eval_split: str | None = None,
    **over: Any,
) -> pd.DataFrame:
    """Rows of the baseline cell for (dataset, method, p), with ``over`` replacing BASE entries.

    A value of ``None`` in ``over`` removes that filter. Diffusion rows additionally need the
    variant pinned, which :func:`diffusion_row` does; here a ``diff_dps`` call returns every
    diffusion variant at the cell.
    """
    crit = dict(BASE)
    crit.update(over)
    m = (df["dataset"] == dataset) & (df["method"] == method)
    if p is not None:
        m &= df["p"] == p
    split = eval_split or default_split(method)
    m &= df["eval_split"] == split
    for col, val in crit.items():
        if val is not None:
            m &= df[col] == val
    sub = df[m]
    if method in VARIANT:
        sub = sub[sub["variant_json"] == VARIANT[method]]
    return sub


def one(
    df: pd.DataFrame,
    dataset: str,
    method: str,
    p: int | None,
    eval_split: str | None = None,
    **over: Any,
) -> pd.Series | None:
    """The single row of a non-diffusion cell, or None if the cell has not been run."""
    sub = select(df, dataset, method, p, eval_split, **over)
    if sub.empty:
        return None
    if len(sub) != 1:
        raise AssertionError(
            f"{dataset}/{method}/p={p}: expected exactly one baseline row, found {len(sub)}: "
            f"{sub['run_id'].tolist()}"
        )
    return sub.iloc[0]


def diffusion_row(
    df: pd.DataFrame,
    dataset: str,
    p: int,
    steps: int = 50,
    zeta: float | None = None,
    sample_seed: int | None = None,
    verbose: bool = True,
    **over: Any,
) -> pd.Series | None:
    """The diffusion (DPS) headline row for (dataset, p), or None.

    Pins steps, member count, sample seed and the validation-selected guidance scale. If the
    same variant was evaluated twice on different ``test_diff`` prefixes, the row with the
    most snapshots is returned.
    """
    zmap = selected_zeta()
    z = zeta if zeta is not None else zmap.get(dataset)
    if z is None:
        return None
    sub = select(df, dataset, "diff_dps", p, "test_diff", **over)
    if sub.empty:
        return None
    tv = diffusion_train_variant(dataset)
    sub = sub[[_diff_variant_ok(v, steps, z, sample_seed, tv) for v in sub["variant_json"]]]
    if sub.empty:
        return None
    if len(sub) > 1:
        sub = sub.sort_values("n_test", ascending=False, kind="mergesort")
        top = sub[sub["n_test"] == sub["n_test"].iloc[0]]
        if len(top) != 1:
            raise AssertionError(
                f"{dataset}/diff_dps/p={p}: {len(top)} rows tie on n_test: {top['run_id'].tolist()}"
            )
        if verbose:
            print(
                f"[PICK] {dataset} diffusion p={p}: {len(sub)} rows share the variant "
                f"(n_test {sub['n_test'].tolist()}); taking the {int(top['n_test'].iloc[0])}-snapshot run "
                f"{top['run_id'].iloc[0]}"
            )
        return top.iloc[0]
    return sub.iloc[0]


def method_row(df: pd.DataFrame, dataset: str, method: str, p: int, verbose: bool = True, **over: Any) -> pd.Series | None:
    """Dispatch: diffusion goes through :func:`diffusion_row`, everything else through :func:`one`."""
    if method == "diff_dps":
        return diffusion_row(df, dataset, p, verbose=verbose, **over)
    return one(df, dataset, method, p, **over)


# --------------------------------------------------------------------------------------
# Per-run artefacts
# --------------------------------------------------------------------------------------


def load_npz(run_id: str, name: str) -> dict[str, np.ndarray] | None:
    f = paths.RUNS / str(run_id) / name
    if not f.exists():
        return None
    with np.load(f) as d:
        return {k: d[k] for k in d.files}


_PS_CACHE: dict[str, dict[str, np.ndarray] | None] = {}


def per_snapshot(run_id: str) -> dict[str, np.ndarray] | None:
    if run_id not in _PS_CACHE:
        _PS_CACHE[run_id] = load_npz(run_id, "per_snapshot.npz")
    return _PS_CACHE[run_id]


_MATCHED_TABLE: pd.DataFrame | None = None

#: Per-snapshot metric name -> column of ``results_test_diff.csv`` (same naming as results.csv).
_TABLE_COLUMN = {
    "rel_l2": "rel_l2_mean", "crps": "crps_mean", "div_norm": "div_norm_mean",
    "spec_err": "spec_err_mean", "div_truth": "div_truth_mean",
}


def _matched_from_table(row: pd.Series, key: str) -> float | None:
    """Matched-set value of a run read from ``results_test_diff.csv`` instead of its artefact.

    Used when ``results/runs`` is not available (a fresh clone). That table holds every run
    re-scored on the matched snapshots, so the value equals the artefact average. For a
    dataset the table does not cover (cylinder Re 200) the run's own stored mean is returned,
    which is what the artefact path gives when there is no diffusion reference set.
    """
    global _MATCHED_TABLE
    col = _TABLE_COLUMN.get(key)
    if col is None:
        return None
    if _MATCHED_TABLE is None:
        _MATCHED_TABLE = matched_df()
    t = _MATCHED_TABLE
    hit = t[(t["run_id"].astype(str) == str(row["run_id"])) & (t["leray"] == int(row["leray"]))]
    if len(hit):
        v = hit.iloc[0][col]
        return None if pd.isna(v) else float(v)
    if str(row["dataset"]) not in set(t["dataset"].astype(str)):
        v = row.get(col)
        return None if v is None or pd.isna(v) else float(v)
    return None


def matched_mean(row: pd.Series, key: str, idx_set: np.ndarray | None) -> float | None:
    """Mean of per-snapshot metric ``key`` (e.g. ``rel_l2``, ``crps``) over ``idx_set``.

    ``idx_set=None`` averages over the run's own snapshots. Returns None if the artefact is
    missing or does not cover every wanted snapshot (so a partial overlap never passes as a
    matched comparison).
    """
    ps = per_snapshot(str(row["run_id"]))
    if ps is None:
        return _matched_from_table(row, key)
    col = f"{key}_leray{int(row['leray'])}"
    if col not in ps:
        return None
    vals = np.asarray(ps[col], dtype=np.float64)
    if idx_set is None:
        return float(np.mean(vals))
    sel = np.isin(ps["idx"], idx_set)
    if int(sel.sum()) != len(idx_set):
        return None
    return float(np.mean(vals[sel]))


def matched_picp(row: pd.Series, idx_set: np.ndarray | None) -> np.ndarray | None:
    """Coverage at (50, 80, 95)% averaged over ``idx_set`` snapshots, or None."""
    ps = per_snapshot(str(row["run_id"]))
    if ps is None:
        return None
    col = f"picp_leray{int(row['leray'])}"
    if col not in ps:
        return None
    cov = np.asarray(ps[col], dtype=np.float64)
    if idx_set is None:
        return cov.mean(axis=0)
    sel = np.isin(ps["idx"], idx_set)
    if int(sel.sum()) != len(idx_set):
        return None
    return cov[sel].mean(axis=0)


def snapshot_set(row: pd.Series | None) -> np.ndarray | None:
    """Snapshot indices a run was scored on."""
    if row is None:
        return None
    ps = per_snapshot(str(row["run_id"]))
    return None if ps is None else np.asarray(ps["idx"], dtype=np.int64)


def reference_set(df: pd.DataFrame, dataset: str) -> np.ndarray | None:
    """The diffusion headline snapshot set for ``dataset`` (p = 32), the matched-comparison set.

    None when no diffusion row exists for the dataset (its curves then use each method's own
    full-split row).
    """
    return snapshot_set(diffusion_row(df, dataset, 32, verbose=False))


_REF_CACHE: dict[str, np.ndarray | None] = {}


def ref_set(df: pd.DataFrame, dataset: str) -> np.ndarray | None:
    """Cached :func:`reference_set` (the matched snapshot set of ``dataset``)."""
    if dataset not in _REF_CACHE:
        _REF_CACHE[dataset] = reference_set(df, dataset)
    return _REF_CACHE[dataset]


def matched_rel(df: pd.DataFrame, row: pd.Series | None, dataset: str, key: str = "rel_l2") -> float | None:
    """Per-snapshot metric of ``row`` re-averaged over the dataset's matched snapshot set.

    On a dataset without diffusion rows the matched set is None and the run's own full test
    split is averaged (same number as the stored row value).
    """
    if row is None:
        return None
    return matched_mean(row, key, ref_set(df, dataset))


def matched_df() -> pd.DataFrame:
    """The matched-snapshot results table ``results/results_test_diff.csv`` (every row
    re-scored on the first 32 ``test_diff`` snapshots, 16 on cylinder Re 100; Re 200 absent)."""
    return pd.read_csv(paths.RESULTS / "results_test_diff.csv", low_memory=False)


LERAY_METHODS: tuple[str, ...] = ("mean", "voronoi", "gpod", "bayes", "sd", "sd_ens", "deeponet", "fno", "diff_dps")


def leray_table(df: pd.DataFrame, dataset: str, p: int = 32, methods: tuple[str, ...] = LERAY_METHODS) -> pd.DataFrame:
    """Raw against Leray-projected metrics of the baseline cell at sensor count ``p``.

    One row per method that has both the ``leray = 0`` and the ``leray = 1`` row of the
    baseline cell. Every value is re-averaged from the per-snapshot record over the dataset's
    matched snapshot set (:func:`matched_rel`), so diffusion (scored on a prefix of the
    diffusion evaluation split) and the methods scored on the full test split are compared on
    identical fields. ``div_truth`` is the divergence of the truth itself on those snapshots.
    """
    out = []
    for m in methods:
        r0 = method_row(df, dataset, m, p, verbose=False)
        r1 = method_row(df, dataset, m, p, verbose=False, leray=1)
        if r0 is None or r1 is None:
            continue
        rec = {"method": m, "run_raw": str(r0["run_id"]), "run_proj": str(r1["run_id"])}
        for key, name in (("rel_l2", "rel"), ("div_norm", "div"), ("spec_err", "spec"), ("div_truth", "div_truth")):
            rec[f"{name}_raw"] = matched_rel(df, r0, dataset, key)
            rec[f"{name}_proj"] = matched_rel(df, r1, dataset, key)
        out.append(rec)
    return pd.DataFrame(out)


def linear_y_limits(ax, values, top_pad: float = 1.08) -> None:
    """Linear y limits. Anchored at zero unless the data sit high on the axis (smallest
    value above 0.3 of the largest), when the axis starts just below the data instead, so
    a band of curves near the top is not squeezed into a strip with empty space below."""
    lo, hi = min(values), max(values)
    top = hi * top_pad
    if lo > 0.3 * hi:
        bottom = max(0.0, np.floor((lo - 0.08 * (hi - lo)) * 10.0) / 10.0)
    else:
        bottom = 0.0
    ax.set_ylim(bottom, top)


def fit_top_legend(fig, pad_in: float = 0.06) -> None:
    """Make room for a figure legend anchored at the top edge.

    The default subplot top (0.88 of the height) leaves a fixed fraction of the figure for
    the legend, so on a shorter figure a two- or three-row legend lands on the panel titles.
    This measures the legend and whatever sticks out above the top row of axes (titles,
    tick labels) and moves the panels down by exactly that much.
    """
    if not fig.legends:
        return
    leg = fig.legends[-1]
    H = fig.get_figheight()
    dpi = fig.dpi
    axes = [ax for ax in fig.axes if ax.get_visible() and ax.get_label() != "<colorbar>"]

    # 1. Top margin first: changing hspace later does not move the top of the panels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    leg_h = leg.get_window_extent(renderer).height / dpi
    top = max(ax.get_position().y1 for ax in axes)
    over = 0.0
    for ax in axes:
        if abs(ax.get_position().y1 - top) < 1e-3:
            over = max(over, ax.get_tightbbox(renderer).y1 / dpi - top * H)
    # A GridSpec built with its own spacing (gridspec_kw) ignores fig.subplots_adjust, so
    # update the grids the axes actually sit in.
    grids = []
    for ax in axes:
        ss = ax.get_subplotspec()
        if ss is not None:
            gs = ss.get_topmost_subplotspec().get_gridspec()
            if gs not in grids:
                grids.append(gs)
    new_top = 1.0 - (leg_h + over + pad_in) / H
    fig.subplots_adjust(top=new_top)
    for gs in grids:
        gs.update(top=new_top)

    # 2. The gap between panel rows is a fraction of the panel height, so on a shorter
    # figure the x-axis label of one row reaches the titles of the next. Open it until the
    # labels of adjacent rows clear each other by row_gap_in.
    row_gap_in = 0.16
    for _ in range(12):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        rows = sorted({round(ax.get_position().y1, 4) for ax in axes}, reverse=True)
        if len(rows) < 2:
            break
        worst = None
        for upper, lower in zip(rows[:-1], rows[1:]):
            up = [ax for ax in axes if round(ax.get_position().y1, 4) == upper]
            lo = [ax for ax in axes if round(ax.get_position().y1, 4) == lower]
            gap = (min(ax.get_tightbbox(renderer).y0 for ax in up)
                   - max(ax.get_tightbbox(renderer).y1 for ax in lo)) / dpi
            worst = gap if worst is None else min(worst, gap)
        if worst >= row_gap_in:
            break
        for gs in grids or [None]:
            if gs is None:
                fig.subplots_adjust(hspace=fig.subplotpars.hspace + 0.06)
            else:
                cur = gs.hspace if gs.hspace is not None else fig.subplotpars.hspace
                gs.update(hspace=cur + 0.06)


def log_y_axis(ax, label: str = r"relative $L_2$ error (log scale)", force_powers: bool = False) -> None:
    """Logarithmic y axis with labelled ticks at 1, 2 and 5 per decade only (the default minor
    labels at every integer overprint each other on a multi-decade axis)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.set_yscale("log")

    lo, hi = ax.get_ylim()
    # One format per axis: plain decimals when every tick is at least 0.001, otherwise
    # powers of ten throughout, so an axis never mixes "0.001" with "10^-4". Never the
    # Python e-notation string ("5e-05"), which must not appear in a figure.
    powers = force_powers or lo < 1e-3

    def _label(v, _):
        if not powers:
            return f"{v:g}"
        e = int(np.floor(np.log10(v) + 1e-9))
        m = v / 10.0**e
        return rf"$10^{{{e}}}$" if abs(m - 1) < 1e-6 else rf"${m:g}\times10^{{{e}}}$"

    fmt = FuncFormatter(_label)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=20))
    narrow = hi / lo < 30
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2.0, 3.0, 5.0) if narrow else (2.0, 5.0), numticks=20))
    ax.yaxis.set_major_formatter(fmt)
    # Label the 2 and 5 minor ticks only on a short decimal axis; on a long axis or a
    # power-of-ten axis they crowd the decades. Minor labels share the major label size.
    ax.yaxis.set_minor_formatter(fmt if (hi / lo < 1e3 and not powers) else NullFormatter())
    from matplotlib import rcParams
    ax.tick_params(axis="y", which="minor", labelsize=rcParams["ytick.labelsize"], length=2.5)
    ax.set_ylabel(label)


# --------------------------------------------------------------------------------------
# Dataset geometry (sidecar JSON and HDF5 mask only; never the full field array)
# --------------------------------------------------------------------------------------

_GEOM: dict[str, dict[str, Any]] = {}


def geometry(dataset: str) -> dict[str, Any]:
    if dataset not in _GEOM:
        import h5py

        meta = json.loads(paths.processed_json(dataset).read_text(encoding="utf-8"))
        with h5py.File(paths.processed_h5(dataset), "r") as f:
            mask = f["mask"][()].astype(bool)
        _GEOM[dataset] = {
            "dx": float(meta["dx"]),
            "dy": float(meta["dy"]),
            "periodic_x": bool(meta["periodic_x"]),
            "periodic_y": bool(meta["periodic_y"]),
            "mask": mask,
            "Ny": int(meta["Ny"]),
            "Nx": int(meta["Nx"]),
            "n_train_full": int(meta["splits"]["n_train"]),
            "gallery": [int(i) for i in meta["splits"]["gallery"]],
            "wall_row": int(meta["wall_row"]),
            "length_unit": str(meta.get("length_unit", "")),
            "nu": (meta.get("provenance", {}).get("solver_params") or {}).get("nu"),
        }
    return _GEOM[dataset]


def plain_label(dataset: str) -> str:
    """Dataset name in prose for captions (no config key, no mathtext). The Kolmogorov
    viscosity is read from the dataset sidecar, never hard-coded."""
    if dataset == "kolm_re40":
        nu = geometry(dataset).get("nu")
        return f"Kolmogorov flow (viscosity {nu:g})" if nu is not None else "Kolmogorov flow"
    return {
        "piv_tsb": "PIV separation bubble",
        "cyl_re100": "cylinder wake at Re = 100",
        "cyl_re200": "cylinder wake at Re = 200",
    }.get(dataset, dataset)


def panel_title(dataset: str) -> str:
    """Short dataset title for panel headings (mathtext allowed)."""
    if dataset == "kolm_re40":
        nu = geometry(dataset).get("nu")
        return rf"Kolmogorov flow, $\nu = {nu:g}$" if nu is not None else "Kolmogorov flow"
    return {
        "piv_tsb": "PIV separation bubble",
        "cyl_re100": "Cylinder wake, Re = 100",
        "cyl_re200": "Cylinder wake, Re = 200",
    }.get(dataset, dataset)


def vorticity(field: np.ndarray, dataset: str) -> np.ndarray:
    """Vorticity ``dv/dx - du/dy`` of ``field`` ``(..., 2, Ny, Nx)``, in the unit of
    :data:`VORTICITY_UNITS`, NaN on masked pixels. Central differences (periodic where the
    dataset is periodic, one-sided at a non-periodic edge)."""
    g = geometry(dataset)
    f = np.asarray(field, dtype=np.float32)
    u, v = f[..., 0, :, :], f[..., 1, :, :]
    if g["periodic_x"]:
        dvdx = (np.roll(v, -1, axis=-1) - np.roll(v, 1, axis=-1)) / (2 * g["dx"])
    else:
        dvdx = np.gradient(v, g["dx"], axis=-1)
    if g["periodic_y"]:
        dudy = (np.roll(u, -1, axis=-2) - np.roll(u, 1, axis=-2)) / (2 * g["dy"])
    else:
        dudy = np.gradient(u, g["dy"], axis=-2)
    w = (dvdx - dudy) * VORTICITY_UNITS[dataset][2]
    return np.where(g["mask"], w, np.nan)


# --------------------------------------------------------------------------------------
# Text hygiene
# --------------------------------------------------------------------------------------

_FORBIDDEN_TOKENS = (
    "gpod", "bayes", "sd_ens", "diff_dps", "diff_phys", "diff_replace", "deeponet",
    "kolm_re40", "piv_tsb", "cyl_re100", "cyl_re200", "rel_l2", "crps_mean",
    "miscal_area", "test_diff", "results.csv", ".json", ".py", ".npz", "WP", "TODO",
)
_FORBIDDEN_RE = [re.compile(r"(?<![A-Za-z])" + re.escape(t) + r"(?![A-Za-z])") for t in _FORBIDDEN_TOKENS]


def _strip_math(s: str) -> str:
    return re.sub(r"\$[^$]*\$", "", s)


def text_problems(strings: list[str], what: str) -> list[str]:
    bad: list[str] = []
    for s in strings:
        if not s:
            continue
        plain = _strip_math(s)
        if "\u2014" in s:
            bad.append(f"{what}: em dash in {s!r}")
        if "\\" in plain:
            bad.append(f"{what}: literal backslash in {s!r}")
        if re.search(r"[A-Za-z0-9]_[A-Za-z0-9]", plain):
            bad.append(f"{what}: underscore identifier in {s!r}")
        for tok, rx in zip(_FORBIDDEN_TOKENS, _FORBIDDEN_RE):
            if rx.search(plain):
                bad.append(f"{what}: internal token {tok!r} in {s!r}")
    return bad


def figure_strings(fig) -> list[str]:
    out: list[str] = []
    for t in fig.findobj(match=lambda a: hasattr(a, "get_text") and hasattr(a, "get_visible")):
        if t.get_visible():
            txt = t.get_text()
            if txt and txt.strip():
                out.append(txt)
    return out


def check_text(fig, caption: str | None = None) -> None:
    probs = text_problems(figure_strings(fig), "figure")
    if caption:
        probs += text_problems([caption], "caption")
    if probs:
        raise AssertionError("text hygiene failed:\n  " + "\n  ".join(probs))


def save_checked(fig, name: str, caption: str) -> list[Path]:
    """Text-hygiene gate, then ``style.savefig`` (PDF, PNG, caption sidecar), then print paths."""
    check_text(fig, caption)
    written = style.savefig(fig, name, caption=caption)
    style.note_done(written)
    return written


def hdr(msg: str) -> None:
    print(f"\n=== {msg}")


def table_label(dataset: str) -> str:
    """Dataset name for a table cell (no mathtext)."""
    return plain_label(dataset)[0].upper() + plain_label(dataset)[1:]
