"""Figure 4: reconstruction gallery at p = 8 and p = 32.

One figure per (dataset, sensor count): the four fixed gallery snapshots of the test split,
the truth and every main method that has a row at the baseline cell (gappy POD, Bayesian
linear, shallow decoder, FNO when its rows exist, diffusion with soft DPS at the guidance
scale chosen on validation). QR placement, 1% Gaussian noise, raw (unprojected) output.

Quantity drawn: the **vorticity of the fluctuation field** (velocity minus the training
mean), omega = dv/dx - du/dy, computed from the stored gallery fields by central
differences. Vorticity is drawn rather than speed because it is what the eye uses to judge
a wake or a shear layer, and because a smooth blob that has the right speed but no
structure is visible in vorticity and invisible in speed. Every panel of a dataset, at both
sensor counts, shares one symmetric colour scale (the 99.5th percentile of |omega| over the
four truth snapshots), so a reconstruction that is weaker than the truth looks weaker.

Layout decision (documented because it bends the "two panels per row" rule): this is a
grid of axis-free images of the same field, the one case the sizing reference allows to
share a grid ("related small maps"). Splitting it into figures of two columns would put
the methods that are meant to be compared side by side on different pages. For the two
wide domains (PIV, cylinder) methods are rows and snapshots are columns so each strip stays
legible; for the square Kolmogorov domain methods are columns and snapshots are rows. Panels
carry no ticks, so there is no tick or axis-label collision to manage.

The number under each reconstruction is the relative L2 error of the velocity fluctuation
for that snapshot, read from the run's own per-snapshot record (exact, not recomputed from
the half-precision gallery fields). Diffusion panels show the mean of the 8 ensemble members.

Run with ``python -m scripts.figures.fig04_gallery`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401  (import first

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures import fig_common as C
from scripts.figures import style

NAME = "F04_gallery"
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
P_SHOW = (8, 32)
METHODS = ("gpod", "bayes", "sd", "deeponet", "fno", "diff_dps")
N_SNAP = 4
TRUTH_PCTILE = 99.5


def _gallery_for(df, dataset: str, method: str, p: int):
    row = C.method_row(df, dataset, method, p, verbose=False)
    if row is None:
        style.note_skip(NAME, f"{dataset} p={p} {C.short_label(method)}: no baseline row")
        return None
    gal = C.load_npz(str(row["run_id"]), "gallery.npz")
    ps = C.per_snapshot(str(row["run_id"]))
    if gal is None or ps is None or "mean_leray0" not in gal:
        style.note_skip(NAME, f"{dataset} p={p} {C.short_label(method)}: run artefacts missing")
        return None
    assert [int(i) for i in gal["gallery_idx"]] == C.geometry(dataset)["gallery"], (
        f"{dataset}/{method}: gallery snapshots differ from the dataset's fixed gallery split"
    )
    pos = [int(np.flatnonzero(ps["idx"] == g)[0]) for g in gal["gallery_idx"]]
    err = np.asarray(ps["rel_l2_leray0"], dtype=np.float64)[pos]
    return {"row": row, "gal": gal, "err": err}


def _draw(dataset: str, p: int, entries: dict, truth_w: np.ndarray, vmax: float, truth_gal) -> None:
    g = C.geometry(dataset)
    wide = g["Nx"] / g["Ny"] >= 1.8
    cols_methods = [m for m in METHODS if m in entries]
    names = ["Truth"] + [C.short_label(m) for m in cols_methods]
    fields = [truth_w] + [C.vorticity(entries[m]["gal"]["mean_leray0"], dataset) for m in cols_methods]
    errs = [None] + [entries[m]["err"] for m in cols_methods]
    n_items = len(names)

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.82")
    aspect = g["Ny"] / g["Nx"]

    if wide:
        nr, nc = n_items, N_SNAP
        panel_w = 1.45
        fig_w = 1.05 + panel_w * nc + 0.1
        row_h = panel_w * aspect + 0.22
        fig_h = row_h * nr + 0.55
    else:
        nr, nc = N_SNAP, n_items
        panel_w = 1.05
        fig_w = 0.62 + panel_w * nc + 0.1
        row_h = panel_w + 0.18
        fig_h = row_h * nr + 0.65

    fig, axes = plt.subplots(nr, nc, figsize=(fig_w, fig_h), squeeze=False,
                             gridspec_kw={"wspace": 0.04, "hspace": 0.38 if wide else 0.24})
    im = None
    for i_item in range(n_items):
        for s in range(N_SNAP):
            ax = axes[i_item][s] if wide else axes[s][i_item]
            im = ax.imshow(fields[i_item][s], origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax,
                           interpolation="nearest", aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            if errs[i_item] is not None:
                e_val = errs[i_item][s]
                ax.set_xlabel(f"{e_val:.3f}" if e_val >= 0.1 else f"{e_val:.4f}", fontsize=8, labelpad=1.0)
            # headers and row labels
            if wide:
                if i_item == 0:
                    ax.set_title(f"Snapshot {s + 1}", fontsize=8.5, pad=3)
                if s == 0:
                    ax.set_ylabel(names[i_item], rotation=0, ha="right", va="center", fontsize=8.5, labelpad=4)
            else:
                if s == 0:
                    _t = names[i_item].replace(" (", "\n(")
                    if "\n" not in _t and " " in _t:
                        _t = _t.replace(" ", "\n", 1)   # two-word titles on two lines
                    ax.set_title(_t, fontsize=8, pad=3)
                if i_item == 0:
                    ax.set_ylabel(f"Snapshot {s + 1}", fontsize=8, labelpad=3)

    unit = C.VORTICITY_UNITS[dataset][1]
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), location="bottom", fraction=0.035 if wide else 0.03,
                      pad=0.08, shrink=0.8, aspect=40)
    cb.set_label(f"fluctuation vorticity ({unit})", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)

    # ---- caption --------------------------------------------------------------------
    lx = g["Nx"] * g["dx"]
    ly = g["Ny"] * g["dy"]
    lunit = g["length_unit"]
    dps = entries.get("diff_dps")
    zeta = C.selected_zeta().get(dataset)
    miss = [C.short_label(m) for m in METHODS if m not in entries]
    caption = (
        f"Figure 4. Reconstructions of the four fixed gallery snapshots of the {C.plain_label(dataset)} "
        f"test split from p = {p} sensors ({C.BASELINE_TEXT}). Colour is the vorticity of the "
        f"fluctuation field (velocity minus the training mean), omega = dv/dx - du/dy, in {C.VORTICITY_UNITS_PLAIN[dataset]}; "
        f"one symmetric colour scale is shared by every panel of this dataset at both sensor "
        f"counts, with limits set to the {TRUTH_PCTILE:g}th percentile of |omega| over the four "
        "truth snapshots, so values beyond it saturate. "
        + ("Rows are the truth and the methods, columns are the snapshots. " if wide else
           "Columns are the truth and the methods, rows are the snapshots. ")
        + f"The domain is {lx:.3g} by {ly:.3g} {lunit}; "
        + ("the wall is at the bottom edge. " if g["wall_row"] == 0 else "")
        + ("Grey pixels are inside the cylinder and excluded from every metric. " if not g["mask"].all() else "")
        + "The number under each reconstruction is the relative L2 error of the velocity "
        "fluctuation for that snapshot, taken from the run's own per-snapshot record. "
        + (f"Diffusion shows the mean of 8 posterior samples (soft DPS, 50 reverse steps, guidance scale {zeta:g} "
           "chosen on the validation split). " if dps is not None and zeta is not None else "")
        + (f"Not shown because no run exists yet at this cell: {', '.join(miss)}. " if miss else "")
        + "This is a grid of axis-free images of one field, laid out as a single comparison "
        "rather than split into two-column figures."
    )
    C.save_checked(fig, f"{NAME}_{dataset}_p{p}", caption)


def main() -> int:
    style.apply_style()
    df = C.load_df()
    if df.empty:
        style.note_skip(NAME, "results table is empty")
        return 0

    for dataset in DATASETS:
        C.hdr(f"{NAME} {dataset}")
        # One colour scale per dataset, from the truth (identical in every run's gallery).
        truth_gal = None
        for p in P_SHOW:
            for m in ("bayes", "gpod"):
                e = _gallery_for(df, dataset, m, p)
                if e is not None:
                    truth_gal = e["gal"]["truth"]
                    break
            if truth_gal is not None:
                break
        if truth_gal is None:
            style.note_skip(NAME, f"{dataset}: no gallery artefact at all")
            continue
        truth_w = C.vorticity(truth_gal, dataset)
        vmax = float(np.nanpercentile(np.abs(truth_w), TRUTH_PCTILE))
        print(f"{dataset}: colour limit +-{vmax:.4g} {C.VORTICITY_UNITS[dataset][1]} "
              f"({TRUTH_PCTILE:g}th percentile of |truth vorticity|)")

        for p in P_SHOW:
            entries = {}
            for m in METHODS:
                e = _gallery_for(df, dataset, m, p)
                if e is None:
                    continue
                # every run must carry the same truth
                assert np.array_equal(e["gal"]["truth"], truth_gal), f"{dataset}/{m}: truth differs between runs"
                entries[m] = e
                print(f"  p={p:<3d} {C.short_label(m):<16s} run {e['row']['run_id']}  "
                      f"rel L2 per snapshot {np.round(e['err'], 4).tolist()}  "
                      f"(stored test mean {float(e['row']['rel_l2_mean']):.4f}, n_test {int(e['row']['n_test'])})")
            if not entries:
                style.note_skip(NAME, f"{dataset} p={p}: no method rows")
                continue
            _draw(dataset, p, entries, truth_w, vmax, truth_gal)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
