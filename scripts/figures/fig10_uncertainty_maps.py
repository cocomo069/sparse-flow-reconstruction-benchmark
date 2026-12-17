"""Figure 10: uncertainty maps at p = 32.

One figure per dataset. Rows are the three methods that carry a predictive spread (diffusion
with soft DPS, the deep ensemble of shallow decoders, the analytic Bayesian linear
posterior); the left column is the absolute error map of the velocity fluctuation and the
right column is the predicted standard deviation map, both for the **first fixed gallery
snapshot** of the test split, so error and predicted spread are drawn for the same field and
can be compared by eye.

Scalars drawn (both reduce the two velocity components to one map):

* error magnitude   ``E = sqrt((u_hat - u)^2 + (v_hat - v)^2)`` with ``u_hat`` the method's
  point estimate (ensemble mean for the samplers, posterior mean for Bayesian linear);
* predicted spread  ``S = sqrt(sigma_u^2 + sigma_v^2)`` with ``sigma`` the stored per-pixel
  standard deviation (sample standard deviation of the members, or the analytic posterior
  standard deviation).

The two panels of one row share a colour scale (the 99th percentile of that method's pooled
error and spread values), so a method that is over- or under-confident looks it. The scale
is per method, not per figure, because the methods differ by more than an order of magnitude
in error on the cylinder wake and a single scale would render the best method as a black
rectangle; every row has its own colour bar and the spatial mean of E and S is printed under
each panel so magnitudes can still be compared across rows. The console table also gives the
Pearson correlation between E and S.

Run with ``python -m scripts.figures.fig10_uncertainty_maps`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures import fig_common as C
from scripts.figures import style

NAME = "F10_uncertainty_maps"
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
P_SHOW = 32
METHODS = ("diff_dps", "sd_ens", "bayes")
SNAP = 0  # first fixed gallery snapshot
SCALE_PCTILE = 99.0


def _maps(gal: dict[str, np.ndarray], dataset: str):
    g = C.geometry(dataset)
    truth = gal["truth"][SNAP].astype(np.float32)
    mean = gal["mean_leray0"][SNAP].astype(np.float32)
    std = gal["std_leray0"][SNAP].astype(np.float32)
    err = np.sqrt(((mean - truth) ** 2).sum(axis=0))
    spr = np.sqrt((std ** 2).sum(axis=0))
    err = np.where(g["mask"], err, np.nan)
    spr = np.where(g["mask"], spr, np.nan)
    return err, spr


def main() -> int:
    style.apply_style()
    df = C.load_df()
    if df.empty:
        style.note_skip(NAME, "results table is empty")
        return 0

    for dataset in DATASETS:
        C.hdr(f"{NAME} {dataset}")
        g = C.geometry(dataset)
        entries = {}
        for m in METHODS:
            row = C.method_row(df, dataset, m, P_SHOW, verbose=True)
            if row is None:
                style.note_skip(NAME, f"{dataset}: {C.short_label(m)} at p={P_SHOW} has no row")
                continue
            gal = C.load_npz(str(row["run_id"]), "gallery.npz")
            if gal is None or "std_leray0" not in gal:
                style.note_skip(NAME, f"{dataset}: {C.short_label(m)} gallery has no std field")
                continue
            assert int(gal["gallery_idx"][SNAP]) == g["gallery"][SNAP]
            entries[m] = (row, *_maps(gal, dataset))
        if len(entries) < 2:
            style.note_skip(NAME, f"{dataset}: fewer than two methods with a spread at p={P_SHOW}, figure not drawn")
            continue

        vmaxes = {}
        for m, (row, err, spr) in entries.items():
            pooled = np.concatenate([err[~np.isnan(err)], spr[~np.isnan(spr)]])
            vmaxes[m] = float(np.percentile(pooled, SCALE_PCTILE))
            ok = ~np.isnan(err)
            corr = float(np.corrcoef(err[ok], spr[ok])[0, 1])
            print(f"  {C.short_label(m):<16s} run {row['run_id']}  colour limit 0 to {vmaxes[m]:.4g}  "
                  f"mean error {np.nanmean(err):.4g}  mean predicted std {np.nanmean(spr):.4g}  "
                  f"ratio std/error {np.nanmean(spr) / np.nanmean(err):.2f}  pixel correlation {corr:.2f}")

        # Methods run across the page and the two quantities down it, so the figure
        # spans the full text width at a fraction of the height of a stacked layout.
        wide = g["Nx"] / g["Ny"] >= 1.8
        nc = len(entries)
        aspect = g["Ny"] / g["Nx"]
        panel_w = 2.05 if wide else 1.6
        fig_w = 0.55 + nc * (panel_w + 0.18)
        row_h = panel_w * aspect + 0.36
        fig_h = 2 * row_h + (1.05 if wide else 0.95)
        fig, axes = plt.subplots(2, nc, figsize=(fig_w, fig_h), squeeze=False,
                                 gridspec_kw={"wspace": 0.12, "hspace": 0.32 if wide else 0.22})
        cmap = plt.get_cmap("magma").copy()
        cmap.set_bad("0.82")
        # a nondimensional field gets a bare "magnitude": "(nondimensional)" under each of
        # three narrow colour bars runs into the next one (units are in the caption)
        vlab = {"piv_tsb": "m/s", "kolm_re40": ""}.get(dataset, r"$U_\infty$")
        for j, (m, (row, err, spr)) in enumerate(entries.items()):
            im = None
            for i, fld in enumerate((err, spr)):
                ax = axes[i][j]
                im = ax.imshow(fld, origin="lower", cmap=cmap, vmin=0, vmax=vmaxes[m],
                               interpolation="nearest", aspect="equal")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_linewidth(0.5)
                ax.set_xlabel(f"mean {np.nanmean(fld):.3g}", fontsize=8, labelpad=1.5)
                if i == 0:
                    ax.set_title(C.short_label(m), fontsize=8.5, pad=3)
                if j == 0:
                    ax.set_ylabel("absolute error" if i == 0 else "predicted\nstandard deviation", fontsize=8)
            cb = fig.colorbar(im, ax=[axes[0][j], axes[1][j]], location="bottom", fraction=0.05,
                              pad=0.12 if wide else 0.08, aspect=22, shrink=0.9)
            cb.ax.tick_params(labelsize=8)
            cb.set_label(f"magnitude ({vlab})" if vlab else "magnitude", fontsize=8)

        unit = C.VELOCITY_UNITS_PLAIN[dataset]
        missing = [C.short_label(m) for m in METHODS if m not in entries]
        zeta = C.selected_zeta().get(dataset)
        caption = (
            f"Figure 10. Error and predicted uncertainty at p = {P_SHOW} sensors for the first fixed "
            f"gallery snapshot of the {C.plain_label(dataset)} test split ({C.BASELINE_TEXT}). "
            "Top row: absolute error of the velocity fluctuation, the length of the vector of "
            f"estimated-minus-true components, in {unit}, for the method's point estimate (the mean of the "
            "ensemble for diffusion and the deep ensemble, the posterior mean for Bayesian linear). "
            "Bottom row: the predicted standard deviation, the length of the vector of the two components' "
            "standard deviations, in the same units, from the per-pixel spread of the members (diffusion: 8 samples of soft DPS, 50 reverse "
            f"steps, guidance scale {zeta:g}; deep ensemble: 10 members) or the analytic posterior (Bayesian linear). "
            "The two panels of a column share one colour scale, set to the "
            f"{SCALE_PCTILE:g}th percentile of that method's pooled error and spread values, so a method whose "
            "spread is smaller than its error is visibly over-confident; the scale differs between columns (see "
            "the colour bars) because the methods differ by more than an order of magnitude in error on some "
            "datasets. The number under each panel is the spatial mean of the plotted quantity, which allows "
            "magnitudes to be compared across columns. "
            + ("Grey pixels are inside the cylinder. " if not g["mask"].all() else "")
            + (f"Not shown because no run exists yet at this cell: {', '.join(missing)}. " if missing else "")
        )
        C.save_checked(fig, f"{NAME}_{dataset}", caption)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
