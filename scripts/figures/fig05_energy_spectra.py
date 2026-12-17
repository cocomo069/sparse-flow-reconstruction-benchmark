"""Figure 5: energy spectra of reconstructions against truth.

Radially averaged kinetic-energy spectrum E(k) of the reconstructed field against the truth
at the baseline sensor budget (p = 32), one panel per dataset (2 x 2). A method that
under-predicts high-k energy is over-smoothing, which a bulk relative-L2 number cannot
distinguish from getting the large scales wrong.

Rewritten on the shared selection layer: every curve belongs to exactly one results row of
the baseline cell (QR placement, 1% Gaussian noise, noise seed 0, static sensors, full
training set, raw output; diffusion is the validation-selected guidance row), read through
``fig_common.method_row``, and the gallery arrays of that very run are the reconstructions
that are transformed (``src.physics.radial_spectrum``, the computation the stored
spectrum-error metric is built on). The four fixed held-out gallery snapshots are common to
every run of a dataset (asserted: the truth arrays are identical). The line is the mean of
E(k) over those four snapshots; the grey band is the min-to-max range of the **truth** over
them (a band per method would overprint the others and hide every curve).

Run with ``python -m scripts.figures.fig05_energy_spectra`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures import fig_common as C
from scripts.figures import style
from src.physics import radial_spectrum

NAME = "F05_energy_spectra"
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
METHODS = ("gpod", "bayes", "sd", "deeponet", "fno", "diff_dps")
P_BASELINE = 32

#: unit of E(k) (squared velocity) per dataset, for the y label
ENERGY_UNITS: dict[str, str] = {
    "piv_tsb": r"m$^2$/s$^2$",
    "kolm_re40": "nondimensional",
    "cyl_re100": r"$U_\infty^2$",
    "cyl_re200": r"$U_\infty^2$",
}


def _spectrum(uv: np.ndarray, dataset: str):
    g = C.geometry(dataset)
    k, E = radial_spectrum(np.asarray(uv, dtype=np.float64), g["dx"], g["dy"], (g["periodic_y"], g["periodic_x"]))
    return k, E


def main() -> int:
    style.apply_style()
    df = C.load_df()
    if df.empty:
        style.note_skip(NAME, "results table is empty")
        return 0

    fig, axes = plt.subplots(2, 2, figsize=(style.FULL_WIDTH_IN, 4.8), squeeze=False,
                             gridspec_kw={"wspace": 0.32, "hspace": 0.38})
    letters = iter("abcd")
    ratios: dict[str, dict[str, float]] = {}
    for k_ax, dataset in enumerate(DATASETS):
        ax = axes[k_ax // 2][k_ax % 2]
        C.hdr(f"{NAME} {dataset}")
        truth_gal = None
        ratios[dataset] = {}
        for m in METHODS:
            row = C.method_row(df, dataset, m, P_BASELINE, verbose=False)
            if row is None:
                style.note_skip(NAME, f"{dataset}: {C.short_label(m)} has no baseline row at p={P_BASELINE}")
                continue
            gal = C.load_npz(str(row["run_id"]), "gallery.npz")
            if gal is None or "mean_leray0" not in gal:
                style.note_skip(NAME, f"{dataset}: {C.short_label(m)} run {row['run_id']} has no gallery arrays")
                continue
            if truth_gal is None:
                truth_gal = gal["truth"]
                kt, Et = _spectrum(truth_gal, dataset)
                ax.plot(kt[1:], Et.mean(axis=0)[1:], color="black", linewidth=1.8, label="Truth", zorder=6)
                ax.fill_between(kt[1:], Et.min(axis=0)[1:], Et.max(axis=0)[1:], color="black", alpha=0.14, linewidth=0, zorder=1)
                truth_mean = Et.mean(axis=0)
            else:
                assert np.array_equal(gal["truth"], truth_gal), f"{dataset}/{m}: truth differs between runs"
            k, E = _spectrum(gal["mean_leray0"], dataset)
            Em = E.mean(axis=0)
            ms = style.method_style(m)
            ax.plot(k[1:], Em[1:], **ms.line_kwargs(label=C.short_label(m), markersize=2.5, linewidth=1.2, markevery=2))
            hi = k >= (k.max() / 2)
            ratios[dataset][m] = float(Em[hi].sum() / truth_mean[hi].sum())
            print(f"  {C.short_label(m):<16s} run {row['run_id']}  energy ratio to truth for k >= {k.max() / 2:g}: {ratios[dataset][m]:.4g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("wavenumber bin $k$")
        # E(k) is defined as the energy per bin in the caption; the short label keeps the
        # nondimensional one inside the panel height.
        ax.set_ylabel(f"$E(k)$ ({ENERGY_UNITS[dataset]})")
        ax.set_title(f"({next(letters)}) {C.panel_title(dataset)}", fontsize=8.5, loc="left")
        if not ax.lines:
            ax.text(0.5, 0.5, "no run yet", ha="center", va="center", transform=ax.transAxes, fontsize=8)

    handles, labels = [], []
    for row_axes in axes:
        for ax in row_axes:
            h, l = ax.get_legend_handles_labels()
            for hi_, li in zip(h, l):
                if li not in labels:
                    handles.append(hi_)
                    labels.append(li)
    fig.legend(handles, labels, loc="upper center", ncol=(len(labels) + 1) // 2, bbox_to_anchor=(0.5, 1.0), frameon=True)
    C.fit_top_legend(fig)

    zeta = C.selected_zeta()
    caption = (
        f"Figure 5. Radially averaged kinetic-energy spectrum E(k) of the reconstruction at p = {P_BASELINE} sensors "
        f"({C.BASELINE_TEXT}), one panel per dataset. Each line is the mean over the four fixed held-out gallery snapshots of "
        "the dataset of the spectrum of the reconstructed velocity fluctuation, computed on the field the run itself stored; "
        "diffusion is the mean of 8 posterior samples (soft DPS, 50 reverse steps, guidance scale chosen on the validation "
        f"split: {', '.join(f'{C.plain_label(d)} {zeta[d]:g}' for d in DATASETS if d in zeta)}). The grey band is the minimum to maximum of the "
        "truth spectrum over the same four snapshots; no band is drawn for the methods because four overlapping bands "
        "would hide every curve. Wavenumber bins have width one fundamental wavenumber of the shorter side of the "
        "domain; the k = 0 bin is omitted from the logarithmic axes. A method whose curve falls below the truth at high k "
        "recovers the large-scale energy but over-smooths the small scales, which a single relative L2 number cannot "
        "separate from large-scale error, and a curve above the truth at high k carries spurious small-scale energy. Four snapshots is a small sample, so the curves are indicative of the "
        "spectral shape, not a statistical estimate. Methods without a run at this cell are absent from a panel "
        "(the cylinder wake at Re = 200 has no operator or diffusion run)."
    )
    C.save_checked(fig, NAME, caption)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
