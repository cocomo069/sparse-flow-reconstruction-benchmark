"""Figure 6: divergence by method before and after Leray projection.

One row of two panels per dataset (4 rows x 2 columns):

* left, normalised divergence of the reconstruction, raw against Leray-projected, grouped
  bars per method, with the divergence of the truth itself as a dashed reference line;
* right, the percent change of the relative L2 error caused by projection.

The point of the figure is that the same projector gives opposite outcomes on the datasets
whose truth is divergence-free (Kolmogorov flow, to machine precision; the cylinder wake,
nearly) and on the experimental PIV, whose measured truth has normalised divergence of about
0.57 because planar PIV cannot see the out-of-plane strain.

Rewritten on the shared selection layer. The earlier version averaged every cell run for a
(dataset, method), which for diffusion meant averaging over every guidance scale and step
count ever run and put four datasets in one row. Now each bar is one baseline-cell run
(p = 32, QR placement, 1% Gaussian noise, noise seed 0, static sensors, full training set,
training seed 0; diffusion is the validation-selected guidance row), raw against the
``leray = 1`` run of the same cell, re-averaged over the dataset's matched snapshot set
(``fig_common.leray_table``). Table T4b uses the same function, so the two cannot disagree.

Run with ``python -m scripts.figures.fig06_divergence_leray`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures import fig_common as C
from scripts.figures import style

NAME = "F06_divergence_leray"
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
P_BASELINE = 32


def _div_panel(ax, tab, truth_div: float, title: str) -> None:
    x = np.arange(len(tab))
    width = 0.38
    colors = [style.method_style(k).color for k in tab["method"]]
    raw = tab["div_raw"].to_numpy(float)
    proj = tab["div_proj"].to_numpy(float)
    ax.bar(x - width / 2, raw, width, color=colors, edgecolor="black", linewidth=0.5)
    ax.bar(x + width / 2, proj, width, color=colors, edgecolor="black", linewidth=0.5, hatch="////", alpha=0.7)
    ax.axhline(truth_div, color="black", linestyle="--", linewidth=1.3, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([C.short_label(k) for k in tab["method"]], rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("normalised divergence")
    ax.set_ylim(0, max(raw.max(), proj.max(), truth_div) * 1.12)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.grid(axis="x", visible=False)


def _change_panel(ax, tab, title: str) -> None:
    t = tab[tab["method"] != "mean"]
    x = np.arange(len(t))
    pct = 100.0 * (t["rel_proj"].to_numpy(float) - t["rel_raw"].to_numpy(float)) / t["rel_raw"].to_numpy(float)
    colors = [style.method_style(k).color for k in t["method"]]
    ax.bar(x, pct, 0.7, color=colors, edgecolor="black", linewidth=0.5)
    lim = max(8.0, float(np.abs(pct).max()) * 1.3)
    for xi, v in zip(x, pct):
        ax.annotate(f"{v:+.1f}", (xi, v), textcoords="offset points", xytext=(0, 3 if v >= 0 else -3),
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    ax.axhline(0.0, color="grey", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([C.short_label(k) for k in t["method"]], rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel(r"change in relative $L_2$ error (%)")
    ax.set_ylim(-lim, lim)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.grid(axis="x", visible=False)
    return pct


def main() -> int:
    style.apply_style()
    df = C.load_df()
    if df.empty:
        style.note_skip(NAME, "results table is empty")
        return 0

    fig, axes = plt.subplots(len(DATASETS), 2, figsize=(style.FULL_WIDTH_IN, 10.8), squeeze=False,
                             gridspec_kw={"wspace": 0.3, "hspace": 0.95})
    letters = iter("abcdefgh")
    facts: dict[str, dict] = {}
    for r, dataset in enumerate(DATASETS):
        C.hdr(f"{NAME} {dataset}")
        tab = C.leray_table(df, dataset, P_BASELINE)
        if tab.empty:
            for a in axes[r]:
                a.axis("off")
            style.note_skip(NAME, f"{dataset}: no Leray on/off pair at p={P_BASELINE}")
            continue
        truth_div = float(tab.loc[tab["method"] == "mean", "div_truth_raw"].iloc[0])
        _div_panel(axes[r][0], tab, truth_div, f"({next(letters)}) {C.panel_title(dataset)}: divergence")
        pct = _change_panel(axes[r][1], tab, f"({next(letters)}) {C.panel_title(dataset)}: error change")
        nz = tab[tab["method"] != "mean"]
        facts[dataset] = {
            "truth_div": truth_div,
            "proj_div_max": float(tab["div_proj"].max()),
            "pct": dict(zip(nz["method"], pct)),
        }
        print(f"  truth divergence on the matched snapshots: {truth_div:.4g}")
        for _, t in tab.iterrows():
            print(f"  {C.short_label(t['method']):<16s} div {t['div_raw']:.4g} -> {t['div_proj']:.4g}   "
                  f"rel L2 {t['rel_raw']:.4f} -> {t['rel_proj']:.4f}   spec err {t['spec_raw']:.4g} -> {t['spec_proj']:.4g}")

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", linewidth=0.5),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", linewidth=0.5, hatch="////"),
        plt.Line2D([0], [0], color="black", linestyle="--", linewidth=1.3),
    ]
    fig.legend(handles, ["Raw output", "After Leray projection", "Divergence of the truth"],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995), frameon=True)
    fig.subplots_adjust(top=0.93, bottom=0.08)

    def _line(d: str) -> str:
        f = facts.get(d)
        if not f:
            return ""
        best_gain = min(f["pct"], key=f["pct"].get)
        worst = max(f["pct"], key=f["pct"].get)
        return (f"{C.plain_label(d)}: truth divergence {f['truth_div']:.3g}, projected-output divergence at most "
                f"{f['proj_div_max']:.2g}, error change from {f['pct'][best_gain]:+.1f}% ({C.short_label(best_gain)}) to "
                f"{f['pct'][worst]:+.1f}% ({C.short_label(worst)})")

    caption = (
        f"Figure 6. Effect of Leray projection onto divergence-free fields at p = {P_BASELINE} sensors ({C.BASELINE_TEXT}), one row of "
        "panels per dataset. Left panels: normalised divergence of the reconstruction before (solid) and after (hatched) "
        "projection, per method; the dashed black line is the divergence of the truth itself on the same snapshots, the physically "
        "meaningful reference. The truth is nearly divergence-free on the Kolmogorov flow and the cylinder wake (values in the list below), "
        "and far from it on the PIV bubble, because planar PIV of a three-dimensional flow cannot see the out-of-plane strain. "
        "Right panels: percent change of the relative L2 error caused by projection, same methods (the mean-field control is "
        "omitted: its divergence is zero and its error is 1 by construction); a positive value means projection made the "
        "reconstruction worse. Every bar is one run of the baseline cell compared with the Leray-projected run of the same cell, "
        "re-averaged over the snapshots used for diffusion (the first 32 test snapshots on the PIV bubble and the Kolmogorov flow, the first 16 on "
        "the cylinder wake at Re = 100); on the wake at Re = 200, which has no diffusion run, over each method's full test split. "
        "Methods with no run on a dataset are absent. There is one run per bar, so no spread is drawn. "
        + " ".join(s + "." for s in (_line(d) for d in DATASETS) if s)
    )
    C.save_checked(fig, NAME, caption)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
