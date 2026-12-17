"""Figure 3: the master degradation curve.

Relative L2 error of the velocity fluctuation field against sensor count p, one panel per
dataset (2 x 2), every method that has a baseline-cell run. This is where the reader sees
whether nonlinearity buys anything over the classical linear estimators, and where the
linear projection-error floor sqrt(1 - E_p) is drawn, because that line separates "the
estimator is bad" from "the basis cannot represent the field".

Rewritten on the shared selection layer (``fig_common``): the earlier version averaged every
row that matched a coarse filter, which for diffusion meant averaging over every guidance
scale, step count and ablation ever run. Now every point is **one** results row of the
baseline cell (QR placement, placement seed 0, 1% Gaussian noise, noise seed 0, no dropout,
static sensors, full training set, training seed 0, raw output) with a pinned method
variant, and diffusion is the validation-selected guidance row (50 steps, 8 members, default
sample seed). Each value is re-averaged from the run's per-snapshot record over the
diffusion evaluation snapshots of the dataset (first 32 test_diff snapshots, 16 on the
cylinder at Re = 100), so a method scored on the full test split and diffusion scored on its
prefix are compared on identical fields. Re = 200 has no diffusion run, so there each point
is the run's full test-split mean.

Run with ``python -m scripts.figures.fig03_degradation_curve`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401  (import first

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from scripts.figures import fig_common as C
from scripts.figures import style
from scripts.figures.data_io import projection_error_floor

NAME = "F03_degradation_curve"
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
METHODS = ("voronoi", "gpod", "bayes", "sd", "sd_ens", "deeponet", "fno", "diff_dps")
P_GRID = (2, 4, 8, 16, 32, 64, 128)
P_HEADLINE = 32


def _curve(df, dataset: str, method: str):
    xs, ys = [], []
    for p in P_GRID:
        row = C.method_row(df, dataset, method, p, verbose=False)
        v = C.matched_rel(df, row, dataset)
        if v is None:
            continue
        xs.append(p)
        ys.append(v)
    return xs, ys


def main() -> int:
    style.apply_style()
    df = C.load_df()
    if df.empty:
        style.note_skip(NAME, "results table is empty")
        return 0

    fig, axes = plt.subplots(2, 2, figsize=(style.FULL_WIDTH_IN, 4.9), squeeze=False,
                             gridspec_kw={"wspace": 0.32, "hspace": 0.38})
    letters = iter("abcd")
    headline: dict[str, dict[str, float]] = {}
    sizes: dict[str, int] = {}
    n_full: dict[str, int] = {}
    for k, dataset in enumerate(DATASETS):
        ax = axes[k // 2][k % 2]
        C.hdr(f"{NAME} {dataset}")
        ref = C.ref_set(df, dataset)
        sizes[dataset] = 0 if ref is None else len(ref)
        headline[dataset] = {}
        all_y: list[float] = []
        for m in METHODS:
            xs, ys = _curve(df, dataset, m)
            if not xs:
                style.note_skip(NAME, f"{dataset}: {C.short_label(m)} has no baseline-cell run")
                continue
            ms = style.method_style(m)
            _k = METHODS.index(m) - (len(METHODS) - 1) / 2
            _xs = [x * 1.045 ** _k for x in xs]   # offset only; the ticks stay at the true p
            ax.plot(_xs, ys, **ms.line_kwargs(label=C.short_label(m), markersize=3.6,
                                              markeredgecolor="white", markeredgewidth=0.5))
            all_y += ys
            print(f"  {C.short_label(m):<16s} " + "  ".join(f"p={x}: {y:.4f}" for x, y in zip(xs, ys)))
            if P_HEADLINE in xs:
                headline[dataset][m] = ys[xs.index(P_HEADLINE)]
        floor = projection_error_floor(dataset)
        if floor:
            fp = np.array([p for p in sorted(floor) if P_GRID[0] <= p <= P_GRID[-1]], dtype=float)
            fv = np.array([floor[int(p)] for p in fp])
            ax.plot(fp, fv, color="black", linestyle=(0.5, (1, 1)), linewidth=1.6, marker="none",
                    label=r"Linear projection floor $\sqrt{1-E_p}$", zorder=5)
            print("  projection floor   " + "  ".join(f"p={int(x)}: {y:.4f}" for x, y in zip(fp, fv)))
        else:
            style.note_skip(NAME, f"{dataset}: POD unavailable, projection-error floor omitted (not fabricated)")
        ax.axhline(1.0, color="grey", linewidth=0.7, linestyle=":", zorder=0,
                   label="Mean-field control (1 by construction)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(P_GRID)
        ax.set_xticklabels([str(p) for p in P_GRID])
        ax.minorticks_off()
        ax.set_xlabel("sensor count $p$")
        ax.set_title(f"({next(letters)}) {C.panel_title(dataset)}", fontsize=8.5, loc="left")
        lo = min(all_y)
        if max(all_y) / lo > 8:
            C.log_y_axis(ax)
        else:
            C.linear_y_limits(ax, list(all_y) + [1.0])
            ax.set_ylabel(r"relative $L_2$ error")

    handles, labels = [], []
    for row_axes in axes:
        for ax in row_axes:
            h, l = ax.get_legend_handles_labels()
            for hi, li in zip(h, l):
                if li not in labels:
                    handles.append(hi)
                    labels.append(li)
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), frameon=True,
               handlelength=2.4, columnspacing=1.6)
    C.fit_top_legend(fig)

    best = []
    for d in DATASETS:
        if headline[d]:
            mb = min(headline[d], key=headline[d].get)
            best.append(f"{C.plain_label(d)}, {C.short_label(mb)} ({headline[d][mb]:.3g})")
    zeta = C.selected_zeta()
    caption = (
        "Figure 3. Master degradation curve: relative L2 reconstruction error of the velocity fluctuation field "
        "against sensor count p (log scale; each sensor reads both velocity components, so p sensors give 2p "
        f"scalar readings), one panel per dataset ({C.BASELINE_TEXT}; no dropout, full training set). Every point is one "
        "run of the baseline cell and is re-averaged over the same snapshots for every method in a panel: the first "
        f"{sizes['piv_tsb']} test snapshots used for diffusion on the PIV bubble and the Kolmogorov flow, the first "
        f"{sizes['cyl_re100']} on the cylinder wake at Re = 100. The cylinder wake at Re = 200 has no diffusion run, so its points "
        "are each method's mean over the full test split. Diffusion is the soft-DPS sampler with 50 reverse steps, 8 posterior "
        "samples and the guidance scale chosen on the validation split "
        f"({', '.join(f'{C.plain_label(d)} {zeta[d]:g}' for d in DATASETS if d in zeta)}); its point is the error of the ensemble mean. "
        "The deep ensemble and the shallow decoder were run at a subset of sensor counts, so their curves have fewer points. "
        "The dotted black line is the linear projection-error floor sqrt(1 - E(p)), where E(p) is the cumulative POD energy fraction at rank p, the best any rank-p linear estimator could do "
        "even with perfectly estimated coefficients, identifying POD rank with sensor count; it is computed from the POD energy "
        "spectrum of the training block and drawn only up to the rank the POD retains. The grey dotted line at 1 is the mean-field control. The y axis is logarithmic where "
        "the curves span more than a factor of eight. Each point is a single training run, so no spread is drawn. "
        f"Lowest error at p = {P_HEADLINE}: " + "; ".join(best) + "."
    )
    C.save_checked(fig, NAME, caption)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
