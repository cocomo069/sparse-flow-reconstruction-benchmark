"""Figure 12: training-set size.

Covers gappy POD, Bayesian linear estimation and the shallow decoder on all datasets, and the
FNO on the Kolmogorov flow only; no diffusion.

Relative L2 error against the number of training snapshots n_train, QR placement, 1% noise,
raw output, full test split, one panel per dataset (2 x 2), one figure per sensor count
(p = 32 is the main one, p = 8 is its companion). Points: n_train = 100, 500 and the full
training split of the dataset (rows with ``n_train = -1``, whose size is read from the
dataset's own split record, never assumed). Lines: gappy POD, Bayesian linear and the shallow
decoder on every dataset, and the FNO on the Kolmogorov dataset when its rows exist.

Every point is one results row selected by explicit filters (training seed 0, noise seed 0,
pinned method variant) and asserted unique; there is no averaging and no spread, because one
training seed is all that was run at these sizes, which the caption says. A method with a
missing cell is drawn with the points it has and the console lists what is missing.

Run with ``python -m scripts.figures.fig12_trainsize`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from scripts.figures import fig_common as C
from scripts.figures import style

NAME = "F12_trainsize"
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
METHODS = ("gpod", "bayes", "sd", "fno")
N_SMALL = (100, 500, 2000)   # 2000 was run for the FNO only; other methods skip it
P_SHOW = (32, 8)


def _one_figure(df, p: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(style.FULL_WIDTH_IN, 4.4), squeeze=False,
                             gridspec_kw={"wspace": 0.45, "hspace": 0.4})
    letters = iter("abcd")
    drawn = False
    full_sizes = {}
    drawn_methods: set[str] = set()
    for k, dataset in enumerate(DATASETS):
        ax = axes[k // 2][k % 2]
        C.hdr(f"{NAME} p={p} {dataset}")
        n_full = C.geometry(dataset)["n_train_full"]
        full_sizes[dataset] = n_full
        vals_all = []
        for m in METHODS:
            xs, ys = [], []
            for n in (*N_SMALL, -1):
                row = C.one(df, dataset, m, p, n_train=n)
                if row is None:
                    style.note_skip(NAME, f"p={p} {dataset} {C.short_label(m)} n_train={'full' if n < 0 else n}: no row")
                    continue
                xs.append(n_full if n < 0 else n)
                ys.append(float(row["rel_l2_mean"]))
            if len(xs) < 2:
                if xs:
                    style.note_skip(NAME, f"p={p} {dataset} {C.short_label(m)}: only {len(xs)} point, line not drawn")
                continue
            ms = style.method_style(m)
            _kw = dict(label=C.short_label(m), zorder=4 if m == "gpod" else 2)
            if m == "fno":   # hollow and a little larger, so a coincident gappy POD point shows through
                _kw.update(markerfacecolor="none", markeredgewidth=1.4, markersize=6, zorder=5)
            ax.plot(xs, ys, **ms.line_kwargs(**_kw))
            vals_all += ys
            drawn_methods.add(m)
            print(f"  {C.short_label(m):<16s} " + "  ".join(f"n={x}: {y:.4f}" for x, y in zip(xs, ys)))
        ax.set_xscale("log")
        ax.set_xticks([100, 500, n_full])
        ax.set_xticklabels(["100", "500", f"{n_full:,}"])
        ax.minorticks_off()
        ax.set_xlabel(r"training snapshots $n_{\mathrm{train}}$ (log scale)")
        ax.set_title(f"({next(letters)}) {C.panel_title(dataset)}", fontsize=8.5, loc="left")
        if vals_all:
            drawn = True
            if max(vals_all) / min(vals_all) > 5:
                C.log_y_axis(ax)
            else:
                ax.set_ylabel(r"relative $L_2$ error")
        else:
            ax.text(0.5, 0.5, "no run yet", ha="center", va="center", transform=ax.transAxes, fontsize=8)
            ax.set_ylabel(r"relative $L_2$ error")
    if not drawn:
        plt.close(fig)
        style.note_skip(NAME, f"p={p}: no data for any dataset")
        return
    handles, labels = [], []
    for row_axes in axes:
        for ax in row_axes:
            h, l = ax.get_legend_handles_labels()
            for hi, li in zip(h, l):
                if li not in labels:
                    handles.append(hi)
                    labels.append(li)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0), frameon=True)
    C.fit_top_legend(fig)
    sizes = ", ".join(f"{C.plain_label(d)} {n:,}" for d, n in full_sizes.items())
    caption = (
        f"Figure 12. Relative L2 error against the number of training snapshots at p = {p} sensors "
        f"({C.BASELINE_TEXT}; full test split). The rightmost point of each curve is the full training split of "
        f"that dataset ({sizes} snapshots); the other points truncate the training split to its first 100 and 500 snapshots, a contiguous time window, so a small "
        "set sees a narrower slice of the dynamics as well as less data. Each "
        "point is one training run (training seed 0) evaluated once, so there is no spread to show; differences of "
        "a few percent between neighbouring points are within what a different training seed could change. "
        "The y axis is logarithmic where the curves span more than a factor of five. "
        + ("" if "fno" in drawn_methods else "The FNO and DeepONet have no run at reduced training size and are not shown. ")
        + "A method with fewer than two points in a panel is omitted from it. Diffusion was not trained at reduced size."
    )
    C.save_checked(fig, f"{NAME}_p{p}", caption)


def main() -> int:
    style.apply_style()
    df = C.load_df()
    if df.empty:
        style.note_skip(NAME, "results table is empty")
        return 0
    for p in P_SHOW:
        _one_figure(df, p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
