"""Figure 8: sensor dropout and moving sensors.

Dropout is shown at p = 32; moving sensors for the linear methods, the operator generalists
and diffusion; the shallow decoder is shown as not applicable.

Rewritten from the first version, which placed four datasets in one row of panels, averaged
over whatever rows matched, and had never rendered because no dropout or moving cell
existed. Two figures, each a 2 x 2 grid with one panel per dataset:

* ``F08_dropout``: relative L2 against the percentage of dropped sensors (0, 10, 25%) at
  p = 32, QR placement, 1% noise, static sensors; the estimator is told which sensors are
  missing. Lines for gappy POD, Bayesian linear, the shallow decoder and
  diffusion where each exists. Dropout draws differ by ``dropout_seed``: where several seeds
  were run (gappy POD and Bayesian linear: 3) the line is their mean and the band their
  min-to-max; elsewhere (one seed) it is that single run and has no band.
* ``F08_moving_sensors``: static against moving sensors at the same cell, no dropout, for
  every method that supports moving sensors and has runs (the controls and diffusion).
  Gappy POD, Bayesian linear and the shallow decoder are not applicable (the registry marks
  them unsupported, and the caption says so).

Every value is re-averaged from the per-snapshot record over the diffusion evaluation
snapshots of that dataset, so methods scored on the full test split and
diffusion scored on its 32-snapshot (16 for the cylinder) prefix are compared on identical
fields. Cells with no run are skipped and listed.

Run with ``python -m scripts.figures.fig08_dropout_moving`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures import fig_common as C
from scripts.figures import style

NAME_DROP = "F08_dropout"
NAME_MOVE = "F08_moving_sensors"
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
P_BASE = 32
DROP_LEVELS = (0.0, 10.0, 25.0)
DROP_METHODS = ("gpod", "bayes", "sd", "deeponet", "fno", "diff_dps")
MOVE_METHODS = ("mean", "voronoi", "deeponet", "fno", "diff_dps")


def _dropout_rows(df, dataset: str, method: str, level: float):
    """Rows (one per dropout seed) of the baseline cell with ``level`` percent dropout."""
    if level == 0.0:
        r = C.method_row(df, dataset, method, P_BASE, verbose=False)
        return [] if r is None else [r]
    if method == "diff_dps":
        r = C.diffusion_row(df, dataset, P_BASE, verbose=False, dropout_pct=level, dropout_seed=None)
        return [] if r is None else [r]
    sub = C.select(df, dataset, method, P_BASE, dropout_pct=level, dropout_seed=None)
    if sub.empty:
        return []
    assert sub["dropout_seed"].is_unique, f"{dataset}/{method}/dropout {level}: duplicate dropout seeds"
    return [r for _, r in sub.sort_values("dropout_seed").iterrows()]


def _dropout(df) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(style.FULL_WIDTH_IN, 4.4), squeeze=False,
                             gridspec_kw={"wspace": 0.3, "hspace": 0.4})
    letters = iter("abcd")
    drawn = False
    seeds_seen: dict[str, int] = {}
    for k, dataset in enumerate(DATASETS):
        ax = axes[k // 2][k % 2]
        C.hdr(f"{NAME_DROP} {dataset}")
        ref = C.reference_set(df, dataset)
        for m in DROP_METHODS:
            xs, mean_, lo, hi, nseeds = [], [], [], [], []
            for lev in DROP_LEVELS:
                rows = _dropout_rows(df, dataset, m, lev)
                vals = [C.matched_mean(r, "rel_l2", ref) for r in rows]
                vals = [v for v in vals if v is not None]
                if not vals:
                    style.note_skip(NAME_DROP, f"{dataset}: {C.short_label(m)} dropout {lev:g}%: no usable run")
                    continue
                xs.append(lev)
                mean_.append(float(np.mean(vals)))
                lo.append(min(vals))
                hi.append(max(vals))
                nseeds.append(len(vals))
            if len(xs) < 2:
                if xs:
                    style.note_skip(NAME_DROP, f"{dataset}: {C.short_label(m)}: only dropout {xs[0]:g}% exists, line not drawn")
                continue
            ms = style.method_style(m)
            # a small sideways offset per method so coincident markers stay visible
            _off = (DROP_METHODS.index(m) - (len(DROP_METHODS) - 1) / 2) * 0.35
            xs = [x + _off for x in xs]
            ax.plot(xs, mean_, **ms.line_kwargs(label=C.short_label(m)))
            seeds_seen[m] = max(seeds_seen.get(m, 1), max(nseeds))
            if max(nseeds) > 1:
                ax.fill_between(xs, lo, hi, color=ms.color, alpha=0.18, linewidth=0)
            drawn = True
            print(f"  {C.short_label(m):<16s} " + "  ".join(
                f"{x:g}%: {v:.4f} (seeds {n}, range {a:.4f} to {b:.4f})" for x, v, n, a, b in zip(xs, mean_, nseeds, lo, hi)))
        ax.set_xticks(DROP_LEVELS)
        ax.set_xlabel("sensors dropped (%)")
        ys_ = [y for ln in ax.lines for y in ln.get_ydata()]
        if ys_ and max(ys_) / min(ys_) > 8:
            C.log_y_axis(ax)
        else:
            ax.set_ylabel(r"relative $L_2$ error")
        ax.set_title(f"({next(letters)}) {C.panel_title(dataset)}", fontsize=8.5, loc="left")
        if not ax.lines:
            ax.text(0.5, 0.5, "no run yet", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    if not drawn:
        plt.close(fig)
        style.note_skip(NAME_DROP, "no dropout data for any dataset")
        return
    handles, labels = [], []
    for row_axes in axes:
        for ax in row_axes:
            h, l = ax.get_legend_handles_labels()
            for hi_, li in zip(h, l):
                if li not in labels:
                    handles.append(hi_)
                    labels.append(li)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0), frameon=True)
    C.fit_top_legend(fig)
    caption = (
        f"Figure 8a. Relative L2 error against the percentage of dropped sensors at p = {P_BASE} (QR-pivot placement, "
        "1% Gaussian noise, static sensors, raw output). A dropped sensor loses both velocity components and the "
        "estimator is told which sensors are missing; the dropped set is redrawn for every snapshot. Each point is "
        "re-averaged over the diffusion evaluation snapshots of the dataset (32, or 16 for the cylinder wake), so "
        "all methods in a panel are scored on identical fields. "
        + "For " + ", ".join(C.short_label(m) for m in DROP_METHODS if seeds_seen.get(m, 1) > 1)
        + f" the line is the mean over {max(seeds_seen.values())} dropout seeds and the band is their minimum to maximum; "
        + ", ".join(C.short_label(m) for m in DROP_METHODS if m in seeds_seen and seeds_seen[m] == 1)
        + " were run with one dropout seed and show a single run without a band. A method with no "
        "dropout run on a dataset is absent from its panel. The y axis is logarithmic where the curves span more than a factor of eight."
    )
    C.save_checked(fig, NAME_DROP, caption)


def _moving(df) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(style.FULL_WIDTH_IN, 4.4), squeeze=False,
                             gridspec_kw={"wspace": 0.3, "hspace": 0.4})
    letters = iter("abcd")
    drawn = False
    for k, dataset in enumerate(DATASETS):
        ax = axes[k // 2][k % 2]
        C.hdr(f"{NAME_MOVE} {dataset}")
        ref = C.reference_set(df, dataset)
        present = []
        for m in MOVE_METHODS:
            vals = []
            for mv in (0, 1):
                r = (C.diffusion_row(df, dataset, P_BASE, verbose=False, moving=mv) if m == "diff_dps"
                     else C.one(df, dataset, m, P_BASE, moving=mv))
                v = None if r is None else C.matched_mean(r, "rel_l2", ref)
                vals.append(v)
            if any(v is None for v in vals):
                style.note_skip(NAME_MOVE, f"{dataset}: {C.short_label(m)} lacks a static or a moving run")
                continue
            present.append((m, vals))
        if not present:
            ax.text(0.5, 0.5, "no run yet", ha="center", va="center", transform=ax.transAxes, fontsize=8)
        n = len(present)
        width = 0.8 / max(n, 1)
        for i, (m, vals) in enumerate(present):
            ms = style.method_style(m)
            xpos = np.arange(2) + (i - (n - 1) / 2) * width
            bars = ax.bar(xpos, vals, width * 0.82, color=ms.color, edgecolor="black", linewidth=0.5,
                          label=C.short_label(m), hatch={"voronoi": "//", "fno": "...."}.get(m, ""))
            for xb, v in zip(xpos, vals):
                if m == "mean":
                    continue   # one by construction; the caption says so
                ax.annotate(f"{v:.2f}", (xb, v), xytext=(0, 2.0), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.2,
                            bbox=dict(boxstyle="square,pad=0.02", facecolor="white", edgecolor="none"))
            drawn = True
            print(f"  {C.short_label(m):<16s} static {vals[0]:.4f}  moving {vals[1]:.4f}")
        ax.set_axisbelow(True)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["static sensors", "moving sensors"])
        ax.set_ylabel(r"relative $L_2$ error")
        if present:
            top = max(max(v) for _, v in present)
            ax.set_ylim(0, top * 1.18)
        ax.set_title(f"({next(letters)}) {C.panel_title(dataset)}", fontsize=8.5, loc="left")
    if not drawn:
        plt.close(fig)
        style.note_skip(NAME_MOVE, "no moving-sensor data for any dataset")
        return
    handles, labels = [], []
    for row_axes in axes:
        for ax in row_axes:
            h, l = ax.get_legend_handles_labels()
            for hi_, li in zip(h, l):
                if li not in labels:
                    handles.append(hi_)
                    labels.append(li)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0), frameon=True)
    C.fit_top_legend(fig)
    caption = (
        f"Figure 8b. Relative L2 error for static against moving sensors at p = {P_BASE} (QR-pivot placement, 1% "
        "Gaussian noise, no dropout, raw output). Moving sensors take a random walk: at every snapshot each sensor "
        "steps one pixel in each direction with probability one third for staying, moving forward or moving "
        "backward, rejected if it would leave the valid domain. Values are re-averaged over the diffusion "
        "evaluation snapshots of each dataset (32, or 16 for the cylinder wake). Only methods that support moving "
        "sensors and have been run in both configurations are drawn: the mean-field and Voronoi controls, the two "
        "operators that accept an arbitrary sensor set (DeepONet and FNO) and diffusion. Gappy POD, Bayesian linear, "
        "the shallow decoder and the deep ensemble are not applicable in the current implementation (the first two reuse a "
        "sensor matrix built for fixed positions, the last two are trained for one sensor set) and are not scored here. "
        "The mean-field control is 1 by construction. A method with no moving-sensor run on a dataset is absent from its panel."
    )
    C.save_checked(fig, NAME_MOVE, caption)


def main() -> int:
    style.apply_style()
    df = C.load_df()
    if df.empty:
        style.note_skip("F08", "results table is empty")
        return 0
    _dropout(df)
    _moving(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
