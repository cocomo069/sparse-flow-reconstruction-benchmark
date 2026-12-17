"""Figure 7: noise robustness.

Relative L2 error against additive Gaussian sensor noise (0, 1, 5, 10 percent of the local
velocity fluctuation RMS), one panel per dataset (2 x 2), one figure per sensor count:
``F07_noise_robustness`` at p = 32 (the one budget at which every family, diffusion
included, has a noise sweep) and the companions ``F07_noise_robustness_p8`` and
``F07_noise_robustness_p128`` for the methods that were swept at those budgets.

Rewritten on the shared selection layer. The earlier version averaged every row that
matched a coarse filter (all variants, all seeds), put four datasets in one row of panels
and carried internal references in its caption. Now every point is the baseline cell
(QR placement, placement seed 0, static sensors, no dropout, full training set, training
seed 0, raw output; pinned method variant) at the given noise level, re-averaged over the
dataset's matched snapshot set (``fig_common.matched_rel``). Where several noise seeds were
run (all methods except diffusion and the shallow decoder) the point is their mean and the
spread over seeds is reported in the caption; diffusion is the validation-selected guidance
row (50 steps, 8 members, default sample seed). Axes are anchored at zero when linear; a
panel whose curves span more than a factor of eight is drawn on a log axis and says so.

Run with ``python -m scripts.figures.fig07_noise_robustness`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from scripts.figures import fig_common as C
from scripts.figures import style

NAME = "F07_noise_robustness"
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
METHODS = ("gpod", "bayes", "sd", "deeponet", "fno", "diff_dps")
NOISE = (0.0, 1.0, 5.0, 10.0)
P_SHOW = (32, 8, 128)


def _fig_name(p: int) -> str:
    return NAME if p == 32 else f"{NAME}_p{p}"


def _noise_rows(df, dataset: str, method: str, p: int, lvl: float):
    if method == "diff_dps":
        r = C.diffusion_row(df, dataset, p, verbose=False, noise_pct=lvl)
        return [] if r is None else [r]
    sub = C.select(df, dataset, method, p, noise_pct=lvl, noise_seed=None)
    return [r for _, r in sub.sort_values("noise_seed").iterrows()]


def _one_figure(df, p: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(style.FULL_WIDTH_IN, 4.6), squeeze=False,
                             gridspec_kw={"wspace": 0.32, "hspace": 0.38})
    letters = iter("abcd")
    drawn = False
    seed_spread = 0.0
    partial: list[str] = []
    change: dict[str, dict[str, float]] = {}
    for k, dataset in enumerate(DATASETS):
        ax = axes[k // 2][k % 2]
        C.hdr(f"{_fig_name(p)} {dataset}")
        change[dataset] = {}
        all_y: list[float] = []
        for m in METHODS:
            xs, ys = [], []
            for lvl in NOISE:
                rows = _noise_rows(df, dataset, m, p, lvl)
                vals = [C.matched_rel(df, r, dataset) for r in rows]
                vals = [v for v in vals if v is not None]
                if not vals:
                    continue
                xs.append(lvl)
                ys.append(float(np.mean(vals)))
                if len(vals) > 1:
                    seed_spread = max(seed_spread, (max(vals) - min(vals)) / float(np.mean(vals)))
            if len(xs) < 2:
                if xs:
                    style.note_skip(NAME, f"p={p} {dataset} {C.short_label(m)}: only noise level {xs[0]:g}%, line not drawn")
                continue
            if len(xs) < len(NOISE):
                partial.append(f"{C.short_label(m)} on {C.plain_label(dataset)} (levels {', '.join(f'{x:g}' for x in xs)}%)")
            ms = style.method_style(m)
            ax.plot(xs, ys, **ms.line_kwargs(label=C.short_label(m), zorder=4 if m == "bayes" else 2))
            all_y += ys
            change[dataset][m] = ys[-1] / ys[0]
            print(f"  {C.short_label(m):<16s} " + "  ".join(f"{x:g}%: {y:.4f}" for x, y in zip(xs, ys))
                  + f"   (error ratio {xs[-1]:g}% to {xs[0]:g}%: {change[dataset][m]:.4g})")
        ax.set_xticks(NOISE)
        ax.set_xlabel("sensor noise (% of local velocity RMS)")
        ax.set_title(f"({next(letters)}) {C.panel_title(dataset)}", fontsize=8.5, loc="left")
        if all_y:
            drawn = True
            if max(all_y) / min(all_y) > 8:
                C.log_y_axis(ax)
            else:
                C.linear_y_limits(ax, all_y, top_pad=1.12)
                ax.set_ylabel(r"relative $L_2$ error")
        else:
            ax.text(0.5, 0.5, "no sweep yet", ha="center", va="center", transform=ax.transAxes, fontsize=8)
            ax.set_ylabel(r"relative $L_2$ error")
    if not drawn:
        plt.close(fig)
        style.note_skip(NAME, f"p={p}: no noise sweep for any dataset")
        return
    handles, labels = [], []
    for row_axes in axes:
        for ax in row_axes:
            h, l = ax.get_legend_handles_labels()
            for hi, li in zip(h, l):
                if li not in labels:
                    handles.append(hi)
                    labels.append(li)
    fig.legend(handles, labels, loc="upper center", ncol=(len(labels) + 1) // 2, bbox_to_anchor=(0.5, 1.0), frameon=True,
               handlelength=2.4, columnspacing=1.6)
    C.fit_top_legend(fig)

    def _span(d: str) -> str:
        c = change.get(d)
        if not c:
            return ""
        lo, hi = min(c, key=c.get), max(c, key=c.get)
        return f"{C.plain_label(d)}, {c[lo]:.3g} ({C.short_label(lo)}) to {c[hi]:.3g} ({C.short_label(hi)})"

    zeta = C.selected_zeta()
    caption = (
        f"Figure 7. Relative L2 error against additive Gaussian sensor noise (percent of the local velocity RMS) at p = {p} "
        "sensors (QR-pivot placement, static sensors, raw (unprojected) output, full training set), one panel per dataset. "
        "Every point is the baseline cell at that noise level, re-averaged over the snapshots used for diffusion (the first 32 test "
        "snapshots on the PIV bubble and the Kolmogorov flow, the first 16 on the cylinder wake at Re = 100; on the wake at Re = 200, "
        "which has no diffusion run, each method's full test split). Where three noise seeds were run the point is their mean; the "
        f"largest spread over seeds, relative to the mean, anywhere in this figure is {100 * seed_spread:.2f}%, too small to draw. "
        "Diffusion is the soft-DPS sampler with 50 reverse steps, 8 posterior samples and the guidance scale chosen on the validation "
        f"split at 1% noise ({', '.join(f'{C.plain_label(d)} {zeta[d]:g}' for d in DATASETS if d in zeta)}), reused unchanged at the other noise "
        "levels. A panel is linear with the axis anchored at zero unless its curves span more than a factor of eight, in which case "
        "the axis is logarithmic. Ratio of the error at the highest to the lowest noise level drawn, from the least to the most "
        "affected method: " + "; ".join(s for s in (_span(d) for d in DATASETS) if s) + ". "
        "A method is drawn with the noise levels it has and absent where it has fewer than two"
        + (f"; incomplete sweeps: {'; '.join(partial)}" if partial else "") + "."
    )
    C.save_checked(fig, _fig_name(p), caption)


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
