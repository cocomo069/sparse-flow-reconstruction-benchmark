"""Figure 11: cost against accuracy.

Inference wall time per reconstructed snapshot against relative L2 error at the baseline cell
(p = 32, QR placement, 1% Gaussian noise, static sensors, full training set, raw output), one
panel per dataset (2 x 2). Every cost is a direct read of ``infer_s_per_snap`` from the one
results row of the cell, measured on this machine, never a FLOP-count estimate; every error is
the row re-averaged over the dataset's matched snapshot set, so diffusion (scored on a prefix
of the test split) and the other methods sit on identical fields.

Rewritten on the shared selection layer. The earlier version averaged every row that matched
a coarse filter (for diffusion every guidance scale and step count), put four panels in one
row, labelled points directly (overlapping at the cluster of linear methods) and quoted a GPU
model that the result rows do not record. Now points are told apart by the colour and marker of
the method style plus one shared legend, and the **device** each time was measured on is
drawn: the rows record ``infer_device`` and it differs between methods (and, for one operator,
between datasets), so a CPU time and a GPU time are never presented as one scale without
saying so (thick outline = measured on the GPU).

The mean-field control is not drawn: its error is 1 by construction and its time (below 1e-6
s) would stretch the axis by two decades for no information.

Run with ``python -m scripts.figures.fig11_cost_accuracy`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from scripts.figures import fig_common as C
from scripts.figures import style

NAME = "F11_cost_accuracy"
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
METHODS = ("voronoi", "gpod", "bayes", "sd", "sd_ens", "deeponet", "fno", "diff_dps")
P_BASELINE = 32


def main() -> int:
    style.apply_style()
    df = C.load_df()
    if df.empty:
        style.note_skip(NAME, "results table is empty")
        return 0

    fig, axes = plt.subplots(2, 2, figsize=(style.FULL_WIDTH_IN, 5.0), squeeze=False,
                             gridspec_kw={"wspace": 0.3, "hspace": 0.38})
    letters = iter("abcd")
    devices: dict[tuple[str, str], str] = {}
    times: dict[str, dict[str, float]] = {}
    for k, dataset in enumerate(DATASETS):
        ax = axes[k // 2][k % 2]
        C.hdr(f"{NAME} {dataset}")
        times[dataset] = {}
        ys_all = []
        for m in METHODS:
            row = C.method_row(df, dataset, m, P_BASELINE, verbose=False)
            if row is None:
                style.note_skip(NAME, f"{dataset}: {C.short_label(m)} has no baseline row at p={P_BASELINE}")
                continue
            t = float(row["infer_s_per_snap"])
            e = C.matched_rel(df, row, dataset)
            if e is None or not (t > 0):
                style.note_skip(NAME, f"{dataset}: {C.short_label(m)} lacks a usable time or matched error")
                continue
            dev = str(row["infer_device"])
            devices[(dataset, m)] = dev
            times[dataset][m] = t
            ms = style.method_style(m)
            gpu = dev.startswith("cuda")
            ax.scatter([t], [e], color=ms.color, marker=ms.marker, s=48, edgecolors="black",
                       linewidths=1.8 if gpu else 0.5, zorder=5)
            ys_all.append(e)
            print(f"  {C.short_label(m):<16s} {t:.4g} s per snapshot on {dev}   matched rel L2 {e:.4f}")
        ax.set_xscale("log")
        ax.margins(x=0.12, y=0.12)
        ax.set_xlabel("inference time per snapshot (s, log scale)")
        ax.set_title(f"({next(letters)}) {C.panel_title(dataset)}", fontsize=8.5, loc="left")
        if ys_all and max(ys_all) / min(ys_all) > 8:
            C.log_y_axis(ax, force_powers=True)
        else:
            ax.set_ylabel(r"relative $L_2$ error")

    handles = []
    for m in METHODS:
        ms = style.method_style(m)
        handles.append(Line2D([0], [0], marker=ms.marker, color="none", markerfacecolor=ms.color,
                              markeredgecolor="black", markeredgewidth=0.5, markersize=6.5, label=C.short_label(m)))
    handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="black",
                          markeredgewidth=0.5, markersize=6.5, label="Timed on CPU"))
    handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="black",
                          markeredgewidth=1.8, markersize=6.5, label="Timed on GPU (thick outline)"))
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), frameon=True)
    C.fit_top_legend(fig)

    gpu_list = sorted({f"{C.short_label(m)} on {C.plain_label(d)}" for (d, m), dev in devices.items() if dev.startswith("cuda")})
    d_times = ", ".join(f"{C.plain_label(d)} {times[d]['diff_dps']:.3g} s" for d in DATASETS if "diff_dps" in times.get(d, {}))
    caption = (
        f"Figure 11. Cost against accuracy at the baseline cell (p = {P_BASELINE}; {C.BASELINE_TEXT}; full training set), one panel "
        "per dataset. The horizontal axis is the measured inference wall time per reconstructed snapshot (logarithmic), the "
        "vertical axis the relative L2 error re-averaged over the snapshots used for diffusion (the first 32 test snapshots on the PIV bubble and "
        "the Kolmogorov flow, the first 16 on the cylinder wake at Re = 100; on the wake at Re = 200, which has no diffusion run, the full test "
        "split); lower and further left is better. Each point is one run, so no spread is drawn. Times were measured on this workstation "
        "on the device recorded with each run: a thick marker outline means the GPU, a thin one the CPU, so times on different devices "
        "are not directly comparable. GPU timings: " + ("; ".join(gpu_list) if gpu_list else "none") + ". "
        "The sampler's time includes drawing its full ensemble of 8 posterior samples with 50 reverse steps "
        f"({d_times} per snapshot) and the deep ensemble's includes all 10 members. The mean-field control is omitted: its error is 1 by "
        "construction and its time is below one microsecond. The y axis is logarithmic where the errors span more than a factor of eight."
    )
    C.save_checked(fig, NAME, caption)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
