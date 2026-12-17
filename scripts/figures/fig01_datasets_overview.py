"""Figure 1: datasets overview.

One row per processed dataset: the temporal mean field, one instantaneous snapshot, both
as speed magnitude with a subsampled velocity quiver, plus a combined panel comparing the
cumulative POD energy spectrum of every dataset that has one. A dataset that has not been
preprocessed yet (cylinder, Kolmogorov, at the time of writing) is skipped with a clear
message: no placeholder row is drawn for it.

Run with ``python -m scripts.figures.fig01_datasets_overview`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401  (import first

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures import fig_common as C
from scripts.figures import style
from scripts.figures.data_io import available_datasets
from src.datasets import load_dataset
from src.linear.pod import get_pod

NAME = "F01_datasets_overview"
SPEC_COLORS = {"piv_tsb": "#0072B2", "cyl_re100": "#E69F00", "cyl_re200": "#009E73", "kolm_re40": "#D55E00"}
POD_RMAX = 300  # matches the cached piv_tsb basis; recomputed (cheap) for any other one


def _speed(u: np.ndarray, v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    speed = np.sqrt(u**2 + v**2)
    return np.where(mask, speed, np.nan)


def _quiver_stride(Ny: int, Nx: int, target: int = 14) -> int:
    return max(1, int(round(max(Ny, Nx) / target)))


VEL_UNIT_LABELS = {"U_inf": r"$U_\infty$", "nd": ""}   # nondimensional: plain "speed"


def _plot_field(ax, ds, u, v, title: str, ylabel: bool = True) -> None:
    length_unit = ds.meta.get("h5_attrs", {}).get("length_unit", "")
    vel_unit = VEL_UNIT_LABELS.get(ds.meta.get("h5_attrs", {}).get("velocity_unit", ""), ds.meta.get("h5_attrs", {}).get("velocity_unit", ""))
    speed = _speed(u, v, ds.mask)
    if "cyl" in str(ds.meta.get("name", ds.meta.get("h5_attrs", {}).get("name", ""))):
        from matplotlib.patches import Circle
        # vector body over the masked pixels: R slightly above 0.5 D covers the cell corners
        ax.add_patch(Circle((2.0, 2.0), 0.56, facecolor="white", edgecolor="black", linewidth=0.6, zorder=3))
    im = ax.imshow(
        speed, origin="lower",
        extent=[float(ds.x[0]), float(ds.x[-1]), float(ds.y[0]), float(ds.y[-1])],
        aspect="equal", cmap="viridis",
    )
    stride = _quiver_stride(ds.Ny, ds.Nx)
    Y, X = np.meshgrid(ds.y[::stride], ds.x[::stride], indexing="ij")
    Uq = np.where(ds.mask, u, np.nan)[::stride, ::stride]
    Vq = np.where(ds.mask, v, np.nan)[::stride, ::stride]
    ax.quiver(X, Y, Uq, Vq, color="white", alpha=0.7, scale_units="xy", width=0.004)
    # A colour bar attached through the figure (not an appended axes) is laid out by the
    # constrained engine, so its label can no longer run into the neighbouring panel.
    cax = ax.inset_axes([1.03, 0.0, 0.035, 1.0])
    cbar = ax.figure.colorbar(im, cax=cax)
    cbar.set_label(f"speed ({vel_unit})" if vel_unit else "speed")
    ax.set_xlabel(f"x ({length_unit})" if length_unit else "x")
    if ylabel:
        ax.set_ylabel(f"y ({length_unit})" if length_unit else "y")
    ax.set_title(title, fontsize=8, loc="left")


def main(compact: bool = False) -> int:
    """``compact=True`` drops the Re = 200 wake (it looks like the Re = 100 one) so the figure
    fits one printed page, and writes ``F01_datasets_overview_compact``."""
    style.apply_style()
    datasets = available_datasets()
    if compact:
        datasets = [d for d in datasets if d != "cyl_re200"]
    if not datasets:
        style.note_skip(NAME, "no processed dataset found under data/processed; nothing to draw")
        return 0

    n = len(datasets)
    fig = plt.figure(figsize=(style.FULL_WIDTH_IN, 6.1 if compact else 9.0), layout="constrained")
    # Row heights follow the panels' own aspect: the wide PIV and wake windows need
    # less height than the square Kolmogorov domain, and the spectrum less than either.
    ratios = [1.55 if "kolm" in d else 1.0 for d in datasets] + [1.15]
    gs = fig.add_gridspec(n + 1, 2, height_ratios=ratios)

    spectra: list[tuple[str, np.ndarray, np.ndarray]] = []
    letters = iter("abcdefghijklmnopqrstuvwxyz")
    for row, name in enumerate(datasets):
        try:
            ds = load_dataset(name)
        except Exception as exc:  # noqa: BLE001
            style.note_skip(NAME, f"{name}: could not load ({exc})")
            continue

        ax_mean = fig.add_subplot(gs[row, 0])
        _plot_field(ax_mean, ds, ds.mean[0], ds.mean[1],
                    f"({next(letters)}) {C.panel_title(name)}: mean field")

        snap_idx = int(ds.splits["gallery"][0])
        u_snap = ds.mean[0] + ds.fluct[snap_idx, 0] * ds.scale[0]
        v_snap = ds.mean[1] + ds.fluct[snap_idx, 1] * ds.scale[1]
        ax_snap = fig.add_subplot(gs[row, 1])
        _plot_field(ax_snap, ds, u_snap, v_snap,
                    f"({next(letters)}) snapshot, $t$ = {float(ds.time[snap_idx]):.3g}"
                    + (" s" if ds.meta.get("h5_attrs", {}).get("time_unit", "") == "s" else ""), ylabel=False)

        try:
            pod = get_pod(ds, r_max=POD_RMAX)
            spectra.append((name, np.arange(1, pod.r_max + 1), pod.energy_frac))
        except Exception as exc:  # noqa: BLE001
            style.note_skip(NAME, f"{name}: POD spectrum unavailable ({exc})")

    ax_spec = fig.add_subplot(gs[n, :])
    if spectra:
        for name, r, energy in spectra:
            ax_spec.plot(r, energy, label=C.panel_title(name), linewidth=1.4, color=SPEC_COLORS.get(name))
        ax_spec.set_xscale("log")
        ax_spec.set_xlabel("POD rank $r$")
        ax_spec.set_ylabel("cumulative energy $E_r$")
        ax_spec.set_ylim(0, 1.06)
        ax_spec.set_title(f"({next(letters)}) cumulative POD energy", fontsize=8, loc="left")
        # The PIV curve crosses every inside corner a legend would fit in. Hung outside the
        # axes, the legend would make the constrained layout narrow every field panel above
        # (and a nested grid for it halves the spectrum height), so lay out first, freeze,
        # then shorten the spectrum by the legend's width and put the legend in the gap.
        fig.canvas.draw()
        fig.set_layout_engine("none")
        leg = ax_spec.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), ncol=1, handlelength=1.6)
        fig.canvas.draw()
        pad = leg.get_window_extent().x0 - ax_spec.get_window_extent().x1
        need = (leg.get_window_extent().width + pad) / fig.bbox.width
        pos = ax_spec.get_position()
        ax_spec.set_position([pos.x0, pos.y0, pos.width - need, pos.height])
    else:
        ax_spec.axis("off")
        ax_spec.text(0.5, 0.5, "POD spectrum unavailable", ha="center", va="center")

    caption = (
        "Figure 1. Dataset overview, one row per dataset (rows a to h in pairs; the last panel is the POD spectrum). Left column: temporal mean velocity field (train "
        "block only); colour is speed magnitude, arrows are a subsampled velocity "
        "quiver. Right column: one instantaneous snapshot (mean plus fluctuation) at "
        "the first gallery index of the same dataset. Bottom panel: cumulative POD "
        "energy fraction captured by the first r modes, one line per dataset, computed "
        "on the training block. No averaging or spread is shown in this figure; each "
        "panel is a single field or a single deterministic spectrum."
    )
    C.save_checked(fig, NAME + ("_compact" if compact else ""), caption)
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(compact="--compact" in sys.argv))
