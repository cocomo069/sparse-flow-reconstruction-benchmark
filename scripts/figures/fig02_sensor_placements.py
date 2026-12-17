"""Figure 2: sensor placements.

QR pivot, random, uniform grid and (where the dataset has a wall row) wall-constrained
placement, each overlaid as scatter points on the dataset's mean-field speed magnitude,
at the baseline sensor budget p = 32. A dataset without a wall row
(the periodic Kolmogorov flow, and the cylinder wake, which has no solid boundary inside
the field of view other than the penalised body) simply omits that one panel rather than
drawing an empty placeholder.

Run with ``python -m scripts.figures.fig02_sensor_placements`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures import fig_common as C
from scripts.figures import style
from scripts.figures.data_io import available_datasets
from src.datasets import load_dataset
from src.linear.pod import get_pod
from src.sensors import qr_pivot_placement, random_placement, uniform_placement, wall_placement

NAME = "F02_sensor_placements"
P_BASELINE = 32
POD_RMAX = 128


def _panel(ax, ds, ss, title: str) -> None:
    speed = np.sqrt(ds.mean[0] ** 2 + ds.mean[1] ** 2)
    speed = np.where(ds.mask, speed, np.nan)
    ax.imshow(
        speed, origin="lower",
        extent=[float(ds.x[0]), float(ds.x[-1]), float(ds.y[0]), float(ds.y[-1])],
        aspect="equal", cmap="Greys", alpha=0.85,
    )
    xs = ds.x[ss.ix]
    ys = ds.y[ss.iy]
    ax.scatter(xs, ys, s=18, c="#D55E00", edgecolors="black", linewidths=0.4, zorder=3, clip_on=False)
    ax.set_title(title, fontsize=8, loc="left")
    length_unit = ds.meta.get("h5_attrs", {}).get("length_unit", "")
    ax.set_xlabel(f"x ({length_unit})" if length_unit else "x")
    ax.set_ylabel(f"y ({length_unit})" if length_unit else "y")


def _one_dataset(fig_dir_name: str, ds) -> None:
    try:
        pod = get_pod(ds, r_max=min(POD_RMAX, ds.n))
    except Exception as exc:  # noqa: BLE001
        style.note_skip(NAME, f"{ds.name}: POD basis unavailable for placement, skipping ({exc})")
        return

    placements: list[tuple[str, object]] = []
    try:
        placements.append(("QR pivot", qr_pivot_placement(pod, ds, P_BASELINE)))
    except Exception as exc:  # noqa: BLE001
        style.note_skip(NAME, f"{ds.name}: QR placement failed ({exc})")
    try:
        placements.append(("Random, seed 0", random_placement(ds, P_BASELINE, seed=0)))
    except Exception as exc:  # noqa: BLE001
        style.note_skip(NAME, f"{ds.name}: random placement failed ({exc})")
    try:
        placements.append(("Uniform grid", uniform_placement(ds, P_BASELINE)))
    except Exception as exc:  # noqa: BLE001
        style.note_skip(NAME, f"{ds.name}: uniform placement failed ({exc})")
    if ds.wall_row is not None:
        try:
            placements.append(("Wall-constrained", wall_placement(pod, ds, P_BASELINE, seed=0)))
        except Exception as exc:  # noqa: BLE001
            style.note_skip(NAME, f"{ds.name}: wall placement failed ({exc})")

    if not placements:
        style.note_skip(NAME, f"{ds.name}: no placement succeeded, skipping dataset")
        return

    ncols = 2
    nrows = int(np.ceil(len(placements) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=style.figsize("full", aspect=0.5, ncols=ncols, nrows=nrows),
        squeeze=False, gridspec_kw={"hspace": 0.6, "wspace": 0.3},
    )
    letters = iter("abcdefgh")
    for i, (label, ss) in enumerate(placements):
        ax = axes[i // ncols][i % ncols]
        _panel(ax, ds, ss, f"({next(letters)}) {label}, $p$ = {P_BASELINE}")
    for j in range(len(placements), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle("")  # no in-figure title (house style): dataset name goes in the caption
    caption = (
        f"Figure 2 ({C.plain_label(ds.name)}). Sensor locations "
        f"chosen by each placement rule at p = {P_BASELINE} sensors (both velocity "
        "components read at each point), overlaid as orange markers on the grey-scale "
        "mean-field speed magnitude. A single, deterministic placement is shown per "
        "panel; QR pivot and wall-constrained placement are deterministic given the "
        "POD basis, random placement uses seed 0."
    )
    C.save_checked(fig, f"{NAME}_{fig_dir_name}", caption)


def main() -> int:
    style.apply_style()
    datasets = available_datasets()
    if not datasets:
        style.note_skip(NAME, "no processed dataset found; nothing to draw")
        return 0
    for name in datasets:
        try:
            ds = load_dataset(name)
        except Exception as exc:  # noqa: BLE001
            style.note_skip(NAME, f"{name}: could not load ({exc})")
            continue
        _one_dataset(name, ds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
