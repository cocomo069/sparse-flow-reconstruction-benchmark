"""Shared matplotlib style, colour map and small figure-plumbing helpers.

Every figure script imports this module and nothing else for styling, so that colour,
line style, font size and output paths are defined in exactly one place. Colours are
assigned by method **family** (control, linear, decoder, operator, diffusion) from the
colour-blind-safe Okabe-Ito palette; variants inside a family are told apart by line
style and marker, never by colour, so a reader can see family-level patterns at a glance
even in a print-out.

Import order matters project-wide: every script under the repository root imports ``src.paths``
before anything else that might touch HDF5 or the filesystem. Figure scripts are no
exception; see the ``import src.paths`` line at the top of every ``fig*.py`` file.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: never pops a window, never blocks a sweep

import matplotlib.pyplot as plt

from src import paths
from src.registry import SPECS

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Output locations
# --------------------------------------------------------------------------------------

FIGURES_DIR: Path = paths.FIGURES
TABLES_DIR: Path = paths.RESULTS / "tables"


def ensure_output_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------
# Colour-blind-safe palette (Okabe and Ito, 2008), one colour per method family
# --------------------------------------------------------------------------------------

FAMILY_COLORS: dict[str, str] = {
    "control": "#999999",    # grey
    "linear": "#0072B2",     # blue
    "decoder": "#009E73",    # bluish green
    "operator": "#E69F00",   # orange
    "diffusion": "#D55E00",  # vermillion
    "debug": "#CC79A7",      # reddish purple, never actually plotted
}

FAMILY_LABELS: dict[str, str] = {
    "control": "Control",
    "linear": "Linear",
    "decoder": "Regression (decoder)",
    "operator": "Operator learning",
    "diffusion": "Generative (diffusion)",
}

#: Line style and marker per method key, distinguishing variants within one family.
#: Every key from ``src.registry.SPECS`` (bar the debug hook) has an entry so a new
#: method never falls through to a silent default that would be hard to notice in print.
_VARIANT_STYLE: dict[str, dict[str, Any]] = {
    "mean": {"linestyle": "-", "marker": "o"},
    "voronoi": {"linestyle": "--", "marker": "s"},
    "gpod": {"linestyle": "-", "marker": "o"},
    "bayes": {"linestyle": "--", "marker": "^"},
    "sd": {"linestyle": "-", "marker": "o"},
    "sd_ens": {"linestyle": "--", "marker": "s"},
    "deeponet": {"linestyle": "-", "marker": "o"},
    "fno": {"linestyle": "--", "marker": "s"},
    "fno_spec": {"linestyle": ":", "marker": "^"},
    "diff_dps": {"linestyle": "-", "marker": "o"},
    "diff_replace": {"linestyle": "--", "marker": "s"},
    "diff_phys": {"linestyle": ":", "marker": "^"},
}


class MethodStyle:
    """Everything a figure needs to draw one method consistently."""

    __slots__ = ("key", "label", "family", "color", "linestyle", "marker")

    def __init__(self, key: str) -> None:
        spec = SPECS.get(key)
        self.key = key
        self.label = spec.label if spec is not None else key
        self.family = spec.family if spec is not None else "debug"
        self.color = FAMILY_COLORS.get(self.family, "#000000")
        variant = _VARIANT_STYLE.get(key, {"linestyle": "-", "marker": "o"})
        self.linestyle = variant["linestyle"]
        self.marker = variant["marker"]

    def line_kwargs(self, **overrides: Any) -> dict[str, Any]:
        out = dict(color=self.color, linestyle=self.linestyle, marker=self.marker,
                    label=self.label, markersize=4, linewidth=1.4)
        out.update(overrides)
        return out


def method_style(key: str) -> MethodStyle:
    return MethodStyle(key)


# --------------------------------------------------------------------------------------
# Dataset display names (never a raw config key in a figure, per the REVTeX house guide)
# --------------------------------------------------------------------------------------

DATASET_ORDER: tuple[str, ...] = ("piv_tsb", "cyl_re100", "cyl_re200", "kolm_re40")

#: Static fallback only. ``kolm_re40`` is a config-compatibility name left over from a
#: viscosity value that turned out to be laminar; it is NOT
#: Re = 40 under any convention actually used in this project (Re = 100 naive, Re = 12.5
#: Chandler-Kerswell). Never hardcode a Reynolds number for it here: :func:`dataset_label`
#: reads the true operating point from the dataset's own JSON sidecar every time, and this
#: dict entry is used only if that read fails (e.g. the file is not on disk yet).
DATASET_LABELS: dict[str, str] = {
    "piv_tsb": "PIV separation bubble",
    "cyl_re100": "Cylinder wake, Re = 100",
    "cyl_re200": "Cylinder wake, Re = 200",
    "kolm_re40": "Kolmogorov flow",
    "synthetic": "Synthetic (rank-6 fixture)",
}

_dataset_label_cache: dict[str, str | None] = {}
_dataset_reynolds_note_cache: dict[str, str | None] = {}


def _solver_params(name: str) -> dict[str, Any] | None:
    """``ds.meta['provenance']['solver_params']`` for a solver-generated dataset, or None."""
    try:
        from src.datasets import load_dataset  # local import: keep style.py import-light
        ds = load_dataset(name)
    except Exception:  # noqa: BLE001 - missing/unprocessed dataset, or any load failure
        return None
    return ds.meta.get("provenance", {}).get("solver_params")


def dataset_label(name: str) -> str:
    """Short, print-safe dataset label for titles and legends.

    For a solver dataset whose config name encodes a Reynolds number that is not what was
    actually simulated (``kolm_re40``: named for Re = 40, actually run at nu = 0.01, which
    is Re = 100 naive or Re = 12.5 Chandler-Kerswell), the true
    viscosity is read from the dataset's own JSON sidecar every call, never parsed from the
    name and never hardcoded, so a re-run at a different viscosity cannot silently mislabel
    a figure again. Falls back to :data:`DATASET_LABELS` (which deliberately carries no
    Reynolds number for this dataset) if the sidecar cannot be read.
    """
    if name not in _dataset_label_cache:
        label: str | None = None
        params = _solver_params(name)
        if params and "nu" in params and name == "kolm_re40":
            label = rf"Kolmogorov flow, $\nu = {params['nu']:g}$"
        _dataset_label_cache[name] = label
    return _dataset_label_cache[name] or DATASET_LABELS.get(name, name)


def dataset_reynolds_note(name: str) -> str | None:
    """Full Reynolds-convention text for a caption, or None if not applicable.

    Two conventions cannot be compressed into one axis label honestly, so the
    number in the title is nu alone and the Reynolds numbers, in both conventions in use in
    this project, belong in the caption instead.
    """
    if name not in _dataset_reynolds_note_cache:
        note: str | None = None
        params = _solver_params(name)
        if params and {"nu", "Re_naive", "Re_ck"} <= params.keys():
            note = (
                f"For {name}, nu = {params['nu']:g}: Re = 1/nu = {params['Re_naive']:g} "
                "in the naive convention, or Re = sqrt(chi) n^(-3/2)/nu = "
                f"{params['Re_ck']:g} under the Chandler and Kerswell (2013) convention "
                f"at forcing wavenumber n = {params.get('forcing_n', '?')}. The dataset "
                f"keeps the config name '{name}' for compatibility only; neither "
                "convention gives Re = 40, which was the originally specified operating "
                "point and turned out to be laminar."
            )
        _dataset_reynolds_note_cache[name] = note
    return _dataset_reynolds_note_cache[name]


def reynolds_notes_for(datasets: list[str] | tuple[str, ...]) -> str:
    """Concatenated :func:`dataset_reynolds_note` text for every dataset that has one.

    Empty string if none apply, so a caller can always do
    ``caption + " " + style.reynolds_notes_for(datasets)`` without a conditional.
    """
    notes = [n for n in (dataset_reynolds_note(d) for d in datasets) if n]
    return " ".join(notes)

PLACEMENT_LABELS: dict[str, str] = {
    "qr": "QR pivot",
    "random": "Random",
    "uniform": "Uniform grid",
    "wall": "Wall-constrained",
}

# --------------------------------------------------------------------------------------
# rcParams: print-legible at single- and double-column width
# --------------------------------------------------------------------------------------

#: Figure widths in inches, matching the house REVTeX guide (17.8 cm full, 8.6 cm column).
FULL_WIDTH_IN: float = 17.8 / 2.54
COLUMN_WIDTH_IN: float = 8.6 / 2.54


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "legend.framealpha": 0.9,
        "lines.linewidth": 1.4,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "font.family": "serif",
        "pdf.fonttype": 42,   # embed as real text, not paths
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "mathtext.fontset": "dejavuserif",
    })


def figsize(width: str = "column", aspect: float = 0.75, ncols: int = 1, nrows: int = 1) -> tuple[float, float]:
    """Figure size in inches. ``width`` is 'column' (8.6 cm) or 'full' (17.8 cm).

    ``aspect`` is height / width of a single panel; ``ncols``/``nrows`` tile that panel.
    """
    w = COLUMN_WIDTH_IN if width == "column" else FULL_WIDTH_IN
    panel_w = w / max(ncols, 1)
    h = panel_w * aspect * max(nrows, 1)
    return (w, h)


# --------------------------------------------------------------------------------------
# Panel lettering and saving
# --------------------------------------------------------------------------------------


def label_panel(ax, letter: str, loc: tuple[float, float] = (0.03, 0.93)) -> None:
    ax.text(
        *loc, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold",
        va="top", ha="left",
    )


def savefig(fig, name: str, caption: str | None = None) -> list[Path]:
    """Write ``name.pdf`` and ``name.png`` (300 dpi) to ``figures/``.

    If ``caption`` is given, also writes ``name_caption.txt`` next to the images: plain
    language describing what is plotted, the aggregation and the spread. Returns the list of paths written.
    """
    ensure_output_dirs()
    out: list[Path] = []
    for ext in ("pdf", "png"):
        p = FIGURES_DIR / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        out.append(p)
    if caption:
        cap_path = FIGURES_DIR / f"{name}_caption.txt"
        cap_path.write_text(caption.strip() + "\n", encoding="utf-8")
        out.append(cap_path)
    plt.close(fig)
    return out


def note_skip(figure_name: str, reason: str) -> None:
    """Uniform, greppable console message for a figure (or panel) that had no data yet."""
    print(f"[SKIP] {figure_name}: {reason}")


def note_done(paths_written: list[Path]) -> None:
    for p in paths_written:
        print(f"[OK]   wrote {p}")
