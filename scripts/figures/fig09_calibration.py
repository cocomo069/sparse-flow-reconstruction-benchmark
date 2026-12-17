"""Figure 9: reliability diagrams and CRPS against sensor count.

Two figures, each a 2 x 2 grid with one panel per dataset:

* ``F09_reliability``: empirical against nominal coverage of the central Gaussian-fit
  interval at p = 32, for diffusion (soft DPS), the deep ensemble of shallow decoders and the
  analytic Bayesian linear posterior. The 19 nominal levels (0.05 to 0.95) are the ones the
  evaluator stores in each run's per-snapshot record; they are pooled over every evaluated
  snapshot and valid pixel of that run, so a method is judged on its own evaluation
  snapshots (diffusion: the ``test_diff`` prefix, the others: the full test split). The
  miscalibration area in each panel box is the stored row value and equals the trapezoidal area
  between the curve and the diagonal (re-checked here against the stored curve).
* ``F09_crps_vs_p``: CRPS against sensor count. Here the three methods **are** compared on
  identical snapshots: every CRPS is re-averaged from the per-snapshot record over the
  diffusion evaluation snapshots of that dataset, because the stored row
  means average different snapshot sets. On a dataset with no diffusion rows (cylinder at
  Re = 200) the stored full-test value is used and the caption says so.

Cells with no run are skipped and listed on the console.

Run with ``python -m scripts.figures.fig09_calibration`` from the repository root.
"""

from __future__ import annotations

import src.paths as paths  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np

from scripts.figures import fig_common as C
from scripts.figures import style

NAME_REL = "F09_reliability"
NAME_CRPS = "F09_crps_vs_p"
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
METHODS = ("diff_dps", "sd_ens", "bayes")
P_REL = 32
P_GRID = (2, 4, 8, 16, 32, 64, 128)


def _trapz_area(nom: np.ndarray, emp: np.ndarray) -> float:
    d = np.abs(emp - nom)
    return float(np.sum(0.5 * (d[1:] + d[:-1]) * np.diff(nom)))


def _reliability(df) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(style.FULL_WIDTH_IN, 5.5), squeeze=False,
                             gridspec_kw={"wspace": 0.28, "hspace": 0.32})
    letters = iter("abcd")
    drawn = False
    for k, dataset in enumerate(DATASETS):
        ax = axes[k // 2][k % 2]
        C.hdr(f"{NAME_REL} {dataset}")
        n_curves = 0
        areas: list[str] = []
        for m in METHODS:
            row = C.method_row(df, dataset, m, P_REL, verbose=True)
            if row is None:
                style.note_skip(NAME_REL, f"{dataset}: {C.short_label(m)} at p={P_REL} has no row")
                continue
            ps = C.per_snapshot(str(row["run_id"]))
            if ps is None or "reliability_nominal_leray0" not in ps:
                style.note_skip(NAME_REL, f"{dataset}: {C.short_label(m)} run has no reliability curve")
                continue
            nom = ps["reliability_nominal_leray0"]
            emp = ps["reliability_empirical_leray0"]
            area_curve = _trapz_area(nom, emp)
            area_row = float(row["miscal_area"])
            assert abs(area_curve - area_row) < 1e-6, (dataset, m, area_curve, area_row)
            ms = style.method_style(m)
            ax.plot(nom, emp, color=ms.color, linestyle=ms.linestyle, marker=ms.marker, markersize=3.5,
                    linewidth=1.3, label=C.short_label(m), clip_on=False,
                    zorder=4 if m == "diff_dps" else 3)
            areas.append(f"{C.short_label(m)}: {area_row:.3f}")
            print(f"  {C.short_label(m):<16s} run {row['run_id']}  n_test {int(row['n_test'])}  "
                  f"empirical coverage at nominal 0.50/0.80/0.95: "
                  f"{emp[np.isclose(nom, 0.5)][0]:.3f} / {emp[np.isclose(nom, 0.8)][0]:.3f} / {emp[np.isclose(nom, 0.95)][0]:.3f}  "
                  f"miscalibration area {area_row:.4f}")
            n_curves += 1
        ax.plot([0, 1], [0, 1], color="black", linewidth=0.9, linestyle=(0, (1, 2)), label="Perfect calibration")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.set_box_aspect(1)   # coverage plots stay square on the shorter figure
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("nominal coverage (probability)")
        ax.set_ylabel("empirical coverage (probability)")
        ax.set_title(f"({next(letters)}) {C.panel_title(dataset)}", fontsize=8.5, loc="left")
        if n_curves == 0:
            ax.text(0.5, 0.5, "no run yet", ha="center", va="center", transform=ax.transAxes, fontsize=8)
        else:
            drawn = True
            # the upper-left corner is empty for every curve drawn here (they lie on or below
            # the diagonal except diffusion, which stays below y = 0.75 for x < 0.4)
            # Upper left is clear except on the Re = 100 wake, where diffusion runs above
            # the diagonal through it; there the lower right is clear instead.
            _x, _y, _ha, _va = (0.97, 0.03, "right", "bottom") if dataset == "cyl_re100" else (0.03, 0.97, "left", "top")
            ax.text(_x, _y, "\n".join(["Miscalibration area"] + areas), transform=ax.transAxes,
                    fontsize=7.5, va=_va, ha=_ha, linespacing=1.2, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.7", linewidth=0.5))
    if not drawn:
        plt.close(fig)
        style.note_skip(NAME_REL, "no curve for any dataset")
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
    caption = (
        f"Figure 9a. Reliability diagrams at p = {P_REL} sensors ({C.BASELINE_TEXT}): empirical against "
        "nominal coverage of the central Gaussian-fit prediction interval, for diffusion (soft DPS, 8 samples, "
        "guidance scale chosen on validation), the deep ensemble of shallow decoders (10 members) and the analytic "
        "Bayesian linear posterior. The interval is the mean plus or minus a Gaussian quantile times the "
        "standard deviation, with the standard deviation taken from the members for the two ensembles and from "
        "the posterior for Bayesian linear, and coverage is pooled over all evaluated snapshots and valid pixels of "
        "each run. A curve below the diagonal means intervals that are too narrow (over-confident), above means "
        "too wide. The box in each panel gives, per method, the area between its curve and the diagonal (0 is perfect). "
        "Diffusion is scored on the 32-snapshot (16 for the cylinder) prefix of the test split chosen for the "
        "sampler comparison, the other methods on the full test split. A panel lists only the methods that have "
        "been run at this cell."
    )
    C.save_checked(fig, NAME_REL, caption)


def _crps(df) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(style.FULL_WIDTH_IN, 4.4), squeeze=False,
                             gridspec_kw={"wspace": 0.3, "hspace": 0.38})
    letters = iter("abcd")
    drawn = False
    used_stored = []
    for k, dataset in enumerate(DATASETS):
        ax = axes[k // 2][k % 2]
        C.hdr(f"{NAME_CRPS} {dataset}")
        ref = C.reference_set(df, dataset)
        if ref is None:
            used_stored.append(dataset)
            print(f"  no diffusion rows: using each method's own full-test CRPS ({dataset})")
        allv = []
        for m in METHODS:
            xs, ys = [], []
            for p in P_GRID:
                row = C.method_row(df, dataset, m, p, verbose=False)
                if row is None:
                    continue
                v = C.matched_mean(row, "crps", ref)
                if v is None:
                    style.note_skip(NAME_CRPS, f"{dataset}: {C.short_label(m)} p={p}: run does not cover the matched snapshots")
                    continue
                xs.append(p)
                ys.append(v)
            if not xs:
                style.note_skip(NAME_CRPS, f"{dataset}: {C.short_label(m)} has no row at any p")
                continue
            ms = style.method_style(m)
            ax.plot(xs, ys, **ms.line_kwargs(label=C.short_label(m)))
            allv += ys
            print(f"  {C.short_label(m):<16s} " + "  ".join(f"p={x}: {y:.5g}" for x, y in zip(xs, ys)))
        ax.set_xscale("log", base=2)
        ax.set_xticks(P_GRID)
        ax.set_xticklabels([str(p) for p in P_GRID])
        ax.set_xlabel("sensor count $p$")
        if allv:
            drawn = True
            if max(allv) / max(min(allv), 1e-12) > 10:
                C.log_y_axis(ax, label="CRPS (log scale)")  # units per flow are in the caption
            else:
                ax.set_ylabel("CRPS")
        else:
            ax.text(0.5, 0.5, "no run yet", ha="center", va="center", transform=ax.transAxes, fontsize=8)
            ax.set_ylabel("CRPS")
        ax.set_title(f"({next(letters)}) {C.panel_title(dataset)}", fontsize=8.5, loc="left")
    if not drawn:
        plt.close(fig)
        style.note_skip(NAME_CRPS, "no CRPS for any dataset")
        return
    # one shared legend above the grid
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
    caption = (
        f"Figure 9b. Continuous ranked probability score (CRPS, mean absolute error scale, lower is better) against "
        f"sensor count ({C.BASELINE_TEXT}). Every point is re-averaged from the per-snapshot record over the "
        "same snapshots, the diffusion evaluation snapshots of that dataset, so the three methods are compared "
        "on identical fields"
        + (f"; for {', '.join(C.plain_label(d) for d in used_stored)} no diffusion run exists yet and each method's own "
           "full test split is used" if used_stored else "")
        + ". CRPS is in the velocity units of each dataset (m/s for the PIV bubble, freestream velocity for the "
        "cylinder wakes, nondimensional for Kolmogorov flow) and is not comparable between panels. The "
        "ensemble methods use the energy-form estimator with a 1/(2 M^2) pair term, which is slightly "
        "optimistic for a finite ensemble (M = 8 for diffusion, 10 for the deep ensemble); the Bayesian "
        "linear posterior uses the closed Gaussian form. Gaps are cells not yet run."
    )
    C.save_checked(fig, NAME_CRPS, caption)


def main() -> int:
    style.apply_style()
    df = C.load_df()
    if df.empty:
        style.note_skip("F09", "results table is empty")
        return 0
    _reliability(df)
    _crps(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
