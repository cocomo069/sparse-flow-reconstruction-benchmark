"""Table T5: compute cost per method and dataset.

Columns: trainable parameters, training wall-clock, training device, inference seconds per
snapshot, inference device. All read from the baseline cell at p = 32 (QR placement, 1%
Gaussian noise, static sensors, full training set, training seed 0, raw output); diffusion at
50 reverse steps and 8 members with the validation-selected guidance scale, so its inference
time includes drawing the whole ensemble.

Training time source. A results row carries ``train_wall_s = 0`` when the trained artefact
was cached, so for any method with a ``train_hash`` the training cost is read from the
training record ``results/trainings/<hash>.json`` (asserted to belong to the same method
and dataset). A method with no training hash (linear methods, controls) uses the row's own
``train_wall_s``, which is the fit time at that cell. If no training record exists the cell
is n/a and the console says why.

A method with no evaluation row at the baseline cell but exactly one training record for its
dataset (diffusion on the Re = 200 wake, operators not yet evaluated; never a per-sensor-set model, whose
record would belong to some other sensor count) gets a row with
training cost only; if several records exist (several seeds or sizes) no row is printed
rather than guessing which one is meant.

Run with ``python -m scripts.tables.t5_compute`` from the repository root.
"""

from __future__ import annotations

import json

import src.paths as paths  # noqa: F401

from scripts.figures import fig_common as C
from scripts.tables.table_io import write_table

NAME = "T5_compute"
P_BASE = 32
METHODS = ("mean", "voronoi", "gpod", "bayes", "sd", "sd_ens", "deeponet", "fno", "diff_dps")
DATASETS = ("piv_tsb", "kolm_re40", "cyl_re100", "cyl_re200")
TRAIN_DIR = paths.RESULTS / "trainings"


def _records(method: str, dataset: str) -> list[dict]:
    out = []
    for f in sorted(TRAIN_DIR.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if d.get("method") == method and d.get("dataset") == dataset:
            out.append(d)
    return out


def _record_by_hash(h: str, method: str, dataset: str) -> dict | None:
    f = TRAIN_DIR / f"{h}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    assert d.get("method") == method and d.get("dataset") == dataset, (
        f"training record {h} belongs to {d.get('method')}/{d.get('dataset')}, not {method}/{dataset}"
    )
    return d


def _secs(v) -> str:
    if v is None:
        return "n/a"
    if v < 0.01:
        return "< 0.01"
    if v < 100:
        return f"{v:.1f}"
    return f"{v:,.0f}"


def _infer(v) -> str:
    if v is None or v != v:
        return "n/a"
    return f"{v:.2g}" if v < 0.1 else f"{v:.2f}"


def _device(d) -> str:
    return {"cpu": "CPU", "cuda": "GPU"}.get(str(d), str(d) if d else "n/a")


def main() -> int:
    df = C.load_df()
    if df.empty:
        print("[SKIP] T5_compute: results table is empty")
        return 0

    out_rows: list[list[str]] = []
    for dataset in DATASETS:
        for m in METHODS:
            row = C.method_row(df, dataset, m, P_BASE, verbose=False)
            h = ""
            if row is not None:
                h = str(row["train_hash"]) if isinstance(row["train_hash"], str) else ""
                h = "" if h in ("", "nan") else h
            n_params = infer = idev = tdev = train_s = None
            tag = ""
            if row is not None:
                n_params = int(row["n_params"])
                infer = float(row["infer_s_per_snap"])
                idev = row["infer_device"]
                if h:
                    rec = _record_by_hash(h, m, dataset)
                    if rec is None:
                        print(f"[SKIP] T5 training time: {dataset} {C.short_label(m)} (hash {h} has no training record)")
                    else:
                        train_s, tdev = float(rec["train_wall_s"]), rec["device"]
                        if n_params == 0 and rec.get("n_params"):
                            n_params = int(rec["n_params"])
                else:
                    train_s, tdev = float(row["train_wall_s"]), row["train_device"]
            else:
                recs = _records(m, dataset) if m in ("diff_dps", "deeponet", "fno") else []
                if len(recs) == 1:
                    train_s, tdev = float(recs[0]["train_wall_s"]), recs[0]["device"]
                    n_params = int(recs[0]["n_params"]) or None
                    tag = " (no evaluation run yet)"
                    print(f"[NOTE] T5: {dataset} {C.short_label(m)}: no baseline evaluation row, training record only")
                else:
                    print(f"[SKIP] T5: {dataset} {C.short_label(m)} (no baseline row, {len(recs)} training records)")
                    continue
            linear_like = m in ("mean", "voronoi", "gpod", "bayes")
            params_txt = "n/a" if n_params is None else ("0" if linear_like else f"{n_params:,}")
            out_rows.append([
                C.table_label(dataset), C.short_label(m) + tag, params_txt, _secs(train_s),
                _device(tdev), _infer(infer), _device(idev),
            ])
            print(f"  {dataset:<10s} {C.short_label(m):<16s} params {params_txt:>11s}  train {_secs(train_s):>8s} s ({_device(tdev)})  "
                  f"infer {_infer(infer):>7s} s/snapshot ({_device(idev)})"
                  + (f"  run {row['run_id']}" if row is not None else ""))

    if not out_rows:
        print("[SKIP] T5_compute: nothing to tabulate")
        return 0

    headers = ["Dataset", "Method", "Parameters", "Training time (s)", "Training device", "Inference (s per snapshot)",
               "Inference device"]
    caption = (
        "Table T5. Compute cost at the baseline cell (p = 32 sensors, QR placement, 1% Gaussian noise): trainable "
        "parameters, wall-clock training time, and inference time per reconstructed snapshot, with the device each "
        "ran on. Diffusion inference includes drawing the full 8-member ensemble at 50 reverse steps. n/a marks a "
        "quantity with no record."
    )
    notes = (
        "Training time is the wall-clock time stored in the training record of the trained model, not the "
        "per-evaluation row, which reads zero when a cached model is reused. Linear methods and the controls have "
        "no training stage; their entry is the fit time recorded at this cell, and the shared POD basis is cached "
        "on disk with its one-off decomposition cost not attributed to any row. Shallow decoders are trained per "
        "sensor set, so the figure applies to p = 32 only. Diffusion and operator models are trained once per "
        "dataset and reused for every sensor count. The recorded time of a diffusion model that was stopped and "
        "resumed covers only the process that wrote the record: the Re = 100 and Re = 200 wake models were resumed "
        "twice, and their step logs show segments whose total differs from the recorded figure, so those two "
        "diffusion training times should not be quoted as total cost. The PIV diffusion model was resumed three "
        "times and has no training record at all, so its training time is n/a rather than reconstructed. The "
        "Kolmogorov model ran in a single process, and its record agrees with its step log to 0.1%. Inference and "
        "training times were measured on this machine (CPU for linear methods and shallow decoders, a 4 GB GPU for "
        "diffusion and operators) while the CPU and GPU job queues were running concurrently, so absolute values may include contention and "
        "are indicative; the ordering of methods, which spans orders of magnitude, is the reliable content. Parameter counts are those of the trained network; the "
        "diffusion count is the denoiser U-Net and is the same for every dataset. Rows marked as having no "
        "evaluation run yet show training cost only."
    )
    written = write_table(NAME, headers, out_rows, caption, notes, col_align="llrrcrc")
    for pth in written:
        print(f"[OK]   wrote {pth}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
