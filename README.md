# Sparse flow reconstruction benchmark

A controlled comparison of seven ways to reconstruct a full 2D velocity field from 2 to 128 point
sensors: gappy POD, Bayesian linear estimation, a shallow decoder and its deep ensemble, DeepONet,
FNO, and guided diffusion (diffusion posterior sampling), plus two non-learned controls. Each
method is tuned on validation data and scored on identical test snapshots on three flows: a
low-rank cylinder wake, chaotic Kolmogorov flow, and experimental PIV of a turbulent separation
bubble. The benchmark measures reconstruction error, divergence of the reconstructed field and
calibration of the predicted uncertainty.

**Diffusion has the lowest error on chaotic Kolmogorov flow from 32 sensors (0.169 against 0.229 for
the best other method, 26 to 49 % lower at 32 to 64 sensors), but it has the highest error of the
seven methods at 8 sensors or fewer and is 62 to 119 times worse than the best method on the
cylinder wake.**

| Error against sensor count | Calibration of the uncertainty |
|---|---|
| ![Relative L2 error against sensor count for all methods on the four datasets](figures/F03_degradation_curve.png) | ![Reliability diagrams](figures/F09_reliability.png) |
| **Reconstructions at 32 sensors, Kolmogorov flow** | **Cost against accuracy** |
| ![Truth and reconstructions at 32 sensors](figures/F04_gallery_kolm_re40_p32.png) | ![Inference cost against matched error](figures/F11_cost_accuracy.png) |

## Results

Relative L2 error of the velocity fluctuation field at 32 sensors (QR-pivot placement, 1 % sensor
noise), every method scored on the same matched snapshots (the first 32 test snapshots of the
diffusion evaluation split, 16 on the cylinder wake). Lower is better. Source:
`results/results_test_diff.csv`; all sensor counts and the full tables are in
[`docs/results.md`](docs/results.md).

| Method | Cylinder wake, Re 100 | Kolmogorov flow | PIV separation bubble |
|---|---:|---:|---:|
| Mean field (control) | 1.0000 | 1.000 | 1.000 |
| Voronoi fill (control) | 1.4236 | 0.481 | 1.039 |
| Gappy POD | 0.0052 | 0.251 | 0.847 |
| Bayesian linear | 0.0040 | 0.229 | 0.794 |
| Shallow decoder | 0.0024 | 0.348 | 0.813 |
| Shallow decoder, deep ensemble | 0.0014 | 0.298 | 0.801 |
| DeepONet | 0.1090 | 0.409 | 0.836 |
| FNO | 0.0394 | 0.251 | 0.781 |
| FNO, Kolmogorov specialist | n/a | 0.243 | n/a |
| Guided diffusion (DPS) | 0.1588 | 0.169 | 0.904 |

Checked against:

- Solver verification: the cylinder-wake solver converges at second order on the Taylor-Green
  vortex (fitted order 1.996) and keeps the discrete divergence at 7e-15
  (`results/verification_cyl_re100.json`). The Kolmogorov solver reproduces the laminar solution
  to 9.3e-15 and its flow is chaotic (`results/kolmogorov_validation.json`).
- PIV: the POD used here matches an independent POD of the same data (largest relative eigenvalue
  difference 4.0e-10 over 300 modes) and recovers the low-frequency and shear-layer modes reported for this flow
  (`results/tsb_pod_verification.json`, `results/piv_physics_validation.json`).
- The matched-snapshot table was recomputed from `results/results_test_diff.csv` and agrees with
  `results/tables/T2_master_results.md` in every cell shown here. The figure and table scripts
  were rerun on the shipped files and give the same numbers (see Reproducing the figures).

Findings:

- Kolmogorov flow: diffusion beats the best other method from 32 sensors (0.0808 against 0.158 at
  64, 0.0709 against 0.0988 at 128) and is worse than the mean field at 2 sensors. At 16 sensors
  it is still behind Bayesian linear estimation (0.374 against 0.274), so the crossover lies
  between 16 and 32 sensors.
- Cylinder wake: a shallow decoder reconstructs the flow almost exactly (0.0024, 0.0014 for the
  deep ensemble). Diffusion's sampling noise sets an error floor 62 to 119 times higher.
- PIV: every method lies between 0.78 and 0.90 at 32 sensors. FNO (0.781) and Bayesian linear
  estimation (0.794) differ by less than the 95 % interval over test snapshots (0.024 each).
  Even the best possible reconstruction from 32 POD modes has an error of 0.739.
- Calibration: diffusion's 95 % intervals cover 89.0 to 99.8 % of the truth over the nine cells
  checked; Bayesian linear estimation covers 26 % at 128 sensors on Kolmogorov flow, and the
  deep ensemble covers 16 to 29 % on PIV (`results/tables/T3_calibration.md`).
- Physics: projecting onto divergence-free fields raises the error of every method except the
  controls on PIV, because the measured planar field is not divergence-free (normalised
  divergence 0.549). On the simulated flows it is neutral to helpful for most methods.
- Guidance: the diffusion guidance scale is selected on validation data per dataset (10, 30 and 100
  for PIV, Kolmogorov and the Re 100 wake). Scale 1 would have understated diffusion by 3.8 times
  on the wake and 6.4 times on Kolmogorov flow (`results/zeta_selection.json`).
- Cost: 37.8 GPU hours in total, 21.8 for training and 16.0 for inference, of which diffusion
  sampling is 15.1.

Limits:

- Each table entry is one training run (seed 0), and the intervals are over test snapshots, not
  training seeds. Three seeds were trained for some models only: at 32 sensors on Kolmogorov flow
  they span 0.231 to 0.251 for FNO and 0.387 to 0.423 for DeepONet, and 0.342 to 0.348 for the
  shallow decoder. Diffusion was trained once per dataset.
- The matched comparison uses 32 snapshots (16 on the Re 100 wake), so differences of a few
  percent, such as FNO against Bayesian linear estimation on PIV, are not resolved.
- The cylinder-wake Strouhal number is about 5 % above the literature value at both Reynolds
  numbers, and the Re 200 case misses its acceptance window by 0.27 %. Confinement explains about a
  fifth of the offset; the rest is unexplained (`docs/solver_cylinder_notes.md`). The Re 200 wake
  has no diffusion model.
- PIV errors are measured against the provider's processed field, which carries measurement noise
  and is not divergence-free.
- The dataset called `kolm_re40` was simulated at viscosity 0.01 (Re 100 by the naive convention,
  12.5 by the Chandler and Kerswell convention), not Re 40; the name is historical.
- The result files record only `cpu` or `cuda` for the device, not library versions or the GPU
  model. A rerun with other library versions will move the trained-model rows slightly.

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q                      # 215 passed, 4 skipped, 1 expected failure in about 2 minutes on CPU
```

The tests build a small synthetic dataset and need no downloads. Tests that need the real
datasets skip when `data/processed/<name>.h5` is missing.

A quick end-to-end check of every method on the synthetic dataset (CPU only):

```bash
python -m src.datasets --write-synthetic
python -m src.run_sweep --sweep configs/sweeps/S0_smoke.yaml --device cpu --workers 2
```

This ran here on CPU with 2 workers: 39 cells, all ok, 519 s. It writes under `results/smoke/`,
`models/` and `data/processed/`, all ignored by git.

The datasets are built or downloaded first, see [`data/README.md`](data/README.md): the PIV data
must be downloaded from its DOI, the other two are generated by the solvers in `data/` (3.4 h and
2.6 h recorded wall time for the two cylinder wakes, about 45 min for Kolmogorov flow). The full
sweeps then run in this order, each one skipping finished cells. They need a CUDA GPU; the GPU time
recorded for training and inference is 37.8 hours, plus CPU time for the linear methods, the
solvers and the evaluation.

```bash
python -m src.run_sweep --sweep configs/sweeps/S1_linear.yaml          --device cpu  --workers 3
python -m src.run_sweep --sweep configs/sweeps/S2_sd.yaml              --device cpu  --workers 3
python -m src.run_sweep --sweep configs/sweeps/S4_diffusion_train.yaml --device cuda --workers 1
python -m src.run_sweep --sweep configs/sweeps/S3_operators_train.yaml --device cuda --workers 1
python -m src.run_sweep --sweep configs/sweeps/S3_operators_eval.yaml  --device cuda --workers 1
python -m src.run_sweep --sweep configs/sweeps/S5_diffusion_eval.yaml  --device cuda --workers 1
python -m src.run_sweep --sweep configs/sweeps/S6_ablations.yaml       --device cuda --workers 1
python -m src.run_sweep --sweep configs/sweeps/S7_zeta_vs_p.yaml       --device cuda --workers 1
python -m src.run_sweep --sweep configs/sweeps/S8_zeta_phys.yaml       --device cuda --workers 1
python -m scripts.score_weights --write
python -m src.collect_results
python -m src.collect_results --subset test_diff --out results/results_test_diff.csv
python -m scripts.budget_report        # GPU ledger
```

None of the sweep commands was rerun for this repository. Their outputs are the shipped
`results/results.csv` and `results/results_test_diff.csv`.

### Reproducing the figures

`python -m scripts.tables.t1_datasets` (and `t2` to `t5`) and `python -m scripts.figures.figNN_<name>`
write the tables to `results/tables/` and the figures to `figures/`. Run from the repository root with `SFR_PROCESSED_DIR` pointing at the processed
datasets (see `data/README.md`). With those datasets present, tables T1 to T5 and figures F01 to F03,
F06 to F08, F09 (CRPS against sensor count), F11 and F12 were regenerated from the shipped result files. The tables reproduce the
shipped ones exactly, except that the cross-check sentence in T2 ("largest difference") now compares
the matched table with itself instead of with per-snapshot records. The regenerated figures
carry the same numbers; their layout differs by a few pixels because of the newer matplotlib, so the
shipped PNGs are the original renders, except `F07_noise_robustness_p128.png`, which was stale and
is the regenerated one. Without the datasets only T3 runs.

F04 (galleries), F05 (energy spectra), F10 (uncertainty maps) and F09 (reliability diagrams) need
the per-run arrays in `results/runs/<id>/`, which are not shipped, so they cannot be regenerated from
this repository; the shipped PNGs of these come from the original runs. Rerunning the sweeps
recreates the arrays.

## Layout

| Folder | Contents |
|---|---|
| `src/` | the methods (linear, decoders, operators, diffusion), sensors, metrics, physics, sweep runner and results collector |
| `configs/` | method defaults, dataset settings and the sweep definitions S0 to S8 |
| `data/` | the two solvers, dataset generation and preprocessing scripts, [`data/README.md`](data/README.md), dataset sidecar files |
| `scripts/` | figure scripts (`figures/`), table scripts (`tables/`), validation and budget scripts |
| `tests/` | unit and integration tests |
| `results/` | `results.csv` (all runs), `results_test_diff.csv` (matched snapshots), verification and selection JSONs, per-model training records, tables |
| `figures/` | the figures as PNG |
| `docs/` | [`results.md`](docs/results.md) with the full tables, and the two solver notes |

## Tools and data

Tested with Python 3.12, PyTorch 2.6.0 (CUDA 12.4 build), NumPy 2.5, SciPy 1.18, pandas 3.1,
h5py 3.16, matplotlib 3.11, scikit-learn 1.10 and pytest 9.2. `requirements.txt` gives lower
bounds only. The cylinder and Kolmogorov datasets come from solvers in `data/solvers/`
(a fractional-step immersed-boundary solver and a pseudo-spectral solver).

The PIV data are the turbulent separation bubble measurements of J. Weiss (2019), TU Berlin
DepositOnce, DOI 10.14279/depositonce-8447, licensed CC BY 4.0. The data are not included here.
Figures and error metrics derived from them are, under the same licence.

## License

Code: MIT, see `LICENSE`. The PIV data and the material derived from it (the PIV panels of
`figures/` and the PIV rows of `results/`) remain under CC BY 4.0 with the attribution above.
