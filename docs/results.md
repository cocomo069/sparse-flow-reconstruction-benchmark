# Results

All numbers on this page are read from the files in `results/`. The two tables of
per-cell results are `results/results.csv` (every run, scored on each run's own test
snapshots) and `results/results_test_diff.csv` (every run re-scored on one matched set of
snapshots: the first 32 snapshots of the diffusion evaluation split on the PIV and Kolmogorov
datasets and the first 16 on the Re 100 cylinder wake; the Re 200 wake has no diffusion run and
is not in this file). Errors are relative L2 errors of the velocity fluctuation field, lower is
better. The baseline cell is QR-pivot sensor placement, 1 % Gaussian sensor noise, static sensors,
no dropout, the full training set and raw (not Leray-projected) output.

The tables below are written by the scripts in `scripts/tables/` into `results/tables/`.

## 1. Error at 32 sensors, matched snapshots

Source: `results/results_test_diff.csv`, baseline cell, p = 32. The shallow decoder, the deep
ensemble and the specialist FNO were run on a subset of the sweeps; the specialist FNO exists
for the Kolmogorov flow only.

| Method | Cylinder wake Re 100 | Kolmogorov flow | PIV separation bubble |
|---|---:|---:|---:|
| Mean field (control) | 1.0000 | 1.0000 | 1.0000 |
| Voronoi fill (control) | 1.4236 | 0.4810 | 1.0389 |
| Gappy POD | 0.0052 | 0.2508 | 0.8467 |
| Bayesian linear | 0.0040 | 0.2286 | 0.7935 |
| Shallow decoder | 0.0024 | 0.3479 | 0.8126 |
| Shallow decoder, deep ensemble | 0.0014 | 0.2982 | 0.8014 |
| DeepONet (generalist) | 0.1090 | 0.4089 | 0.8359 |
| FNO (generalist) | 0.0394 | 0.2513 | 0.7811 |
| FNO (specialist) | n/a | 0.2426 | n/a |
| Diffusion (soft DPS) | 0.1588 | 0.1693 | 0.9040 |

Reading the table:

- On the cylinder wake (low rank), the shallow decoder and its deep ensemble are best by a wide
  margin. Diffusion is 62 to 119 times worse than the best other method over p = 2 to 128 (112 times
  at p = 32).
- On Kolmogorov flow, diffusion is best from p = 32 up: 0.1693 against 0.2286 for Bayesian linear
  at p = 32 (26 % lower), 0.0808 against 0.1581 at p = 64 (49 % lower) and 0.0709 against 0.0988 at
  p = 128 (28 % lower). At p = 16 it is still behind (0.3735 against 0.2738 for Bayesian linear),
  so the crossover lies between 16 and 32 sensors. At p = 2 it is worse than the mean field (1.153).
- On the PIV data every method lies between 0.78 and 0.90 at p = 32. FNO is lowest (0.7811 with a
  95 % interval of 0.024 over snapshots) and Bayesian linear is next (0.7935, interval 0.024), so
  the two are not separable on 32 snapshots.
- Diffusion has the highest error of the seven methods at 8 sensors or fewer on all three
  datasets (the Voronoi control is worse on PIV at p = 8).

## 2. All sensor counts

| Dataset | Method | Family | p = 8 | p = 32 | p = 128 |
|---|---|---|---|---|---|
| PIV separation bubble | Mean field | control | 1.000 | 1.000 | 1.000 |
| PIV separation bubble | Voronoi fill | control | 1.245 | 1.039 | 0.814 |
| PIV separation bubble | Gappy POD (ridge, GCV) | linear | 0.930 | 0.847 | 0.724 |
| PIV separation bubble | Bayesian linear | linear | 0.905 | 0.794 | 0.677 |
| PIV separation bubble | Shallow decoder | decoder | 0.912 | 0.813 | 0.750 |
| PIV separation bubble | Shallow decoder (deep ensemble) | decoder | 0.903 | 0.801 | 0.736 |
| PIV separation bubble | DeepONet (generalist) | operator | 0.908 | 0.836 | 0.815 |
| PIV separation bubble | FNO (generalist) | operator | 0.899 | 0.781 | 0.658 |
| PIV separation bubble | Diffusion (soft DPS) | diffusion | 1.036 | 0.904 | 0.668 |
| Kolmogorov flow (viscosity 0.01) | Mean field | control | 1.000 | 1.000 | 1.000 |
| Kolmogorov flow (viscosity 0.01) | Voronoi fill | control | 0.764 | 0.481 | 0.236 |
| Kolmogorov flow (viscosity 0.01) | Gappy POD (ridge, GCV) | linear | 0.324 | 0.251 | 0.114 |
| Kolmogorov flow (viscosity 0.01) | Bayesian linear | linear | 0.328 | 0.229 | 0.099 |
| Kolmogorov flow (viscosity 0.01) | Shallow decoder | decoder | 0.383 | 0.348 | 0.331 |
| Kolmogorov flow (viscosity 0.01) | Shallow decoder (deep ensemble) | decoder | 0.360 | 0.298 | 0.283 |
| Kolmogorov flow (viscosity 0.01) | DeepONet (generalist) | operator | 0.435 | 0.409 | 0.409 |
| Kolmogorov flow (viscosity 0.01) | FNO (generalist) | operator | 0.312 | 0.251 | 0.191 |
| Kolmogorov flow (viscosity 0.01) | FNO (specialist) | operator | 0.352 | 0.243 | n/a |
| Kolmogorov flow (viscosity 0.01) | Diffusion (soft DPS) | diffusion | 0.552 | 0.169 | 0.071 |
| Cylinder wake at Re = 100 | Mean field | control | 1.000 | 1.000 | 1.000 |
| Cylinder wake at Re = 100 | Voronoi fill | control | 1.700 | 1.424 | 1.158 |
| Cylinder wake at Re = 100 | Gappy POD (ridge, GCV) | linear | 0.022 | 0.0052 | 0.0037 |
| Cylinder wake at Re = 100 | Bayesian linear | linear | 0.011 | 0.0040 | 0.0024 |
| Cylinder wake at Re = 100 | Shallow decoder | decoder | 0.0032 | 0.0024 | 0.0021 |
| Cylinder wake at Re = 100 | Shallow decoder (deep ensemble) | decoder | 0.0024 | 0.0014 | 0.0010 |
| Cylinder wake at Re = 100 | DeepONet (generalist) | operator | 0.131 | 0.109 | 0.111 |
| Cylinder wake at Re = 100 | FNO (generalist) | operator | 0.049 | 0.039 | 0.061 |
| Cylinder wake at Re = 100 | Diffusion (soft DPS) | diffusion | 0.240 | 0.159 | 0.122 |
| Cylinder wake at Re = 200 | Mean field | control | 1.000 | 1.000 | 1.000 |
| Cylinder wake at Re = 200 | Voronoi fill | control | 1.669 | 1.514 | 1.429 |
| Cylinder wake at Re = 200 | Gappy POD (ridge, GCV) | linear | 0.039 | 0.012 | 0.0035 |
| Cylinder wake at Re = 200 | Bayesian linear | linear | 0.017 | 0.0055 | 0.0027 |
| Cylinder wake at Re = 200 | Shallow decoder | decoder | 0.0040 | 0.0032 | 0.0028 |

*Table T2. Master results: relative L2 error of the velocity fluctuation field at three sensor budgets (QR-pivot placement, 1% Gaussian sensor noise, static sensors, raw (unprojected) output; no dropout, full training set). Every method is re-scored on the same snapshots: the first 32 test snapshots used for diffusion on the PIV bubble and the Kolmogorov flow and the first 16 on the cylinder wake at Re = 100. The wake at Re = 200 has no diffusion run, so its rows are each method's mean over the full test split of 540 snapshots. n/a marks a cell that has not been run, never a zero or an interpolated value. Diffusion is the soft-DPS sampler with 50 reverse steps, 8 posterior samples, sampler seed 0 and the guidance scale chosen on the validation split; its entry is the error of the ensemble mean. Each entry is a single training run, so no spread is shown.*

Guidance scale used for diffusion: PIV separation bubble 10, Kolmogorov flow (viscosity 0.01) 30, cylinder wake at Re = 100 100. Sampler-seed spread of the diffusion error at p = 32 (ensemble mean, three independent samplers): PIV separation bubble 0.904 (seed 0), 0.893 (seed 1), 0.891 (seed 2); Kolmogorov flow (viscosity 0.01) 0.169 (seed 0), 0.170 (seed 1), 0.166 (seed 2). The mean-field control has error 1 by construction. The shallow decoder, the deep ensemble and the specialist FNO were run at a subset of the three budgets. Every cell was checked against an independent recomputation from the per-snapshot record (largest difference 4.5e-10).

## 3. Datasets

| Dataset | Role | Source | Grid | Reynolds number | Snapshots (train/val/test) | Sampling | Key verification |
|---|---|---|---|---|---|---|---|
| PIV separation bubble | Experimental centre of gravity: noisy, filtered, not divergence-free | Weiss (2019), TU Berlin DepositOnce DOI 10.14279/depositonce-8447, CC BY 4.0 | 44 x 128 (bounded (no periodicity)) | Re_theta = 5000 (momentum-thickness, provider quoted) | 3580 total; train 2506 / val 358 / test 616 | dt = 0.001111 s | POD cross-check against an independent pipeline: 4.0e-10 max rel. eigenvalue diff |
| Cylinder wake at Re = 100 | Low-rank, near-limit-cycle control case (primary Reynolds number) | our solver | 64 x 192 (bounded (no periodicity)) | Re = 100.0 | 3200 total; train 2240 / val 320 / test 540 | dt = 0.2 D/U_inf | Strouhal number 0.174; 8 of 8 solver checks pass; field divergence 7.1e-15 |
| Cylinder wake at Re = 200 | Low-rank control case, secondary Reynolds number (robustness row) | our solver | 64 x 192 (bounded (no periodicity)) | Re = 200.0 | 3200 total; train 2240 / val 320 / test 540 | dt = 0.2 D/U_inf | Strouhal number 0.206; 4 of 5 solver checks pass (fails: strouhal); field divergence 7.5e-15 |
| Kolmogorov flow (viscosity 0.01) | Chaotic, divergence-free-by-construction control case | our solver | 64 x 64 (periodic x, periodic y) | nu = 0.01: Re = 100 (naive), 12.5 (Chandler-Kerswell) | 4000 total; train 2800 / val 400 / test 700 | dt = 0.028 nd | Laminar analytic check 9.3e-15; solver-grid divergence 2.3e-15 |

*Table T1. Dataset specifications and provenance. Grid is the benchmark resolution used by every reconstruction method, not the solver's internal simulation grid where the two differ (the Kolmogorov flow is simulated at 128 x 128 and spectrally truncated to the 64 x 64 benchmark grid; the cylinder wakes are simulated on a finer grid than the benchmark grid). Reynolds numbers and viscosity are read from each dataset's own metadata.*

The Kolmogorov flow was run at the largest viscosity that is both chaotic and well resolved at 128 x 128; Re = 1/nu is the naive Reynolds number and the Chandler-Kerswell value uses the forcing wavenumber of the flow. The cylinder verification column lists the solver checks recorded for each wake, including any that fail.

## 4. Calibration of the predictive distributions

| Dataset | Method | p | CRPS | PICP 50% | PICP 80% | PICP 95% | Miscal. area | Snapshots |
|---|---|---|---|---|---|---|---|---|
| PIV separation bubble | Diffusion (DPS) | 8 | 0.9572 | 0.584 | 0.842 | 0.945 | 0.050 | 32 |
| PIV separation bubble | Diffusion (DPS) | 32 | 0.8402 | 0.620 | 0.868 | 0.957 | 0.074 | 32 |
| PIV separation bubble | Diffusion (DPS) | 128 | 0.5985 | 0.474 | 0.744 | 0.890 | 0.027 | 32 |
| PIV separation bubble | Deep ensemble | 8 | 1.0308 | 0.055 | 0.104 | 0.158 | 0.394 | 32 |
| PIV separation bubble | Deep ensemble | 32 | 0.8900 | 0.087 | 0.165 | 0.247 | 0.362 | 32 |
| PIV separation bubble | Deep ensemble | 128 | 0.8067 | 0.100 | 0.191 | 0.287 | 0.348 | 32 |
| PIV separation bubble | Bayesian linear | 8 | 0.7805 | 0.450 | 0.746 | 0.916 | 0.036 | 32 |
| PIV separation bubble | Bayesian linear | 32 | 0.6926 | 0.420 | 0.707 | 0.885 | 0.063 | 32 |
| PIV separation bubble | Bayesian linear | 128 | 0.6096 | 0.337 | 0.589 | 0.781 | 0.130 | 32 |
| Kolmogorov flow (viscosity 0.01) | Diffusion (DPS) | 8 | 0.5467 | 0.672 | 0.910 | 0.978 | 0.112 | 32 |
| Kolmogorov flow (viscosity 0.01) | Diffusion (DPS) | 32 | 0.1408 | 0.576 | 0.830 | 0.935 | 0.044 | 32 |
| Kolmogorov flow (viscosity 0.01) | Diffusion (DPS) | 128 | 0.0364 | 0.644 | 0.871 | 0.953 | 0.087 | 32 |
| Kolmogorov flow (viscosity 0.01) | Deep ensemble | 8 | 0.3602 | 0.201 | 0.362 | 0.524 | 0.255 | 32 |
| Kolmogorov flow (viscosity 0.01) | Deep ensemble | 32 | 0.2771 | 0.304 | 0.530 | 0.717 | 0.160 | 32 |
| Kolmogorov flow (viscosity 0.01) | Deep ensemble | 128 | 0.2648 | 0.311 | 0.544 | 0.728 | 0.154 | 32 |
| Kolmogorov flow (viscosity 0.01) | Bayesian linear | 8 | 0.2889 | 0.383 | 0.658 | 0.842 | 0.090 | 32 |
| Kolmogorov flow (viscosity 0.01) | Bayesian linear | 32 | 0.2096 | 0.235 | 0.428 | 0.608 | 0.222 | 32 |
| Kolmogorov flow (viscosity 0.01) | Bayesian linear | 128 | 0.1040 | 0.092 | 0.173 | 0.261 | 0.359 | 32 |
| Cylinder wake at Re = 100 | Diffusion (DPS) | 8 | 0.0165 | 0.758 | 0.976 | 0.998 | 0.151 | 16 |
| Cylinder wake at Re = 100 | Diffusion (DPS) | 32 | 7.77e-03 | 0.754 | 0.966 | 0.995 | 0.152 | 16 |
| Cylinder wake at Re = 100 | Diffusion (DPS) | 128 | 4.89e-03 | 0.656 | 0.915 | 0.983 | 0.098 | 16 |
| Cylinder wake at Re = 100 | Deep ensemble | 8 | 2.32e-04 | 0.648 | 0.852 | 0.933 | 0.092 | 16 |
| Cylinder wake at Re = 100 | Deep ensemble | 32 | 1.42e-04 | 0.746 | 0.935 | 0.986 | 0.165 | 16 |
| Cylinder wake at Re = 100 | Deep ensemble | 128 | 1.15e-04 | 0.844 | 0.974 | 0.996 | 0.206 | 16 |
| Cylinder wake at Re = 100 | Bayesian linear | 8 | 8.54e-04 | 0.518 | 0.809 | 0.959 | 0.006 | 16 |
| Cylinder wake at Re = 100 | Bayesian linear | 32 | 3.20e-04 | 0.414 | 0.725 | 0.930 | 0.006 | 16 |
| Cylinder wake at Re = 100 | Bayesian linear | 128 | 1.83e-04 | 0.573 | 0.857 | 0.967 | 0.003 | 16 |
| Cylinder wake at Re = 200 | Bayesian linear | 8 | 1.59e-03 | 0.502 | 0.804 | 0.951 | 0.002 | 540 |
| Cylinder wake at Re = 200 | Bayesian linear | 32 | 4.97e-04 | 0.505 | 0.802 | 0.948 | 0.003 | 540 |
| Cylinder wake at Re = 200 | Bayesian linear | 128 | 2.46e-04 | 0.503 | 0.800 | 0.946 | 0.001 | 540 |

*Table T3. Calibration of the predictive distributions at three sensor budgets, QR placement, 1% Gaussian sensor noise, raw output. CRPS is in the velocity units of each dataset (lower is better). PICP is the fraction of truth pixels inside the central Gaussian-fit interval of nominal probability 50, 80 and 95% (nominal value is perfect calibration; below it means over-confident). Miscal. area is the area between the reliability curve and the diagonal (0 is perfect). n/a marks a cell that has not been run yet.*

CRPS and PICP are averaged over the same snapshots for every method of a dataset: the diffusion evaluation snapshots (32 on the PIV bubble and Kolmogorov flow, 16 on the Re = 100 cylinder wake; the Re = 200 wake has no diffusion run, so its Bayesian rows use the full test split of 540 snapshots). The Snapshots column gives the count. Miscal. area is the stored value, computed from a reliability curve pooled over each method's own evaluation snapshots (diffusion: the same prefix; Bayesian linear and deep ensemble: the full test split), so it is not matched to the other columns. Intervals are Gaussian fits: mean plus or minus a Gaussian quantile times the standard deviation of the members (diffusion: 8 samples, deep ensemble: 10 members) or the analytic posterior standard deviation (Bayesian linear). The ensemble CRPS uses the energy form with a pair term normalised by twice the squared ensemble size, which is slightly optimistic for a finite ensemble; the Bayesian CRPS is the exact Gaussian closed form, so CRPS differences of a few percent between an ensemble and the posterior should not be read as a ranking. CRPS is not comparable between datasets (different velocity units). Diffusion rows use soft DPS at 50 reverse steps with the guidance scale chosen on the validation split, and the default sample seed; the deep ensemble exists only for the cells listed. Deterministic methods are not in this table: they have no predictive distribution and their CRPS reduces to the mean absolute error.

The diffusion 95 % intervals cover between 89.0 % and 99.8 % of the truth in the nine cells
shown (PIV 94.5, 95.7 and 89.0 %; Kolmogorov 97.8, 93.5 and 95.3 %; cylinder wake 99.8, 99.5 and
98.3 %). Bayesian linear estimation is over-confident on Kolmogorov flow at large sensor counts
(26.1 % coverage of its 95 % interval at p = 128) and the deep ensemble is far too narrow on the
PIV data (15.8 to 28.7 %).

## 5. Physics

| Dataset | Check | Measured | Reference / threshold | Verdict |
|---|---|---|---|---|
| PIV separation bubble | truth is not divergence-free (expected) | 0.549 | n/a (informational: planar PIV of a three-dimensional flow) | as expected |
| PIV separation bubble | POD cross-check vs. independent pipeline | 4.00e-10 max rel. eigenvalue diff | < 1e-6 | pass |
| PIV separation bubble | breathing mode recovered (about 1.2 Hz literature) | modes [1, 6] | at least one mode in 0.5-3.0 Hz | pass |
| PIV separation bubble | shear-layer shedding recovered (39-58 Hz literature) | modes [7, 8], mean 57.6 Hz | at least one mode in 30-70 Hz | pass |
| Kolmogorov flow (viscosity 0.01) | laminar analytic solution (nonlinear term off) | 9.33e-15 max abs error | < 1e-08 | pass |
| Kolmogorov flow (viscosity 0.01) | divergence, solver grid | 4.33e-15 mean over 5 snapshots | < 1e-13 | pass |
| Kolmogorov flow (viscosity 0.01) | forcing/dissipation energy balance | 0.0033 relative imbalance | < 1e-02 | pass |
| Kolmogorov flow (viscosity 0.01) | spectral resolution at dealiasing cutoff | 9.9 decades of energy drop | 4 to 5 decades required | pass |
| Kolmogorov flow (viscosity 0.01) | chaos: growth of a 1e-8 perturbation | 0.357 final relative separation | > 0.1 | pass |

*Table T4a. Dataset-level physics verification, read from the recorded validation results of each dataset.*

Verdicts are computed from the recorded value and threshold of each check. Every check with a threshold passes. The PIV truth is expected to carry divergence (planar PIV cannot see the out-of-plane strain), so that row is informational.

| Dataset | Method | Divergence (raw -> Leray) | Spectrum error (raw -> Leray) | Relative L2 (raw -> Leray) |
|---|---|---|---|---|
| PIV separation bubble | Mean field | 0 -> 0 | 1 -> 1 | 1.000 -> 1.000 |
| PIV separation bubble | Voronoi fill | 0.698 -> 0.196 | 0.496 -> 0.556 | 1.039 -> 1.010 |
| PIV separation bubble | Gappy POD | 0.485 -> 0.0497 | 0.713 -> 0.755 | 0.847 -> 0.903 |
| PIV separation bubble | Bayesian linear | 0.471 -> 0.0532 | 0.559 -> 0.662 | 0.794 -> 0.857 |
| PIV separation bubble | Shallow decoder | 0.508 -> 0.105 | 0.589 -> 0.691 | 0.813 -> 0.880 |
| PIV separation bubble | Deep ensemble | 0.482 -> 0.0619 | 0.586 -> 0.701 | 0.801 -> 0.868 |
| PIV separation bubble | DeepONet | 0.503 -> 0.0142 | 0.668 -> 0.805 | 0.836 -> 0.909 |
| PIV separation bubble | FNO | 0.465 -> 0.0469 | 0.574 -> 0.683 | 0.781 -> 0.841 |
| PIV separation bubble | Diffusion (DPS) | 0.517 -> 0.0821 | 0.597 -> 0.557 | 0.904 -> 0.915 |
| Kolmogorov flow (viscosity 0.01) | Mean field | 0 -> 0 | 1 -> 1 | 1.000 -> 1.000 |
| Kolmogorov flow (viscosity 0.01) | Voronoi fill | 0.592 -> 9.15e-16 | 0.257 -> 0.22 | 0.481 -> 0.399 |
| Kolmogorov flow (viscosity 0.01) | Gappy POD | 5.91e-07 -> 2.71e-15 | 0.0858 -> 0.0858 | 0.251 -> 0.251 |
| Kolmogorov flow (viscosity 0.01) | Bayesian linear | 5.58e-07 -> 2.55e-15 | 0.0591 -> 0.0591 | 0.229 -> 0.229 |
| Kolmogorov flow (viscosity 0.01) | Shallow decoder | 0.55 -> 2.04e-15 | 0.228 -> 0.227 | 0.348 -> 0.345 |
| Kolmogorov flow (viscosity 0.01) | Deep ensemble | 0.288 -> 2.71e-15 | 0.202 -> 0.202 | 0.298 -> 0.298 |
| Kolmogorov flow (viscosity 0.01) | DeepONet | 0.203 -> 2.86e-15 | 0.353 -> 0.354 | 0.409 -> 0.408 |
| Kolmogorov flow (viscosity 0.01) | FNO | 0.244 -> 2.96e-15 | 0.145 -> 0.146 | 0.251 -> 0.248 |
| Kolmogorov flow (viscosity 0.01) | Diffusion (DPS) | 0.49 -> 2.05e-15 | 0.0773 -> 0.0759 | 0.169 -> 0.163 |
| Cylinder wake at Re = 100 | Mean field | 0 -> 0 | 1 -> 1 | 1.000 -> 1.000 |
| Cylinder wake at Re = 100 | Voronoi fill | 0.466 -> 0.178 | 0.444 -> 0.329 | 1.424 -> 0.865 |
| Cylinder wake at Re = 100 | Gappy POD | 0.00294 -> 0.00329 | 0.00428 -> 0.00428 | 0.0052 -> 0.0053 |
| Cylinder wake at Re = 100 | Bayesian linear | 0.00288 -> 0.00325 | 0.00336 -> 0.00337 | 0.0040 -> 0.0041 |
| Cylinder wake at Re = 100 | Shallow decoder | 0.00959 -> 0.00466 | 0.000788 -> 0.000768 | 0.0024 -> 0.0022 |
| Cylinder wake at Re = 100 | Deep ensemble | 0.00412 -> 0.00342 | 0.000413 -> 0.000416 | 0.0014 -> 0.0014 |
| Cylinder wake at Re = 100 | DeepONet | 0.148 -> 0.0244 | 0.0296 -> 0.0308 | 0.109 -> 0.102 |
| Cylinder wake at Re = 100 | FNO | 0.113 -> 0.0238 | 0.0152 -> 0.0151 | 0.039 -> 0.033 |
| Cylinder wake at Re = 100 | Diffusion (DPS) | 0.52 -> 0.23 | 0.0792 -> 0.0485 | 0.159 -> 0.117 |
| Cylinder wake at Re = 200 | Mean field | 0 -> 0 | 1 -> 1 | 1.000 -> 1.000 |
| Cylinder wake at Re = 200 | Voronoi fill | 0.493 -> 0.198 | 0.391 -> 0.356 | 1.514 -> 1.011 |
| Cylinder wake at Re = 200 | Gappy POD | 0.00645 -> 0.00706 | 0.00393 -> 0.00396 | 0.012 -> 0.012 |
| Cylinder wake at Re = 200 | Bayesian linear | 0.00597 -> 0.00671 | 0.00292 -> 0.00293 | 0.0055 -> 0.0056 |
| Cylinder wake at Re = 200 | Shallow decoder | 0.0112 -> 0.00756 | 0.000808 -> 0.000812 | 0.0032 -> 0.0029 |

*Table T4b. Per-method reconstruction physics at p = 32 sensors (QR-pivot placement, 1% Gaussian sensor noise, static sensors, full training set), raw output against output after Leray projection onto divergence-free fields. Every entry is one run of the baseline cell re-averaged over the snapshots used for diffusion (the first 32 test snapshots on the PIV bubble and the Kolmogorov flow, the first 16 on the cylinder wake at Re = 100, each method's full test split at Re = 200); the numbers are identical to Figure 6. Divergence is normalised; spectrum error is the stored spectrum-error metric.*

Divergence of the truth on the same snapshots: PIV separation bubble 0.568, Kolmogorov flow (viscosity 0.01) 6.31e-07, cylinder wake at Re = 100 0.00288, cylinder wake at Re = 200 0.00601. Methods whose relative L2 error rose under projection: PIV separation bubble: Gappy POD, Bayesian linear, Shallow decoder, Deep ensemble, DeepONet, FNO, Diffusion (DPS); Kolmogorov flow (viscosity 0.01): none; cylinder wake at Re = 100: Gappy POD, Bayesian linear; cylinder wake at Re = 200: Gappy POD, Bayesian linear. Projection is an orthogonal projection onto the divergence-free subspace, so it can only help an estimate whose truth is divergence-free; on the PIV bubble the truth is not, and the error of most methods rises.

Projection onto divergence-free fields (Leray) raises the error of every method except the two
controls on the PIV data (gappy POD 0.847 to 0.903), because the measured planar field is not
divergence-free (normalised divergence 0.549). On Kolmogorov flow, whose truth is divergence-free
to machine precision, projection is neutral or slightly helpful (diffusion 0.169 to 0.163). On the
cylinder wake it helps the shallow decoder, the deep ensemble, DeepONet, FNO and diffusion and
slightly raises the error of gappy POD and Bayesian linear (0.0052 to 0.0053 and 0.0040 to 0.0041).

## 6. Compute

| Dataset | Method | Parameters | Training time (s) | Training device | Inference (s per snapshot) | Inference device |
|---|---|---|---|---|---|---|
| PIV separation bubble | Mean field | 0 | < 0.01 | CPU | 9e-08 | CPU |
| PIV separation bubble | Voronoi fill | 0 | < 0.01 | CPU | 0.011 | CPU |
| PIV separation bubble | Gappy POD | 0 | 0.4 | CPU | 0.00069 | CPU |
| PIV separation bubble | Bayesian linear | 0 | 3.2 | CPU | 0.00099 | CPU |
| PIV separation bubble | Shallow decoder | 1,469,760 | 104 | CPU | 6.7e-05 | CPU |
| PIV separation bubble | Deep ensemble | 14,697,600 | 2,034 | CPU | 0.002 | CPU |
| PIV separation bubble | DeepONet | 190,338 | 613 | GPU | 0.00053 | CPU |
| PIV separation bubble | FNO | 3,154,658 | 2,267 | GPU | 0.082 | CPU |
| PIV separation bubble | Diffusion (DPS) | 3,952,258 | n/a | n/a | 9.13 | GPU |
| Kolmogorov flow (viscosity 0.01) | Mean field | 0 | < 0.01 | CPU | 5.7e-08 | CPU |
| Kolmogorov flow (viscosity 0.01) | Voronoi fill | 0 | < 0.01 | CPU | 0.0077 | CPU |
| Kolmogorov flow (viscosity 0.01) | Gappy POD | 0 | 0.3 | CPU | 0.00044 | CPU |
| Kolmogorov flow (viscosity 0.01) | Bayesian linear | 0 | 0.9 | CPU | 0.00031 | CPU |
| Kolmogorov flow (viscosity 0.01) | Shallow decoder | 1,073,472 | 135 | CPU | 6.4e-05 | CPU |
| Kolmogorov flow (viscosity 0.01) | Deep ensemble | 10,734,720 | 3,468 | CPU | 0.0031 | CPU |
| Kolmogorov flow (viscosity 0.01) | DeepONet | 190,338 | 852 | GPU | 0.00018 | GPU |
| Kolmogorov flow (viscosity 0.01) | FNO | 2,106,082 | 879 | GPU | 0.026 | CPU |
| Kolmogorov flow (viscosity 0.01) | Diffusion (DPS) | 3,952,258 | 7,862 | GPU | 15.92 | GPU |
| Cylinder wake at Re = 100 | Mean field | 0 | < 0.01 | CPU | 5.2e-08 | CPU |
| Cylinder wake at Re = 100 | Voronoi fill | 0 | < 0.01 | CPU | 0.013 | CPU |
| Cylinder wake at Re = 100 | Gappy POD | 0 | 0.3 | CPU | 0.00082 | CPU |
| Cylinder wake at Re = 100 | Bayesian linear | 0 | 0.9 | CPU | 0.00054 | CPU |
| Cylinder wake at Re = 100 | Shallow decoder | 3,187,008 | 1,456 | CPU | 0.00012 | CPU |
| Cylinder wake at Re = 100 | Deep ensemble | 31,870,080 | 14,330 | CPU | 0.0051 | CPU |
| Cylinder wake at Re = 100 | DeepONet | 190,338 | 346 | GPU | 0.00084 | CPU |
| Cylinder wake at Re = 100 | FNO | 6,300,386 | 2,950 | GPU | 0.098 | CPU |
| Cylinder wake at Re = 100 | Diffusion (DPS) | 3,952,258 | 13,490 | GPU | 20.37 | GPU |
| Cylinder wake at Re = 200 | Mean field | 0 | < 0.01 | CPU | 1.3e-07 | CPU |
| Cylinder wake at Re = 200 | Voronoi fill | 0 | < 0.01 | CPU | 0.013 | CPU |
| Cylinder wake at Re = 200 | Gappy POD | 0 | 0.2 | CPU | 0.0013 | CPU |
| Cylinder wake at Re = 200 | Bayesian linear | 0 | 0.8 | CPU | 0.0004 | CPU |
| Cylinder wake at Re = 200 | Shallow decoder | 3,187,008 | 1,759 | CPU | 0.00014 | CPU |
| Cylinder wake at Re = 200 | Diffusion (DPS) (no evaluation run yet) | n/a | 5,747 | GPU | n/a | n/a |

*Table T5. Compute cost at the baseline cell (p = 32 sensors, QR placement, 1% Gaussian noise): trainable parameters, wall-clock training time, and inference time per reconstructed snapshot, with the device each ran on. Diffusion inference includes drawing the full 8-member ensemble at 50 reverse steps. n/a marks a quantity with no record.*

Training time is the wall-clock time stored in the training record of the trained model, not the per-evaluation row, which reads zero when a cached model is reused. Linear methods and the controls have no training stage; their entry is the fit time recorded at this cell, and the shared POD basis is cached on disk with its one-off decomposition cost not attributed to any row. Shallow decoders are trained per sensor set, so the figure applies to p = 32 only. Diffusion and operator models are trained once per dataset and reused for every sensor count. The recorded time of a diffusion model that was stopped and resumed covers only the process that wrote the record: the Re = 100 and Re = 200 wake models were resumed twice, and their step logs show segments whose total differs from the recorded figure, so those two diffusion training times should not be quoted as total cost. The PIV diffusion model was resumed three times and has no training record at all, so its training time is n/a rather than reconstructed. The Kolmogorov model ran in a single process, and its record agrees with its step log to 0.1%. Inference and training times were measured on this machine (CPU for linear methods and shallow decoders, a 4 GB GPU for diffusion and operators) while the CPU and GPU job queues were running concurrently, so absolute values may include contention and are indicative; the ordering of methods, which spans orders of magnitude, is the reliable content. Parameter counts are those of the trained network; the diffusion count is the denoiser U-Net and is the same for every dataset. Rows marked as having no evaluation run yet show training cost only.

Total recorded GPU time is 37.8 hours: 21.8 hours of training (the per-model records in
`results/trainings/`) plus 16.0 hours of GPU inference (the inference time per snapshot times the
number of snapshots in `results/results.csv`, raw rows only). Diffusion sampling accounts for
15.1 of the 16.0 inference hours. The per-step costs in `configs/methods/diffusion.yaml` were
measured with `scripts/bench_gpu.py` on a 4 GB Quadro P2000 laptop GPU, which the code comments
name as the card the sweeps ran on. The result files themselves record only `cpu` or `cuda`, not
the GPU model or the library versions.

## 7. Diffusion guidance scale and weights

The guidance scale of the diffusion sampler is chosen per dataset on the validation split at
p = 32 (criterion: smallest relative L2 error of the ensemble mean, 8 validation snapshots,
raw output). `results/zeta_selection.json`.

| Dataset | Selected guidance scale | Error at selected scale | Error at scale 1 | Ratio | Scales tried | Minimum interior |
|---|---:|---:|---:|---:|---|---|
| cyl_re100 | 100 | 0.1657 | 0.6348 | 3.83 | 0.03 to 1000 (10) | yes |
| kolm_re40 | 30 | 0.1269 | 0.8157 | 6.43 | 0.03 to 3000 (11) | yes |
| piv_tsb | 10 | 0.9608 | 1.3246 | 1.38 | 0.03 to 100 (8) | yes |

A scale of 1 would have understated diffusion by a factor of 3.8 on the cylinder wake and 6.4 on
Kolmogorov flow; on the PIV data the factor is 1.4 and the error stays above 0.96 for every scale
tried. The scale is selected on validation data only. `results/diffusion_weight_choice.json`
records the choice between raw and exponential-moving-average weights, also made on validation:

| Dataset | Training step | Validation error, raw weights | Validation error, EMA weights | Used |
|---|---:|---:|---:|---|
| piv_tsb | 10000 | 0.3013 | 0.3005 | ema |
| kolm_re40 | 2000 | 0.01911 | 0.07617 | model |
| cyl_re100 | 23000 | 0.0005375 | 0.0005082 | ema |
| cyl_re200 | 24000 | 0.0004428 | 0.0003953 | ema |

## 8. Solver verification

Cylinder wake (`results/verification_cyl_re100.json`, `results/verification_cyl_re200.json`,
`results/solver_taylor_green.json`, details in `docs/solver_cylinder_notes.md`):

| Check | Re 100 | Re 200 | Window or reference |
|---|---:|---:|---|
| Taylor-Green convergence order (fitted, periodic / slip box) | 1.996 / 1.995 | same solver | 2 |
| Strouhal number | 0.17448 | 0.20557 | Re 100 window 0.158 to 0.175, literature 0.164 to 0.166; Re 200 window 0.185 to 0.205, literature 0.196 |
| Strouhal check | pass | fail (0.27 % above the window) | |
| Mean drag coefficient | 1.3754 | 1.3513 | window 1.28 to 1.45 |
| Lift amplitude | 0.3289 | 0.6616 | Re 100 0.25 to 0.40, Re 200 0.55 to 0.80 |
| Shedding periods in the record | 110 | 130 | |
| Max discrete divergence after projection | 7.1e-15 | 7.5e-15 | < 1e-9 |
| Normalised divergence of the saved fluctuation fields | 0.0029 | 0.0060 | PIV truth: 0.549 |
| Max speed in the penalised body core | 1.0 % of U_inf | 0.93 % of U_inf | |

The shedding frequency is about 5 % above the literature value at both Reynolds numbers. A
domain-width study at Re 100 (`results/blockage_study_re100.json`, dx = 1/16) gives a Strouhal
number of 0.17640, 0.17495 and 0.17482 for blockage 6.25, 3.125 and 1.5625 %. Extrapolating to
zero blockage gives 0.1741, so confinement accounts for about 21 % of the 6.2 % gap to the
literature midpoint (0.1655). Resolution accounts for a further 0.4 % by Richardson extrapolation
(coarse and production grids differ by 1.1 % in St). The remaining 4 % is unexplained; the
Brinkman-penalised boundary is the leading candidate and was not tested. The Strouhal number of
the benchmark's cylinder wakes is therefore a verified solver result, not a reproduction of the
literature value.

Kolmogorov flow (`results/kolmogorov_validation.json`, `docs/solver_kolmogorov_notes.md`): laminar
analytic check 9.3e-15 (threshold 1e-8), solver-grid divergence 4.3e-15, energy balance imbalance
0.33 % (threshold 1 %), 9.9 decades of spectral drop at the dealiasing cutoff (4 required) and a
1e-8 perturbation grows to a relative separation of 0.357 in 100 time units (threshold 0.1).

PIV (`results/piv_physics_validation.json`, `results/tsb_pod_verification.json`): the POD of the
fluctuation field was cross-checked against an independent computation (largest relative
eigenvalue difference 4.0e-10 over 300 modes). The analysis recovers a low-frequency mode (modes 1 and 6, 0.88 and
1.76 Hz, against about 1.2 Hz reported for this flow) and shear-layer shedding modes (modes 7 and 8,
mean 57.6 Hz, against a reported band of 39 to 58 Hz). 27 modes hold 50 % of the fluctuation energy,
714 hold 90 %. The best possible reconstruction from the first r POD modes has a relative error of
0.739 at r = 32 and 0.584 at r = 128 (`projection_error_floor`), which is why all methods sit near 0.8
on this dataset.

## 9. Limits

- Each trained model (shallow decoder, DeepONet, FNO, diffusion) is a single training run with
  one seed per dataset; the intervals in the tables are over test snapshots, not over training
  runs.
- The matched comparison uses 32 snapshots (16 on the Re 100 wake), so differences of a few
  percent between methods, such as FNO and Bayesian linear on PIV, are not resolved.
- The cylinder wake Re 200 dataset has no diffusion model and no matched-snapshot row.
- The PIV truth is a filtered planar measurement of a three-dimensional flow: it is not
  divergence-free and carries measurement noise, so errors on it are measured against the
  provider's processed field, not against the true flow.
- The sampling noise of the diffusion sampler sets its error floor on the low-rank cylinder wake.
- The dataset name `kolm_re40` is historical: the simulated viscosity is 0.01 (see
  `docs/solver_kolmogorov_notes.md`).
