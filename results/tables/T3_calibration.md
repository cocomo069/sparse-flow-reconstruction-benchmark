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
