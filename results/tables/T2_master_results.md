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
