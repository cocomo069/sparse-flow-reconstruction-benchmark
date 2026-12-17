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
