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
