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
