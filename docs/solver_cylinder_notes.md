# Cylinder wake dataset: solver, verification and generation notes

Covers `data/solvers/ns2d_projection.py`, `data/generate_cylinder.py`,
`data/verify_cylinder.py` and the cylinder block of `tests/test_solvers.py`. The
numbers come from `results/verification_cyl_re100.json`,
`results/verification_cyl_re200.json` and `results/blockage_study_re100.json`.

---

## 1. What the solver does

2D incompressible Navier-Stokes on a uniform MAC staggered grid, non-dimensionalised
with `D = 1`, `U_inf = 1`, `nu = 1/Re`.

| Item | Choice |
|---|---|
| Grid | MAC staggered: u at x-faces `(ny, nx+1)`, v at y-faces `(ny+1, nx)`, p at centres `(ny, nx)` |
| Domain | x in [-8, 24], y in [-8, 8], dx = dy = 1/32, 1024 x 512 cells, blockage 1/16 = 6.25 % |
| Time | Adams-Bashforth 2 on the whole explicit right-hand side (advection and diffusion), forward Euler on the first step |
| Advection | conservative form, second-order central on the staggered grid, no artificial dissipation |
| Body | Brinkman volume penalisation, sharp `chi` (cell centre inside r < 0.5), `eta = 1e-3`, implicit and diagonal: `u_pen = u_star / (1 + (dt/eta) chi)` |
| Forces | `F = -sum((u_pen - u_star)/dt) dx dy`, `Cd = 2 Fx`, `Cl = 2 Fy` |
| Pressure | all-Neumann, direct solve by `scipy.fft.dctn(type=2, norm='ortho')`, eigenvalues `(2 cos(pi k/N) - 2)/h^2`, zero mode set to zero |
| Inflow | `u = 1`, `v = 0.05 sin(pi t / 5)` for t in [0, 5] only (symmetry breaking) |
| Side walls | free slip, `v = 0` and `du/dy = 0` |
| Outflow | convective, `du/dt + U_c du/dx = 0` with `U_c = 1`, then rescaled so net outflux equals net influx |
| Time step | dt = 0.008 (Re 100 and Re 200) |
| Precision | float64 throughout |

Two choices that differ from the simplest textbook scheme, both deliberate and both measured:

1. **AB2 is applied to advection *and* diffusion**, not advection only. AB2 for
   advection with explicit central diffusion would mean forward Euler on the viscous
   term, which is first order in time and would cap the Taylor-Green convergence test
   at first order. AB2 on the combined
   explicit right-hand side is second order and its real-axis stability limit,
   `dt <= dx^2 / (8 nu) = 0.0122` at Re 100, is comfortably above dt = 0.008.
2. **Rotational incremental pressure correction** rather than plain Chorin: the old
   pressure gradient is carried into the predictor and `p += phi - nu div(u*)`. The
   non-incremental form leaves an O(dt) splitting error at boundaries. In practice
   with the tiny time steps used in the convergence test both forms give the same
   answer to five digits, but the incremental form is the correct one to ship.

A doubly periodic mode (`NS2DPeriodic`, FFT Poisson) exists only for the Taylor-Green
unit test.

---

## 2. Taylor-Green convergence

`u = sin(x) cos(y) e^{-2 nu t}`, `v = -cos(x) sin(y) e^{-2 nu t}` on [0, 2pi]^2,
nu = 0.01, integrated to t = 1 with dt refined in step with dx (dt = 1/200 at 32^2).
L_inf error over both velocity components.

Run in **two** boundary configurations. The periodic one is the standard test. The
second, "slip box", puts the same analytic solution in the *production* configuration:
free-slip top and bottom, Dirichlet u on the left and right faces, all-Neumann DCT
pressure. The Taylor-Green field satisfies every one of those conditions exactly
(`v = 0` and `du/dy = 0` on y = 0, 2pi; `dp/dn = 0` on all four sides), so it is a
genuine test of the production boundary treatment and the production Poisson solve,
not just of the interior scheme.

| N | periodic L_inf | slip box L_inf |
|---|---|---|
| 32 | 6.2596e-05 | 6.2602e-05 |
| 64 | 1.5721e-05 | 1.5730e-05 |
| 128 | 3.9346e-06 | 3.9378e-06 |

| Pair | periodic order | slip box order |
|---|---|---|
| 32 to 64 | **1.9934** | **1.9927** |
| 64 to 128 | **1.9984** | **1.9981** |
| least squares over all three | **1.9959** | **1.9954** |

Acceptance (`L_inf(64^2) < 2e-3`, ratio 32/64 in [3.3, 4.7]): **pass**, with the error
two orders of magnitude below the threshold. The two configurations agree to four
significant figures, which is the strongest single statement that the fractional-step
scheme, the DCT Poisson solve and the boundary conditions are mutually consistent.

### The bug this test caught

The first version of the slip-box test converged at order 1.0 while the periodic test
gave 2.0, and the error was concentrated in the single column of v cells next to the
inflow. Cause: the inflow ghost value for v used linear extrapolation,
`v_ghost = 2 v_boundary - v_0`. That is second-order accurate for the *value* at the
boundary, but the resulting second derivative in the first cell carries an O(1) error
(the ghost error is `-h^2/4 * v''`, divided by `h^2` in the Laplacian), which destroys
global second-order convergence. Replacing it with the quadratic three-point
extrapolation `v_ghost = (8/3) v_b - 2 v_0 + (1/3) v_1`, and setting the corner value
used by the `uv` advective flux to the exact inflow value rather than to an average of
the ghost, restored order 2. This is the single most valuable thing the convergence
test did.

---

## 3. Discrete divergence after projection

| Case | max abs discrete MAC divergence |
|---|---|
| one step from a random velocity field, no body | 3.86e-14 |
| 20 steps with the cylinder present, Re 100 | 3.55e-15 |
| coarse production run, final state | 3.55e-15 |

Criterion `< 1e-9`: **pass** by five orders of magnitude. The direct DCT solve is exact
for the discrete operator, so the residual is pure round-off. The convective outflow
flux correction is also asserted directly: net outflux minus net influx is below 1e-10
after 25 steps.

---

## 4. Other unit tests

`tests/test_solvers.py`:

* Taylor-Green, periodic and slip box, plus a three-level order check (both orders in [1.85, 2.15]).
* Projection divergence: random field, body present, and periodic mode.
* Global flux balance after the outflow correction.
* Symmetry: with the symmetry-breaking inflow disabled, after 200 steps at Re 100 the field
  is mirror symmetric to **< 1e-8** (`u(y) = u(-y)`, `v(y) = -v(-y)`) and `Cl` is below
  1e-8. No spurious asymmetry is injected anywhere in the discretisation.
* Checkpoint round trip is bitwise: a solver restored from a checkpoint reproduces the
  next ten steps and the next (Cd, Cl) pair exactly.
* The acceptance windows (marked slow), re-asserted from the verification JSON.

---

## 5. Generation and resumability

`generate_cylinder.py` has three stages (`--stage solve|pack|write|all`).

* **solve**: integrates to `t_start = 150` discarding output, then records every 25
  steps (`dt_snap = 0.2`) for 3200 snapshots (640 time units, 98 750 steps in total).
  `Cd(t)` and `Cl(t)` are recorded at **every** step from t = 0.
* Snapshots go straight into memory-mapped `.npy` stores, and the full solver state
  (u, v, p, both AB2 history arrays, step, time, force history, snapshot count) is
  checkpointed every 5000 steps. Resume is automatic whenever a checkpoint exists;
  `--restart` forces a fresh run. The checkpoint round-trip test proves the resume is
  bit-exact, so an interrupted run is not merely restartable, it is *identical*.
* CFL is checked every 50 steps and the run aborts (after checkpointing) above 0.9, and
  aborts if the maximum speed exceeds 10.
* **pack**: assembles `data/raw/cylinder_re<RE>_raw.npz` with `u`, `v` in `(t, y, x)`
  order plus `pressure`, `x`, `y`, `mask`, `time`, `dt_snapshot`, `nu`, `Re`, `U_inf`,
  `D` and the full per-step force history.
* **write**: hands the physical total velocity to
  `preprocess_common.write_dataset` as `(Nt, 2, Ny, Nx)`; that function does the
  Reynolds decomposition, normalisation, splits and sidecar itself.

Benchmark grid: region of interest x in [-2, 10), y in [-2, 2), spacing 1/16,
(Ny, Nx) = (64, 192). Cell-centre velocities are box-averaged 2x2 from the 1/32 solver
grid. 208 pixels are masked out (centre inside r < 0.5). Coordinates are shifted so
x[0] = y[0] = 0 as the contract requires, which puts the cylinder centre at
(2.0, 2.0) in dataset coordinates; that offset is recorded in the sidecar
`preprocess_log`.

### Windows file locking

Two long runs were lost to
`PermissionError: [WinError 5]` from `os.replace` while swapping in a checkpoint: an
antivirus scanner or the search indexer holds a freshly written file open for a
moment, and `os.replace` is only atomic on Windows when nothing else has the
destination open. Every file write in a loop now goes through `retry_io`, which retries
eight times with exponential backoff (0.5 s to 8 s) and, when it still cannot write,
logs a warning and carries on rather than killing a four-hour solve. That covers the
checkpoint swap, the memory-mapped store flushes and opens, `solve_meta.json`, the raw
`.npz` and the verification JSON.

---

## 6. Verification results

### 6.1 Coarse grid, dx = 1/16 (grid-independence reference)

512 x 256 cells, dt = 0.016, transient to t = 100 discarded, stationary record
t in [150, 420] (270 time units, 47 shedding periods).

| Quantity | Value | Window |
|---|---|---|
| St (peak timing) | 0.17640 | [0.158, 0.175] |
| St (zero-padded FFT, 2^18, parabolic interpolation) | 0.17641 | |
| Cd mean | 1.3545 | [1.28, 1.45] |
| Cd amplitude | 0.0082 | |
| Cl amplitude | 0.3157 | [0.25, 0.40] |
| periodicity: spread of the last 10 peak amplitudes | 2.1e-08 | < 1 % |
| max abs discrete divergence | 3.55e-15 | < 1e-9 |
| recirculation length from the base | 1.36 D | |
| max speed on penalised faces | 0.0096 U_inf | |
| max speed in the body core | 0.0049 U_inf | |
| RMS speed in the body core | 0.0015 U_inf | |
| normalised divergence of the saved fluctuation fields | 0.0048 +/- 0.0010 | 1e-3 to 1e-2 |

The two independent frequency estimators agree to 4e-5, and the peak amplitudes are
constant to 2e-8, so the run is on a clean limit cycle with the transient fully gone.

At 16 cells per diameter with a sharp penalisation mask, St lands just above the
window. That is the expected direction: an under-resolved penalised interface behaves
like a slightly slipping, slightly smaller body and sheds a little faster. The
production grid doubles the resolution.

**On the "max speed inside the cylinder" number.** Averaging the two staggered u faces
of a cell whose centre is just inside r = 0.5 mixes a penalised face with a fluid face,
and reports a spurious 0.39 U_inf on that one interface ring. Measured where it
actually means something (on faces that are themselves penalised, and on cells all four
of whose faces are penalised), the penetration is **below 1 % of U_inf**. The interface
ring value is reported separately in the JSON as a staircase artefact of the sharp mask,
not as a penalisation error. It never reaches the dataset in any case: those pixels are
masked and `write_dataset` writes them as exactly zero.

### 6.2 Production, Re 100 and Re 200

Production grid 1024 x 512 (dx = 1/32), dt = 0.008, 3200 snapshots at 0.2 time units after
discarding t < 150, record of 640 time units. Wall time 3.43 h at Re 100 and 2.61 h at
Re 200.

| Quantity | Re 100 | Re 200 | Window or reference |
|---|---|---|---|
| Strouhal number (peak timing) | 0.17448 | 0.20557 | Re 100: window [0.158, 0.175], literature 0.164 to 0.166. Re 200: window [0.185, 0.205], literature 0.196 |
| Cd mean | 1.3754 | 1.3513 | window [1.28, 1.45] |
| Cl amplitude | 0.3289 | 0.6616 | Re 100 window [0.25, 0.40], Re 200 window [0.55, 0.80] |
| shedding periods in the record | 110 | 130 | |
| spread of the last 10 lift peaks | 2.5e-9 | 1.7e-8 | < 1 % |
| max discrete MAC divergence | 7.1e-15 | 7.5e-15 | < 1e-9 |
| max speed in the penalised body core | 1.00 % of U_inf | 0.93 % of U_inf | |
| normalised divergence of the saved fluctuation fields | 0.0029 | 0.0060 | |

**The Strouhal number is high at both Reynolds numbers.** At Re 100 it sits at the top of
its window and about 5 to 6 % above the literature value. At Re 200 it is 0.27 % above the
upper edge of its window, so that acceptance check **fails**; the Re 200 verification file
reports `all_pass = false` for this reason. Drag, lift amplitude and periodicity pass at
both Reynolds numbers.

Two measurements bound the cause. A domain-width study at Re 100 (dx = 1/16) gives St
0.17640, 0.17495 and 0.17482 for blockage 6.25, 3.125 and 1.5625 %, so confinement
explains roughly 1 % of the roughly 6 % gap to the literature midpoint. The coarse
(dx = 1/16) and production (dx = 1/32) grids differ by 1.1 % in St, and Richardson
extrapolation at second order suggests a further 0.4 %. The remainder, about 4 %, is
unexplained; the penalised (soft no-slip) boundary is the leading candidate but this was
not measured. Reconstruction difficulty in the benchmark depends on the flow's structure
and rank, not on matching the textbook shedding frequency, but the cylinder wake is
therefore a verified flow with a shedding frequency about 5 % above the reference, not a
reproduction of it.

---

## 7. Timings and file sizes

| Item | Value |
|---|---|
| solver step, 1024 x 512, single process | 0.130 s |
| of which the DCT Poisson solve | 0.013 s |
| solver step with two production runs sharing the machine | about 0.16 s |
| coarse run, 512 x 256, 26 250 steps | 8.4 min |
| Taylor-Green convergence suite (both modes, 3 levels) | about 10 s |
| unit tests, cylinder block | 3.7 s |

The first working version ran at 0.20 s/step. Preallocating every work buffer, doing
the arithmetic with `out=`, precomputing the penalisation multiplier
`1/(1 + (dt/eta) chi)` once instead of rebuilding it every step, and evaluating the
force sum over the body bounding box only, took it to 0.130 s/step, bit-for-bit
identical output. The Poisson solve is only 10 % of a step; the rest is memory
bandwidth.
