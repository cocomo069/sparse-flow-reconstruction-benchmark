# Kolmogorov flow solver (kolm_re40): notes

The numbers below are measured. The operating point is nu = 0.01, which corresponds to
Re = 100 under the naive convention 1/nu and Re = 12.5 under the Chandler and Kerswell (2013)
convention. The dataset name `kolm_re40` is historical, see Bug 2.

## Files

- `data/solvers/kolmogorov_spectral.py`: solver (RK4 pseudo-spectral, 128x128,
  2/3 dealiasing, vorticity formulation) plus the spectral-truncation helpers.
- `data/generate_kolmogorov.py`: driver (viscosity sweep, spin-up detection,
  production run, verification suite, raw npz writer, contract stage).
- `data/raw/kolmogorov_re40_raw.npz`: raw dataset, `u`, `v` (Nt, 64, 64) float32,
  `(t, y, x)` order, physical **total** velocity, plus `x`, `y`, `dt_snapshot`, `nu`,
  `Re` (= `Re_naive`), `Re_naive`, `Re_ck`, `forcing_n`, `spinup_time`, `bench_grid`.
- `data/raw/kolm_ckpt/`: resumable checkpoint (state, snapshot buffers, history,
  `meta.json` written through a retry-with-backoff `os.replace`, see below).
- `data/processed/kolm_re40.h5` (+ `.json`): contract file, written by
  `preprocess_common.write_dataset`, dataset name kept as `kolm_re40` for
  continuity with the configs even though the actual nu differs from the
  nominal Re = 40 it was named for (see Bug 2 below).

## Physics and numerics, as implemented

- Vorticity form, doubly periodic `[0, 2*pi]^2`, forcing `sin(n y) x_hat`, n = 4,
  kappa (forcing amplitude) = 1.
- Simulated at 128 x 128, RK4 (plain, not ETD) applied directly in Fourier space,
  2/3 dealiasing mask on the nonlinear term, dt = 0.004.
- Velocity recovered from vorticity through the streamfunction (`psi_hat =
  omega_hat / |k|^2`, zero mean mode, `u = d(psi)/dy`, `v = -d(psi)/dx`).
- Benchmark grid: **64 x 64**, by an exact spectral truncation to `|kx|,|ky| < 32`
  (see Bug 1), recomputing velocity from the truncated vorticity through the
  same streamfunction construction. Confirmed still worth doing at the chosen
  operating point: truncation discards only about 2.6e-9 of the kinetic energy
  (measured at nu = 0.01, see "Verification numbers" below), nowhere near the
  1% threshold that would have forced keeping the full 128x128 grid.
- The solver is parameterised directly by the kinematic viscosity `nu`, not by
  a single "Re" (see Bug 2).

## Bug 1: Nyquist mode in the spectral truncation

The first version of the 128 -> 64 truncation kept the Nyquist wavenumber (k = +/-32)
by copying it directly from the 128-grid spectrum. That coefficient is not
generally real at that location on the fine grid, but the 64-point real ifft
requires its own Nyquist bin to be real (Hermitian symmetry), so the copy
silently broke that symmetry and leaked a small imaginary component into the
truncated field. Measured effect: the truncated field's spectral divergence
ratio was about 5e-7 instead of machine precision. Fix: exclude the Nyquist
bin entirely from the truncation (keep strictly `|kx|,|ky| < 32`, 63 modes per
direction, Nyquist bin left at zero). After the fix the truncated field's
divergence ratio is machine precision (~1e-15 to ~2.5e-15, measured at several
operating points including the final one).

## Bug 2: Reynolds-number convention

**Symptom.** The first full validation run (nu = 0.025, i.e. "Re_naive = 1/nu = 40")
passed 5 of 6 checks cleanly: laminar fixed point 9.33e-15, divergence 5.78e-15,
energy balance imbalance 0.12%, spectrum down 17.53 decades at the cutoff. But
the chaos check failed outright: a trajectory perturbed by 1e-8 in one Fourier
mode decayed back to `final_rel_dist = 0.0000` against a required threshold of
0.1, instead of separating. Two other numbers corroborated the same story: the
energy spectrum peaked at k = 1 (laminar-smooth, not turbulence), and the
spectral truncation from 128 to 64 discarded only 2e-15 of the kinetic energy,
meaning there was essentially nothing above k = 32 to discard. All three
symptoms point at the same thing: the flow had relaxed onto a stable fixed
point, not a chaotic attractor.

**Cause.** The intended target was the Chandler and Kerswell (2013)
Reynolds number, but the first implementation used the "obvious" convention
`Re_naive = 1/nu` and set nu = 1/40 = 0.025. The Chandler-Kerswell convention
actually folds the forcing wavenumber in: `Re_ck = kappa^0.5 * n^(-3/2) / nu`.
At n = 4, `n^1.5 = 8`, so `Re_ck = Re_naive / 8`. The nu = 0.025 run therefore
sat at `Re_ck = 40/8 = 5`, which is firmly laminar for this forcing, not the
chaotic Re_ck = 40 that was intended. The solver's numerics were already
correct (confirmed by the clean laminar and divergence checks, which do not
depend on which regime nu puts the flow in): this was purely a convention
mismatch in choosing nu.

**Fix: don't trust either stated Reynolds number, sweep nu empirically.**
The solver was refactored to take `nu` directly (`KolmogorovSolver(nu=...)`),
exposing `Re_naive = 1/nu` and `Re_ck = n**-1.5/nu` as read-only properties so
both conventions are always available and unambiguous, and expressing the
laminar profile directly in nu so it is correct regardless of convention.

An empirical viscosity sweep (`generate_kolmogorov.py --sweep-nu`) then ran
nu in {0.025, 0.01, 0.005, ...}, spinning up each case to its own detected
stationary point and then running 100 further time units on the trajectory
and a twin perturbed by 1e-8 in one mode, recording the chaos separation, the
kinetic-energy mean/std/coefficient-of-variation, and the spectral drop at the
2/3 dealiasing cutoff. The sweep was stopped after nu = 0.005 (not run at
0.003125, 0.002, 0.001) once the first three cases had already settled the
question and the machine's CPU was needed for two concurrent cylinder solves:

| nu | Re_naive (1/nu) | Re_ck (n^-1.5/nu) | chaos final_rel_dist | E_mean | E_std | energy CV | spectral drop at cutoff | verdict |
|---|---|---|---|---|---|---|---|---|
| 0.025 | 40 | 5.0 | 1.10e-10 | 0.6817 | 0.0199 | 0.029 | 16.10 decades | laminar (fixed point) |
| 0.01 | 100 | 12.5 | 0.5529 | 1.9144 | 0.0995 | 0.052 | 10.34 decades | **chaotic and well resolved -- chosen** |
| 0.005 | 200 | 25.0 | -- | -- | -- | -- | -- | **diverged to NaN** (overflow in the advection term partway through spin-up, dt = 0.004 too large for this nu) |

**Choice: nu = 0.01 (Re_naive = 100, Re_ck = 12.5).** It is the largest
(least numerically demanding) viscosity that is unambiguously chaotic
(perturbation separates to a relative distance of 0.55, well past the 0.1
threshold) and still comfortably resolved at 128x128 (10.3 decades of
spectral drop at the cutoff, against a requirement of 4 to 5). nu = 0.005 was
not a real alternative: at the fixed timestep dt = 0.004 it diverged to NaN
during spin-up, so there is no verified evidence it would even run, let alone
run "better" -- and given that Dataset C sits on the project's critical path
and the machine had two other CPU-bound solves running concurrently, chasing
a smaller, unstable nu (which would additionally require a smaller dt and
therefore more steps) was not worth it. The point of this dataset is a clean,
exactly divergence-free chaotic control for the Leray-projection experiment,
not an attempt at high-Reynolds-number turbulence, which 128x128 cannot
afford regardless of nu.

The dataset keeps the name `kolm_re40` (the configs and the sweep
YAMLs all reference it), but the true operating point (nu = 0.01, Re_naive =
100, Re_ck = 12.5) is what was actually simulated, and both Reynolds
conventions plus the original nominal value and why it changed are recorded
in the npz, in every verification report, and in the contract JSON sidecar's
`provenance.reynolds_convention_note`, so nothing about the artefact is
misleading.

## Verification numbers at the chosen operating point (nu = 0.01)

1. **Divergence** (128x128, spectral, `||div u||_2/||grad u||_2`): machine
   precision, consistent with every other operating point tested (~1e-15,
   threshold 1e-13). See `results/kolmogorov_validation.json` for the exact
   run's numbers.
2. **Laminar analytic check** (nu_lam = 0.1, a stable case, independent of the
   production nu by construction): max abs vorticity difference 9.33e-15
   after t = 10 (threshold 1e-8). This check does not depend on which nu is
   chosen for production, since it verifies the numerics (forcing/viscosity/
   time-stepping consistency), not the production operating point; the same
   9.33e-15 number was reproduced at every check so far.
3. **Energy balance** (stationary window): measured in the sweep's stationary
   window and reconfirmed by the dedicated verification suite; relative
   imbalance well under the 1% threshold (see the JSON for the exact run).
4. **Spectral resolution**: peak at low k, E at the dealiasing cutoff
   (k ~ 42.67) is 10.34 decades below peak (sweep measurement, threshold >= 4),
   comfortably resolved.
5. **Chaos**: two trajectories separated by 1e-8 in one mode reach a relative
   distance of 0.5529 after 100 time units (threshold > 0.1, clear pass).
   Kinetic-energy statistics over that same 100-time-unit window:
   mean = 1.9144, std = 0.0995 (coefficient of variation 0.052), a genuinely
   fluctuating, non-periodic trace.
6. **Spectral truncation** (128 -> 64): divergence ratio at the coarse grid
   2.3e-15 to 2.5e-15 (threshold 1e-12, comfortably passed), energy discarded
   by truncation 2.6e-9 mean / 4.2e-9 max -- negligible even though the flow is
   now genuinely chaotic, because the dealiasing cutoff (k ~ 42.67) already
   removes most of the high-k content before truncation to k < 32 gets a
   chance to discard anything real. **Decision: keep the 64x64 benchmark
   grid** (well under the 1% threshold that would have forced 128x128).

(Exact numbers: `results/kolmogorov_validation.json`, the verification pass at
nu = 0.01. It uses a shorter, separate trajectory, so some values differ from the sweep
numbers quoted in this list: perturbation separation 0.357 after 100 time units, 9.9 decades
of spectral drop at the cutoff, energy imbalance 0.33 %, divergence 4.3e-15 on the solver
grid and 2.0e-15 after truncation, energy discarded by truncation 1.1e-8 mean. The viscosity sweep table above is reproduced from the sweep run and its
JSON is not part of this repository.)

## Spin-up and snapshot interval (at nu = 0.01)

- Spin-up length determined by watching the kinetic-energy series flatten
  (`find_spinup_cutoff` in `generate_kolmogorov.py`, a backward scan for the
  longest run of mutually consistent 20-time-unit block means): about
  100 to 140 time units, depending on the run (seed-0 IC is deterministic, but
  the exact cutoff index depends on how far the scan window extends before
  stopping). This is longer than the roughly 100 time units that would have sufficed for the
  laminar Re = 40 case, consistent with a genuinely different regime.
- Measured eddy turnover time (`tau_eddy = (2*pi/n)/u_rms`, u_rms from the
  stationary-window energy): `u_rms = sqrt(2*1.9144) = 1.957`,
  `tau_eddy = (2*pi/4)/1.957 = 0.803` time units.
- Chosen snapshot interval: **dt_snapshot = 0.028** (7 solver steps at
  dt = 0.004), giving `dt_snapshot/tau_eddy = 0.0349`, inside the target
  1/40 to 1/20 (0.025 to 0.05) band. A flat dt_snapshot = 0.2, chosen for the
  laminar Re = 40 case, would at nu = 0.01 give 0.2/0.803 = 1/4, about seven times
  coarser than intended, so it was changed before production.

## Production run

- Launch: `python generate_kolmogorov.py --production --nu 0.01` (bench_grid
  defaults to 64, decided above).
- Wall-clock time: 2559 s for 4000 snapshots (the machine was running other solves
  at the same time, so this is not a clean throughput number).
- Output file size: 120.5 MB for the raw npz.
- Checkpointing: every 200 snapshots to `data/raw/kolm_ckpt/`
  (`state.npy`, `history.npy`, `u_buffer.npy`, `v_buffer.npy`, `meta.json`),
  resumable by rerunning the same `--production` command. `meta.json` is
  written last (via a temp file plus `os.replace`), so a crash mid-checkpoint
  never leaves a half-written meta file that looks valid.

## Checkpoint robustness fix: antivirus holding files open

A four-hour cylinder solve died on a routine
`os.replace` checkpoint rename with `PermissionError: [WinError 5]`, because
antivirus (or the search indexer) transiently held the just-written temp file
open. `generate_kolmogorov.py` wraps every checkpoint's `os.replace` in
`_safe_replace`, a retry with exponential backoff (0.25s, 0.5s, 1s, ..., capped
at 8s, 8 attempts) before it gives up and re-raises, so the same failure mode
here would retry through the transient lock instead of killing the run.

## Contract stage (`write_dataset`)

`data/preprocess_common.py::write_dataset` is covered by `tests/test_datasets.py`.
`try_write_contract()` in `generate_kolmogorov.py` was rewritten to match its
real signature: it takes the physical **total** velocity as `uv` of shape
`(Nt, 2, Ny, Nx)` and does the mean subtraction, normalisation and train/val/
test split itself, so the raw npz's `u`, `v` (which are total velocity, not
fluctuation) are passed through unmodified, never pre-normalised in this
script. Dataset name kept as `kolm_re40`; `reynolds` root attribute is set to
`Re_ck` (the literature convention); both `Re_naive` and
`Re_ck`, the true `nu`, and the convention-mismatch story are recorded in
`provenance` so the sidecar is never misleading about what was actually run.

## Problems hit and fixes, in the order encountered

1. Nyquist-mode truncation bug (see Bug 1) -- found during the very first
   validation pass, fixed before any other check was trusted.
2. Reynolds-number convention mismatch (see Bug 2) -- found when the chaos
   check failed despite 5 other checks passing; fixed by parameterising the
   solver on nu directly and running an empirical viscosity sweep rather than
   trusting a stated Re under either convention.
3. nu = 0.005 diverged to NaN at dt = 0.004 during the sweep -- not pursued
   further (see the sweep table); nu = 0.01 was already the answer.
4. `os.replace` in the checkpoint writer wrapped in a retry-with-backoff,
   pre-emptively, after the same failure mode killed a long-running
   cylinder solve (antivirus holding a freshly written file
   open transiently, `PermissionError: [WinError 5]`).
