"""Independent POD cross-check of the TSB PIV dataset.

Recomputes POD from the raw .mat and compares the eigenvalue spectrum against the
eigenvalues of an independently built POD pipeline, when a file of reference eigenvalues
is given in the environment variable SFR_POD_REFERENCE (a .npy file, not distributed with
this repository). Agreement is the correctness check on our POD implementation.
"""
import numpy as np, scipy.io as sio, gc, json, os, time

RAW = "data/raw/data_tsb.mat"
REF = os.environ.get("SFR_POD_REFERENCE", "")

t0 = time.time()
d = sio.loadmat(RAW, variable_names=["axeX_Z0", "axeY_Z0"])
X = d["axeX_Z0"].T[::3, ::3]                       # (45,129) mm
Y = (d["axeY_Z0"] - d["axeY_Z0"][0, 0]).T[::3, ::3]
del d; gc.collect()

flucts = []
for var in ["U_Z0_VER_Run1", "V_Z0_VER_Run1"]:
    d = sio.loadmat(RAW, variable_names=[var]); S = d[var]; del d; gc.collect()
    S = np.transpose(S, (1, 0, 2))[::3, ::3, :]     # (45,129,3580) = (y,x,t)
    S = np.ascontiguousarray(S, dtype=np.float32)
    flucts.append(S - S.mean(axis=2, keepdims=True))
    del S; gc.collect()
print("loaded in %.1fs, shape %s" % (time.time() - t0, flucts[0].shape))

ny, nx, nt = flucts[0].shape
Q = np.concatenate([f.reshape(ny * nx, nt) for f in flucts], axis=0)   # (2*ny*nx, nt)
del flucts; gc.collect()
print("snapshot matrix", Q.shape)

# Method of snapshots: nt=3580 << n=11610, so the temporal correlation matrix is cheaper.
C = (Q.T @ Q) / nt
lam, V = np.linalg.eigh(C.astype(np.float64))
lam = lam[::-1]; V = V[:, ::-1]
lam = np.clip(lam, 0, None)

energy = lam / lam.sum()
cum = np.cumsum(energy)
print("\nPOD energy of first 10 modes (%%): %s" % np.round(100 * energy[:10], 3))
print("modes for 50/90/99%% energy: %d / %d / %d"
      % (np.searchsorted(cum, .5) + 1, np.searchsorted(cum, .9) + 1, np.searchsorted(cum, .99) + 1))

out = dict(n_dof=int(Q.shape[0]), n_snapshots=int(nt), grid=[int(ny), int(nx)],
           energy_frac_first10=[float(v) for v in energy[:10]],
           n_modes_50=int(np.searchsorted(cum, .5) + 1),
           n_modes_90=int(np.searchsorted(cum, .9) + 1),
           n_modes_99=int(np.searchsorted(cum, .99) + 1),
           total_fluct_energy=float(lam.sum()))

if REF and os.path.exists(REF):
    ref = np.load(REF)
    m = min(len(ref), len(lam), 300)
    a, b = lam[:m], np.asarray(ref, float)[:m]
    scale = b.sum() / a.sum()
    rel = np.abs(a * scale - b) / np.abs(b).max()
    print("\nCROSS-CHECK vs reference pipeline (%d modes)" % m)
    print("  scale factor (normalisation convention): %.6f" % scale)
    print("  max relative eigenvalue difference: %.3e" % rel.max())
    print("  first 5 ours (scaled): %s" % np.round(a[:5] * scale, 4))
    print("  first 5 reference   : %s" % np.round(b[:5], 4))
    out["crosscheck_max_rel_diff"] = float(rel.max())
    out["crosscheck_scale"] = float(scale)
    out["crosscheck_n_modes"] = int(m)
else:
    print("\nno reference eigenvalues given (SFR_POD_REFERENCE); cross-check skipped")

os.makedirs("results", exist_ok=True)
json.dump(out, open("results/tsb_pod_verification.json", "w"), indent=2)
np.save("results/tsb_pod_eigvals_ours.npy", lam)
print("\nwrote results/tsb_pod_verification.json  (%.1fs total)" % (time.time() - t0))
