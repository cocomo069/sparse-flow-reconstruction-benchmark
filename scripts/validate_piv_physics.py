"""Validate Dataset A against the published physics of a turbulent separation bubble.

The dataset carries two organised unsteady motions that the literature reports for this
flow: a low-frequency "breathing" of the whole bubble near 1.2 Hz, and a shear-layer
"shedding" band around 39 to 58 Hz. If our processed file reproduces both, the
preprocessing (undersampling, cropping, splitting, normalisation) has not destroyed the
physics the reconstruction study is about.

Also records the projection-error floor, the quantity every degradation curve is plotted
against.

Writes ``results/piv_physics_validation.json``.
"""

from __future__ import annotations

import json
import logging

import numpy as np

import src.paths as paths  # noqa: F401  (import first)
from src.datasets import load_dataset, get_split
from src.linear.pod import get_pod

LOG = logging.getLogger(__name__)

BREATHING_HZ = (0.5, 3.0)     # literature: about 1.2 Hz for this flow
SHEDDING_HZ = (30.0, 70.0)    # literature: a band around 39 to 58 Hz


def dominant_frequency(coef: np.ndarray, fs: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Welch-style periodogram of one POD coefficient time series."""
    c = coef - coef.mean()
    nfft = 1024
    nseg = max(1, len(c) // (nfft // 2) - 1)
    psd = np.zeros(nfft // 2 + 1)
    win = np.hanning(nfft)
    for i in range(nseg):
        seg = c[i * nfft // 2: i * nfft // 2 + nfft]
        if len(seg) < nfft:
            break
        psd += np.abs(np.fft.rfft(seg * win)) ** 2
    psd /= max(nseg, 1)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return float(freqs[1:][psd[1:].argmax()]), freqs, psd


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    ds = load_dataset("piv_tsb")
    fs = 1.0 / float(ds.meta["dt"])
    LOG.info("sampling rate %.1f Hz", fs)

    pod = get_pod(ds, r_max=300)
    x_train = get_split(ds, "train")
    n_tr = x_train.shape[0]
    flat = x_train.reshape(n_tr, -1).astype(np.float64)
    coefs = flat @ pod.psi                     # (n_train, r)
    LOG.info("POD coefficients %s", coefs.shape)

    # Frequency content of the leading coefficients.
    modes: dict[str, object] = {}
    breathing_modes, shedding_modes = [], []
    for i in range(12):
        f, _, _ = dominant_frequency(coefs[:, i], fs)
        band = "breathing" if BREATHING_HZ[0] <= f <= BREATHING_HZ[1] else (
            "shedding" if SHEDDING_HZ[0] <= f <= SHEDDING_HZ[1] else "other")
        modes[f"mode_{i + 1}"] = {"dominant_hz": f, "band": band,
                                  "energy_frac": float(pod.energy_frac[i] - (pod.energy_frac[i - 1] if i else 0.0))}
        LOG.info("mode %2d: %7.2f Hz  (%s)", i + 1, f, band)
        if band == "breathing":
            breathing_modes.append(i + 1)
        if band == "shedding":
            shedding_modes.append(i + 1)

    # Strouhal number for the shedding band, using the bubble length scale.
    # The plane is 223 mm long; the shear layer scale is taken as the plane height.
    plane_height_mm = float(ds.y[-1] - ds.y[0])
    u_edge = 15.77
    sh_f = np.mean([modes[f"mode_{i}"]["dominant_hz"] for i in shedding_modes]) if shedding_modes else float("nan")
    st = sh_f * (plane_height_mm * 1e-3) / u_edge if shedding_modes else float("nan")

    # The projection-error floor: the best any rank-r linear estimator can do.
    floor = {}
    for r in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        if r <= pod.r_max:
            e = float(pod.energy_frac[r - 1])
            floor[str(r)] = {"cumulative_energy": e, "min_rel_l2": float(np.sqrt(max(1.0 - e, 0.0)))}

    out = {
        "sampling_rate_hz": fs,
        "pod_modes_analysed": 12,
        "modes": modes,
        "breathing_modes_found": breathing_modes,
        "shedding_modes_found": shedding_modes,
        "shedding_mean_hz": sh_f,
        "strouhal_shear_layer": st,
        "projection_error_floor": floor,
        "literature": {
            "breathing_hz": "about 1.2 Hz",
            "shedding_hz": "band around 39 to 58 Hz",
            "note": "reported for this flow by Weiss and co-workers",
        },
        "verdict": {
            "breathing_recovered": len(breathing_modes) > 0,
            "shedding_recovered": len(shedding_modes) > 0,
        },
    }

    path = paths.RESULTS / "piv_physics_validation.json"
    path.write_text(json.dumps(out, indent=2))
    LOG.info("breathing modes %s, shedding modes %s", breathing_modes, shedding_modes)
    LOG.info("wrote %s", path)


if __name__ == "__main__":
    main()
