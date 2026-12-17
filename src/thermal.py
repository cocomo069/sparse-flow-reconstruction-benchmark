"""Process-wide GPU thermal governor for inference loops.

The diffusion trainer has its own duty-cycle governor (``train_ddpm._update_thermal_throttle``).
Evaluation needed one too: guided sampling keeps the Quadro P2000 at 80 to 99 % utilisation for
hours, and on 2026-10-02 the first selection cells pushed the die to 87 C with nothing holding
it back. Power and clock caps need administrator rights on this machine, so, as in training,
the only control available is to stop feeding the card for part of each step.

Call :func:`throttle` once per sampler step. It reads the temperature at most every
``PROBE_SECONDS`` (an ``nvidia-smi`` call costs about 0.1 s, so probing every step would be a
tax of its own) and sleeps the current duty-cycle amount.
"""

from __future__ import annotations

import logging
import subprocess
import time

log = logging.getLogger(__name__)

TARGET_C: float = 83.0
RELEASE_C: float = 80.0
SLEEP_MAX: float = 0.60
PROBE_SECONDS: float = 5.0

_state = {"sleep": 0.0, "last_probe": 0.0, "disabled": False}


def _read_temp() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip().splitlines()[0]
        return float(out.strip())
    except Exception:  # nvidia-smi absent, busy, or a non-numeric field
        return None


def throttle() -> None:
    """Hold the GPU near ``TARGET_C`` by sleeping between steps when it runs hot."""
    if _state["disabled"]:
        return
    now = time.monotonic()
    if now - _state["last_probe"] >= PROBE_SECONDS:
        _state["last_probe"] = now
        temp = _read_temp()
        if temp is None:
            return
        before = _state["sleep"]
        if temp >= TARGET_C:
            over = temp - TARGET_C
            _state["sleep"] = min(SLEEP_MAX, max(0.05, before) * 1.5 + 0.02 * over)
        elif temp <= RELEASE_C:
            _state["sleep"] = max(0.0, before * 0.5 - 0.01)
        if abs(_state["sleep"] - before) > 1e-9:
            log.info("GPU %.0f C: thermal sleep %.3f s/step (was %.3f)", temp, _state["sleep"], before)
    if _state["sleep"] > 0.0:
        time.sleep(_state["sleep"])
