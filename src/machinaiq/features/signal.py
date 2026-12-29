"""Per-run features from the steady part of the cut.

Each run is one straight shoulder-milling pass: tool entry, steady cut, exit. Features are computed
on the steady segment only, found separately for each source, because the dynamometer and the
controller can be misaligned by about 100 ms (article, section 3).

Design choices, all from the E0 audit:
- XY quantities are used as rotation-invariant magnitudes (T7/T8 have a 1-2 degree rotated frame).
- Only controller channels recorded on every machine are used (spindle torque, position deviation);
  the feed-drive channels are torque on M1 and force on M2/M3 and are not comparable.
- Spectral features are tied to the tooth-pass frequency, which is estimated per run from the force
  spectrum (identical process parameters on all machines give about 531 Hz).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from machinaiq.data.io import Run

SENSOR_HZ = 25_000
MACHINE_HZ = 500
N_EDGES = 4


def steady_mask(x: np.ndarray, fs: float, frac: float = 0.5, trim_s: float = 0.1) -> np.ndarray:
    """Boolean mask of the steady cut: between the first and last sample above ``frac`` * p95,
    shortened by ``trim_s`` on both sides. Falls back to the middle 80% if that leaves too little."""
    level = np.abs(x)
    above = np.flatnonzero(level > frac * np.quantile(level, 0.95))
    mask = np.zeros(x.size, dtype=bool)
    trim = int(trim_s * fs)
    if above.size:
        start, stop = above[0] + trim, above[-1] - trim
        if stop - start > 0.2 * x.size:
            mask[start:stop] = True
            return mask
    mask[int(0.1 * x.size) : int(0.9 * x.size)] = True
    return mask


def _stats(prefix: str, x: np.ndarray) -> dict[str, float]:
    x = x.astype(np.float64)
    q05, q50, q95 = np.quantile(x, [0.05, 0.5, 0.95])
    return {
        f"{prefix}__mean": float(x.mean()),
        f"{prefix}__std": float(x.std()),
        f"{prefix}__rms": float(np.sqrt(np.mean(x**2))),
        f"{prefix}__p05": float(q05),
        f"{prefix}__p50": float(q50),
        f"{prefix}__p95": float(q95),
        f"{prefix}__skew": float(skew(x)),
        f"{prefix}__kurt": float(kurtosis(x)),
    }


def _band_power(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> float:
    sel = (f >= lo) & (f < hi)
    return float(np.trapezoid(p[sel], f[sel])) if sel.any() else 0.0


def tooth_frequency(fxy: np.ndarray, fs: float = SENSOR_HZ) -> float:
    """Dominant frequency between 300 and 800 Hz of the resultant XY force (tooth-pass frequency)."""
    f, p = welch(fxy - fxy.mean(), fs=fs, nperseg=4096)
    sel = (f > 300) & (f < 800)
    return float(f[sel][np.argmax(p[sel])])


def force_features(run: Run) -> dict[str, float]:
    s = run.sensor
    fxy = np.hypot(s["force_sensor_x"], s["force_sensor_y"]).astype(np.float64)
    fz = s["force_sensor_z"].astype(np.float64)
    m = steady_mask(fxy, SENSOR_HZ)
    fxy, fz = fxy[m], fz[m]
    out = {**_stats("force_xy", fxy), **_stats("force_z", fz)}
    ft = tooth_frequency(fxy)
    out["force_tooth_hz"] = ft
    f, p = welch(fxy - fxy.mean(), fs=SENSOR_HZ, nperseg=4096)
    total = _band_power(f, p, 1, 10_000) or 1e-12
    bw = 15.0
    for k in (1, 2, 3):
        out[f"force_xy__tooth{k}_rel"] = _band_power(f, p, k * ft - bw, k * ft + bw) / total
    # Once-per-revolution content: uneven wear or runout between the four edges.
    out["force_xy__rev1_rel"] = _band_power(f, p, ft / N_EDGES - bw, ft / N_EDGES + bw) / total
    out["force_xy__hf_rel"] = _band_power(f, p, 2_000, 10_000) / total
    out["force_xy__log_power"] = float(np.log10(total))
    return out


def controller_features(run: Run) -> dict[str, float]:
    m = run.machine
    tsp = np.abs(m["torque_spindle"]).astype(np.float64)
    dev = np.hypot(m["position_control_deviation_axis_x"], m["position_control_deviation_axis_y"])
    mask = steady_mask(tsp, MACHINE_HZ)
    tsp, dev = tsp[mask], dev[mask].astype(np.float64)
    out = {**_stats("ctrl_torque_spindle", tsp), **_stats("ctrl_deviation_xy", dev)}
    f, p = welch(tsp - tsp.mean(), fs=MACHINE_HZ, nperseg=min(256, tsp.size))
    total = _band_power(f, p, 0.5, 250) or 1e-12
    out["ctrl_torque_spindle__rev1_rel"] = _band_power(f, p, 120, 145) / total
    out["ctrl_torque_spindle__log_power"] = float(np.log10(total))
    return out


def run_features(run: Run) -> dict[str, float]:
    return {**force_features(run), **controller_features(run)}


def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Input sets compared in the experiments."""
    force = sorted(c for c in columns if c.startswith("force_") and c != "force_tooth_hz")
    ctrl = sorted(c for c in columns if c.startswith("ctrl_"))
    return {"force": force, "controller": ctrl, "both": force + ctrl}
