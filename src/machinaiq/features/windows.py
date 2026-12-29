"""Window stage: fixed-length raw-signal windows from the steady cut, for the 1D CNN (E3).

Usage: python -m machinaiq.features.windows
Output: data/processed/windows.npz, aligned row-for-row with data/processed/features.parquet
- force: (runs, K_force, 2, L_force) float16, channels [|F_xy|, F_z] in N, decimated 25 kHz -> 5 kHz
- ctrl:  (runs, K_ctrl, 2, L_ctrl) float16, channels [|torque_spindle| in Nm, |deviation_xy| in µm], 500 Hz
- filename: (runs,)

Every window belongs to exactly one run, so it inherits that run's tool and machine: grouped folds
over runs can never put windows of one run on both sides of a split. XY channels are magnitudes
(rotation-invariant, see E0). Amplitudes are kept as they are (no per-window normalization),
because the level of the force carries wear information.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import decimate

from machinaiq.config import PROJECT_ROOT, params, raw_dir
from machinaiq.data.io import Run, read_run
from machinaiq.features.signal import MACHINE_HZ, SENSOR_HZ, steady_mask

DECIMATE = 5  # 25 kHz -> 5 kHz keeps the tooth-pass frequency (531 Hz) and its first harmonics


def evenly_spaced_windows(x: np.ndarray, k: int, length: int) -> np.ndarray:
    """``k`` windows of ``length`` samples spread evenly over ``x`` (channels, time).

    Windows may overlap when ``x`` is short; if ``x`` is shorter than one window it is edge-padded.
    """
    if x.shape[-1] < length:
        x = np.pad(x, [(0, 0), (0, length - x.shape[-1])], mode="edge")
    starts = np.linspace(0, x.shape[-1] - length, k).round().astype(int)
    return np.stack([x[:, s : s + length] for s in starts])


def force_windows(run: Run, k: int, length: int) -> np.ndarray:
    s = run.sensor
    fxy = np.hypot(s["force_sensor_x"], s["force_sensor_y"]).astype(np.float64)
    fz = s["force_sensor_z"].astype(np.float64)
    m = steady_mask(fxy, SENSOR_HZ)
    sig = np.stack([fxy[m], fz[m]])
    sig = decimate(sig, DECIMATE, ftype="fir", zero_phase=True, axis=-1)
    return evenly_spaced_windows(sig, k, length)


def ctrl_windows(run: Run, k: int, length: int) -> np.ndarray:
    m = run.machine
    tsp = np.abs(m["torque_spindle"]).astype(np.float64)
    dev_um = 1000.0 * np.hypot(m["position_control_deviation_axis_x"], m["position_control_deviation_axis_y"])
    mask = steady_mask(tsp, MACHINE_HZ)
    return evenly_spaced_windows(np.stack([tsp[mask], dev_um[mask].astype(np.float64)]), k, length)


def _windows_for(args: tuple[Path, dict]) -> tuple[np.ndarray, np.ndarray]:
    path, cfg = args
    run = read_run(path)
    return (
        force_windows(run, cfg["force_windows"], cfg["force_length"]).astype(np.float16),
        ctrl_windows(run, cfg["ctrl_windows"], cfg["ctrl_length"]).astype(np.float16),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = ap.parse_args(argv)
    cfg = params()["windows"]
    names = pd.read_parquet(args.root / "data" / "processed" / "features.parquet", columns=["filename"])[
        "filename"
    ]
    raw = args.raw_dir or raw_dir()
    jobs = [(raw / n, cfg) for n in names]
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        out = list(ex.map(_windows_for, jobs, chunksize=32))
    force = np.stack([o[0] for o in out])
    ctrl = np.stack([o[1] for o in out])
    dst = args.root / "data" / "processed" / "windows.npz"
    np.savez(dst, force=force, ctrl=ctrl, filename=names.to_numpy().astype(str))
    print(f"windows: force {force.shape}, ctrl {ctrl.shape}")


if __name__ == "__main__":
    main()
