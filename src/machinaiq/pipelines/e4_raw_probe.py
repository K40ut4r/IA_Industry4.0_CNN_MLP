"""E4, raw-data part: two signal checks that the run features cannot answer.

Usage: python -m machinaiq.pipelines.e4_raw_probe [--raw-dir PATH]

Per run:
- the power spectrum of |spindle torque| on the steady cut (Welch, 256 samples at 500 Hz, the same
  segment and preprocessing as the controller features), to look for the aliasing the dataset article
  reports on M2 (controller low-pass filter disabled);
- the dynamometer's mean X, Y and Z force in the air before the tool enters and after it leaves the
  workpiece (sensor zero offset and drift), and the signed mean of each axis during the steady cut.

Output: data/processed/e4_raw_probe.parquet (one row per run). Needs the raw dataset.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from machinaiq.config import PROJECT_ROOT, params, raw_dir
from machinaiq.data.io import read_run
from machinaiq.features.signal import MACHINE_HZ, SENSOR_HZ, steady_mask

NPERSEG = 256
GUARD_S = 0.1  # seconds kept away from entry and exit when measuring the air level


def probe(path: Path) -> dict[str, float | str]:
    run = read_run(path)
    tsp = np.abs(run.machine["torque_spindle"]).astype(np.float64)
    tsp = tsp[steady_mask(tsp, MACHINE_HZ)]
    f, p = welch(tsp - tsp.mean(), fs=MACHINE_HZ, nperseg=min(NPERSEG, tsp.size))
    if f.size != NPERSEG // 2 + 1:  # a run too short for the full segment length
        p = np.interp(np.linspace(0, MACHINE_HZ / 2, NPERSEG // 2 + 1), f, p)
    out: dict[str, float | str] = {"filename": path.name}
    out.update({f"psd_{i:03d}": float(v) for i, v in enumerate(p)})
    s = run.sensor
    fx, fy, fz = (s[k].astype(np.float64) for k in ("force_sensor_x", "force_sensor_y", "force_sensor_z"))
    idx = np.flatnonzero(steady_mask(np.hypot(fx, fy), SENSOR_HZ))
    guard = int(GUARD_S * SENSOR_HZ)
    pre = slice(0, max(idx[0] - guard, 0))
    post = slice(min(idx[-1] + guard, fx.size), fx.size)
    for name, x in (("x", fx), ("y", fy), ("z", fz)):
        out[f"air_pre_{name}"] = float(x[pre].mean()) if pre.stop > 100 else np.nan
        out[f"air_post_{name}"] = float(x[post].mean()) if fx.size - post.start > 100 else np.nan
        out[f"cut_{name}"] = float(x[idx].mean())
    out["air_pre_s"] = pre.stop / SENSOR_HZ
    out["air_post_s"] = (fx.size - post.start) / SENSOR_HZ
    return out


def psd_frequencies() -> np.ndarray:
    return np.linspace(0, MACHINE_HZ / 2, NPERSEG // 2 + 1)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = ap.parse_args(argv)
    index = pd.read_parquet(args.root / "data" / "interim" / "run_index.parquet")
    raw = args.raw_dir or raw_dir()
    with ProcessPoolExecutor(params()["e4"]["workers"]) as ex:
        rows = list(ex.map(probe, [raw / f for f in index.filename], chunksize=32))
    out = index[["filename", "machine", "tool", "layer", "wear"]].merge(
        pd.DataFrame(rows), on="filename", validate="one_to_one"
    )
    dest = args.root / "data" / "processed" / "e4_raw_probe.parquet"
    out.to_parquet(dest, index=False)
    print(f"raw probe: {len(out)} runs")


if __name__ == "__main__":
    main()
