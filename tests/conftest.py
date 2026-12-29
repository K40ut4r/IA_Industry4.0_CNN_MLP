"""Synthetic miniature of the Hannover dataset, laid out exactly like the real files.

CI has no access to the 10 GB dataset, so every data test runs on this fixture. Tests marked
``realdata`` additionally run against the real folder when MACHINAIQ_RAW_DIR is set.
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

RUNS_PER_LAYER = 3
LAYERS = 2
TOOLS = (1, 2, 3)  # machine 1, as in configs/data.yaml


def _write_run(path: Path, machine: int, tool: int, run: int, c: int, vb: int, x_pos: float) -> None:
    rng = np.random.default_rng(run + 100 * tool)
    n_m, n_s = 50, 500
    with h5py.File(path, "w") as f:
        lab = f.create_group("labels")
        lab["machine"] = np.array([[machine]], dtype=np.int32)
        lab["tool"] = np.array([[tool]], dtype=np.int32)
        lab["run"] = np.array([[run]], dtype=np.int32)
        lab["cumulated_tool_contact_time"] = np.array([[c]], dtype=np.float32)
        lab["wear"] = np.array([[vb]], dtype=np.int32)
        m = f.create_group("signals_machine")
        m["time_machine"] = (np.arange(n_m, dtype=np.float32) * 0.002)[None, :]
        m["tool_position_x"] = np.full((1, n_m), x_pos, dtype=np.float32)
        m["tool_position_y"] = np.linspace(-8, 108, n_m, dtype=np.float32)[None, :]
        m["tool_position_z"] = np.full((1, n_m), -2.0, dtype=np.float32)
        m["torque_spindle"] = (-1 - 0.01 * vb + 0.05 * rng.standard_normal(n_m)).astype(np.float32)[None, :]
        for ax in "xy":
            m[f"position_control_deviation_axis_{ax}"] = (1e-3 * rng.standard_normal(n_m)).astype(np.float32)[
                None, :
            ]
        for ax in "xyz":
            m[f"torque_axis_{ax}"] = rng.standard_normal(n_m).astype(np.float32)[None, :]
        s = f.create_group("signals_sensor")
        s["time_sensor"] = (np.arange(n_s, dtype=np.float32) * 4e-5)[None, :]
        for ax in "xyz":
            s[f"force_sensor_{ax}"] = (100 + vb + 10 * rng.standard_normal(n_s)).astype(np.float32)[None, :]


def make_fake_dataset(root: Path) -> pd.DataFrame:
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for tool in TOOLS:
        run, c, vb = 0, 10, 3
        for _layer in range(LAYERS):
            for k in range(RUNS_PER_LAYER):
                run += 1
                c += 4
                vb += 1 if k else 2
                name = f"M1T{tool}R{run}C{c}VB{vb}.h5"
                _write_run(root / name, 1, tool, run, c, vb, x_pos=11.0 + 40 * k)
                rows.append(
                    {
                        "filename": name,
                        "machine": 1,
                        "tool": tool,
                        "run": run,
                        "cumulated_tool_contact_time": c,
                        "wear": vb,
                    }
                )
    filelist = pd.DataFrame(rows)
    filelist.to_csv(root / "filelist.csv", index=False)
    return filelist


@pytest.fixture
def fake_raw(tmp_path: Path) -> Path:
    make_fake_dataset(tmp_path / "raw")
    return tmp_path / "raw"


@pytest.fixture
def real_raw() -> Path:
    value = os.environ.get("MACHINAIQ_RAW_DIR")
    if not value or not Path(value, "filelist.csv").exists():
        pytest.skip("real dataset not available (set MACHINAIQ_RAW_DIR)")
    return Path(value)
