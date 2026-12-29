from __future__ import annotations

import numpy as np
import pytest

from machinaiq.data.io import Run
from machinaiq.features.leakage import assert_no_leakage
from machinaiq.features.signal import (
    SENSOR_HZ,
    feature_groups,
    run_features,
    steady_mask,
    tooth_frequency,
)


def _synthetic_run(rotation_deg: float = 0.0, f_tooth: float = 531.0, seed: int = 0) -> Run:
    """A cut with entry/exit ramps and a tooth-pass oscillation, optionally rotated in XY."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(4.4 * SENSOR_HZ)) / SENSOR_HZ
    envelope = np.clip(np.minimum(t - 0.3, 4.1 - t) / 0.2, 0, 1)
    fx = envelope * (300 + 60 * np.sin(2 * np.pi * f_tooth * t)) + rng.normal(0, 5, t.size)
    fy = envelope * (80 + 20 * np.cos(2 * np.pi * f_tooth * t)) + rng.normal(0, 5, t.size)
    a = np.deg2rad(rotation_deg)
    fx, fy = fx * np.cos(a) - fy * np.sin(a), fx * np.sin(a) + fy * np.cos(a)
    tm = np.arange(int(4.4 * 500)) / 500
    env_m = np.clip(np.minimum(tm - 0.3, 4.1 - tm) / 0.2, 0, 1)
    machine = {
        "time_machine": tm.astype(np.float32),
        "torque_spindle": (-1.3 * env_m + rng.normal(0, 0.02, tm.size)).astype(np.float32),
        "position_control_deviation_axis_x": rng.normal(0, 1e-3, tm.size).astype(np.float32),
        "position_control_deviation_axis_y": rng.normal(0, 1e-3, tm.size).astype(np.float32),
    }
    sensor = {
        "time_sensor": t.astype(np.float32),
        "force_sensor_x": fx.astype(np.float32),
        "force_sensor_y": fy.astype(np.float32),
        "force_sensor_z": (envelope * 50 + rng.normal(0, 3, t.size)).astype(np.float32),
    }
    return Run("M1T1R1C11VB3.h5", {}, machine, sensor)


def test_steady_mask_excludes_entry_and_exit():
    x = np.r_[np.zeros(100), np.ones(800), np.zeros(100)]
    m = steady_mask(x, fs=1000, trim_s=0.05)
    assert not m[:150].any() and not m[-150:].any() and m[200:800].all()


def test_tooth_frequency_is_recovered():
    run = _synthetic_run(f_tooth=531.0)
    fxy = np.hypot(run.sensor["force_sensor_x"], run.sensor["force_sensor_y"])
    assert tooth_frequency(fxy) == pytest.approx(531.0, abs=7.0)


def test_xy_features_are_rotation_invariant():
    """T7/T8 have a rotated XY frame: magnitude features must not notice."""
    a, b = run_features(_synthetic_run(0.0)), run_features(_synthetic_run(2.0))
    for k in ("force_xy__mean", "force_xy__std", "force_xy__tooth1_rel"):
        assert a[k] == pytest.approx(b[k], rel=1e-3)


def test_feature_groups_partition_and_pass_leakage_guard():
    cols = list(run_features(_synthetic_run()).keys())
    g = feature_groups(cols)
    assert set(g["force"]).isdisjoint(g["controller"])
    assert set(g["both"]) == set(g["force"]) | set(g["controller"])
    assert "force_tooth_hz" not in g["both"]  # a process parameter, not a condition signal
    assert all(np.isfinite(v) for v in run_features(_synthetic_run()).values())
    assert_no_leakage(g["both"])
