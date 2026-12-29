from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from machinaiq.evaluation.metrics import regression_report
from machinaiq.evaluation.splits import grouped_folds
from machinaiq.models.classical import MachineTimeBaseline, TimeOnlyBaseline, TrainMeanBaseline
from machinaiq.pipelines.e1_classical import run_e1, summarize


def _design(runs_per_tool: int = 12) -> pd.DataFrame:
    rows = []
    for machine, tools in {1: [1, 2, 3], 2: [4, 5, 6], 3: [7, 8, 9]}.items():
        for tool in tools:
            for run in range(1, runs_per_tool + 1):
                rows.append({"machine": machine, "tool": tool, "run": run, "layer": (run - 1) // 4})
    return pd.DataFrame(rows)


@pytest.mark.parametrize(("protocol", "n_folds"), [("leave_one_tool_out", 9), ("leave_one_machine_out", 3)])
def test_folds_cover_each_group_once_and_never_share_tools(protocol, n_folds):
    df = _design()
    folds = grouped_folds(df, protocol)
    assert len(folds) == n_folds
    tested = np.concatenate([f.test for f in folds])
    assert sorted(tested) == list(range(len(df)))
    for f in folds:
        assert set(df.tool.iloc[f.train]).isdisjoint(df.tool.iloc[f.test])


def test_lomo_holds_out_all_tools_of_a_machine():
    df = _design()
    m2 = next(f for f in grouped_folds(df, "leave_one_machine_out") if f.name == "M2")
    assert set(df.tool.iloc[m2.test]) == {4, 5, 6}


def test_unknown_protocol_rejected():
    with pytest.raises(ValueError):
        grouped_folds(_design(), "random_split")


def test_layer_metrics_average_within_layers():
    frame = pd.DataFrame(
        {"tool": [1, 1, 1, 1], "layer": [0, 0, 1, 1], "wear": [10, 10, 20, 20], "pred": [8, 12, 25, 25]}
    )
    rep = regression_report(frame)
    assert rep["layer_mae"] == pytest.approx(2.5)  # layer 0 error cancels, layer 1 is off by 5
    assert rep["run_mae"] == pytest.approx(3.5)
    assert rep["layer_bias"] == pytest.approx(2.5)
    assert (rep["n_runs"], rep["n_layers"]) == (4, 2)


def test_time_only_baseline_is_monotone_and_clipped():
    c = np.array([0, 10, 20, 30, 40.0])
    m = TimeOnlyBaseline().fit(c[:, None], np.array([3, 30, 40, 60, 150.0]))
    p = m.predict(np.array([[-5.0], [15.0], [100.0]]))
    assert p[0] == 3 and p[-1] == 150 and np.all(np.diff(p) >= 0)
    assert TrainMeanBaseline().fit(None, np.array([1.0, 3.0])).predict(np.zeros(2)).tolist() == [2.0, 2.0]


def test_e1_runs_end_to_end_on_synthetic_features():
    rng = np.random.default_rng(0)
    df = _design(runs_per_tool=8)
    df["filename"] = [f"r{i}" for i in range(len(df))]
    df["cumulated_tool_contact_time"] = df.run * 4
    df["wear"] = df.run * 5 + df.machine
    for c in ("force_xy__mean", "force_z__std", "ctrl_torque_spindle__mean"):
        df[c] = df.wear * rng.uniform(0.5, 2) + rng.normal(0, 1, len(df))
    cfg = {
        "seed": 0,
        "protocols": ["leave_one_tool_out", "leave_one_machine_out"],
        "input_sets": ["force", "controller", "both"],
        "models": {"random_forest": {"n_estimators": 10}, "svr": {"C": 10.0}},
    }
    fold_metrics, preds = run_e1(df, cfg)
    assert len(fold_metrics) == 9 * (3 + 2 * 3) + 3 * (2 + 2 * 3)
    assert preds.groupby(["protocol", "model", "input_set"]).filename.nunique().eq(len(df)).all()
    s = summarize(fold_metrics)
    assert {"folds_beating_time_ref", "layer_mae_mean"} <= set(s.columns)


def test_machine_time_baseline_uses_own_machine_and_falls_back():
    c = np.array([0, 10, 20, 0, 10, 20.0])
    m = np.array([1, 1, 1, 2, 2, 2.0])
    y = np.array([0, 50, 100, 0, 20, 40.0])
    est = MachineTimeBaseline().fit(np.c_[c, m], y)
    p = est.predict(np.array([[20.0, 1], [20.0, 2], [20.0, 3]]))
    assert p[0] == 100 and p[1] == 40
    assert p[2] == TimeOnlyBaseline().fit(c[:, None], y).predict(np.array([[20.0]]))[0]


def test_end_of_life_metric_only_uses_worn_layers():
    frame = pd.DataFrame(
        {"tool": [1, 1, 1, 1], "layer": [0, 0, 1, 1], "wear": [50, 50, 120, 120], "pred": [50, 50, 100, 100]}
    )
    rep = regression_report(frame)
    assert rep["n_eol_layers"] == 1
    assert rep["eol_layer_mae"] == pytest.approx(20) and rep["eol_layer_bias"] == pytest.approx(-20)
