import numpy as np
import pandas as pd
import pytest

from machinaiq.models.recalibration import MIN_LAYERS_LINEAR, SLOPE_RANGE, Recalibrator
from machinaiq.pipelines.e8_recalibration import calibration_layers, layer_table, run_e8, summarize


def test_offset_removes_a_constant_bias():
    pred = np.array([10.0, 20.0, 30.0])
    rc = Recalibrator("offset").fit(pred, pred + 7.0, np.arange(3))
    np.testing.assert_allclose(rc.transform([50.0], [9]), [57.0])


def test_linear_recovers_slope_and_clips_extremes():
    pred = np.array([10.0, 20.0, 30.0, 40.0])
    rc = Recalibrator("linear").fit(pred, 5 + 1.5 * pred, np.arange(4))
    np.testing.assert_allclose(rc.transform([100.0], [0]), [155.0])
    steep = Recalibrator("linear").fit(pred, 10 * pred, np.arange(4))
    assert steep.b_ == SLOPE_RANGE[1]


def test_linear_falls_back_to_offset_with_few_layers():
    pred = np.arange(1.0, MIN_LAYERS_LINEAR)
    rc = Recalibrator("linear").fit(pred, 3 * pred, pred)
    assert rc.b_ == 1.0 and rc.a_ == pytest.approx(np.mean(2 * pred))


def test_time_from_calibration_ignores_predictions_and_does_not_extrapolate():
    rc = Recalibrator("time_from_calibration").fit([0, 0, 0], [20.0, 30.0, 40.0], [0.0, 100.0, 200.0])
    np.testing.assert_allclose(rc.transform([999.0, 999.0], [100.0, 5000.0]), [30.0, 40.0])


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        Recalibrator("retrain")


def _layers(bias_by_machine):
    rows = []
    for machine, tools in {1: [1, 2, 3], 2: [4, 5, 6]}.items():
        for tool in tools:
            for layer in range(10):
                wear = 20 + 10 * layer
                rows.append(
                    {
                        "machine": machine,
                        "tool": tool,
                        "layer": layer,
                        "c": 100.0 * layer,
                        "wear": wear,
                        "pred": wear + bias_by_machine[machine],
                    }
                )
    return pd.DataFrame(rows)


def test_calibration_layers_takes_the_first_n():
    lay = _layers({1: 0, 2: 0})
    cal = calibration_layers(lay[lay.tool == 1].sample(frac=1, random_state=0), 3)
    assert cal.layer.tolist() == [0, 1, 2]
    assert len(calibration_layers(lay[lay.tool == 1], "all")) == 10


def test_run_e8_offset_fixes_a_machine_bias_and_evaluates_only_other_tools():
    cfg = {"methods": ["none", "offset", "time_from_calibration"], "n_layers": [1, 2, "all"]}
    cases, preds = run_e8({"m": _layers({1: 15.0, 2: -8.0})}, cfg)
    none = cases[cases.method == "none"]
    off = cases[cases.method == "offset"]
    assert np.allclose(none.layer_mae.sort_values().unique(), [8.0, 15.0])
    assert np.allclose(off.layer_mae, 0.0)
    # Evaluation never includes the calibration tool.
    for _, r in cases.iterrows():
        assert r.n_layers == 20
    assert not (preds.tool == preds.cal_tool).any()
    # 'none' once per case; time_from_calibration once per case and n (base-independent).
    assert len(none) == 6 and len(cases[cases.method == "time_from_calibration"]) == 18
    full = cases[(cases.method == "time_from_calibration") & (cases.n_cal_layers == "all")]
    assert np.allclose(full.layer_mae, 0.0)
    s = summarize(cases)
    assert {"layer_mae_mean", "layer_mae_worst_machine"} <= set(s.columns)


def test_layer_table_averages_runs():
    runs = pd.DataFrame(
        {
            "machine": 1,
            "tool": 1,
            "layer": [0, 0, 1],
            "pred": [10.0, 20.0, 30.0],
            "wear": [12.0, 12.0, 30.0],
            "cumulated_tool_contact_time": [1.0, 3.0, 5.0],
        }
    )
    lay = layer_table(runs)
    assert lay.pred.tolist() == [15.0, 30.0] and lay.c.tolist() == [2.0, 5.0]
