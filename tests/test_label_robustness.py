import numpy as np
import pandas as pd
import pytest

from machinaiq.analysis.label_robustness import (
    anchor_positions,
    build_operators,
    crossing_time,
    draw_layer_errors,
    interpolation_weights,
    layer_frame,
    score_layers,
)
from machinaiq.evaluation.metrics import regression_report
from machinaiq.pipelines.e9_label_robustness import check_original, comparisons


def _runs():
    rows = []
    for tool in (1, 2):
        c = 0.0
        for layer in range(5):
            for _ in range(4):
                rows.append({"tool": tool, "layer": layer, "c": c, "wear": 20.0 + 0.2 * c})
                c += 4.0
            c += 20.0  # gap between layers (discarded runs)
    return pd.DataFrame(rows)


def _preds(runs, bias=3.0):
    p = runs.rename(columns={"c": "cumulated_tool_contact_time"}).assign(
        protocol="leave_one_tool_out", model="m", input_set="x"
    )
    p["fold"] = "T" + p.tool.astype(str)
    p["pred"] = p.wear + bias + np.where(p.layer % 2 == 0, 1.0, -1.0)
    return p


def test_anchors_sit_at_ends_and_between_layers():
    r = _runs()[lambda d: d.tool == 1]
    a = anchor_positions(r)
    assert a[0] == r.c.min() and a[-1] == r.c.max()
    assert len(a) == r.layer.nunique() + 1
    # Each inner anchor lies strictly between the last run of a layer and the first of the next.
    by = r.groupby("layer").c.agg(["min", "max"])
    assert all(by["max"].iloc[i] < a[i + 1] < by["min"].iloc[i + 1] for i in range(len(by) - 1))


def test_interpolation_weights_are_a_partition_of_unity():
    anchors = np.array([0.0, 10.0, 30.0])
    w = interpolation_weights(np.array([0.0, 5.0, 10.0, 20.0, 30.0]), anchors)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    np.testing.assert_allclose(w[2], [0, 1, 0])
    np.testing.assert_allclose(w[1], [0.5, 0.5, 0])


def test_zero_error_reproduces_the_original_layer_metrics_exactly():
    p = _preds(_runs())
    lay = layer_frame(p)
    ops = build_operators(_runs())
    zero = draw_layer_errors(ops, "anchor_noise", 0.0, np.random.default_rng(0))
    assert np.all(zero.to_numpy() == 0.0)
    for s in (score_layers(lay), score_layers(lay, zero)):
        for _, row in s.iterrows():
            ref = regression_report(p[p.fold == row.fold])
            assert row.layer_mae == pytest.approx(ref["layer_mae"], abs=1e-12)
            assert row.layer_bias == pytest.approx(ref["layer_bias"], abs=1e-12)


def test_tool_offset_is_constant_within_a_tool_and_independent_between_tools():
    ops = build_operators(_runs())
    e = draw_layer_errors(ops, "tool_offset", 5.0, np.random.default_rng(1))
    per_tool = e.groupby(level="tool").agg(["min", "max"])
    np.testing.assert_allclose(per_tool["min"], per_tool["max"])
    assert per_tool["min"].iloc[0] != per_tool["min"].iloc[1]


def test_anchor_noise_stays_within_each_tools_own_anchor_errors():
    ops = build_operators(_runs())
    rng = np.random.default_rng(2)
    e = draw_layer_errors(ops, "anchor_noise", 2.5, rng)
    assert set(e.index.get_level_values("tool")) == {1, 2}
    # A layer's mean error is a convex combination of anchor errors: bounded by their range.
    for tool, op in ops.items():
        np.testing.assert_allclose(op.layer_weights.sum(axis=1), 1.0)
        assert (op.layer_weights >= 0).all()
        assert len(e.loc[tool]) == len(op.layers)


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError):
        draw_layer_errors(build_operators(_runs()), "microscope_model", 1.0, np.random.default_rng(0))


def test_offset_error_shifts_mae_by_the_offset_for_a_constant_bias_model():
    runs = _runs()
    p = _preds(runs, bias=10.0)
    p["pred"] = p.wear + 10.0
    lay = layer_frame(p)
    shift = pd.Series(4.0, index=pd.MultiIndex.from_frame(lay[["tool", "layer"]].drop_duplicates()))
    s = score_layers(lay, shift)
    np.testing.assert_allclose(s.layer_mae, 6.0)


def test_crossing_time_interpolates_and_handles_edge_cases():
    c = np.array([0.0, 100.0, 200.0, 300.0])
    assert crossing_time(c, np.array([50.0, 80.0, 120.0, 150.0]), 100) == pytest.approx(150.0)
    assert np.isnan(crossing_time(c, np.array([50.0, 60.0, 70.0, 80.0]), 100))
    assert crossing_time(c, np.array([110.0, 120.0, 130.0, 140.0]), 100) == 0.0
    # First crossing counts, even if the sequence dips back below afterwards.
    assert crossing_time(c, np.array([50.0, 100.0, 90.0, 130.0]), 100) == pytest.approx(100.0)
    # Order of input does not matter.
    assert crossing_time(c[::-1], np.array([150.0, 120.0, 80.0, 50.0]), 100) == pytest.approx(150.0)


def test_check_original_fails_loudly_on_any_mismatch(tmp_path):
    p = _preds(_runs())
    orig = score_layers(layer_frame(p))
    for e in ("e1", "e2", "e3"):
        (tmp_path / "reports" / e).mkdir(parents=True)
    stored = orig.assign(eol_layer_mae=orig.eol_layer_mae)
    stored.round(3).to_csv(tmp_path / "reports" / "e1" / "fold_metrics.csv", index=False)
    for e in ("e2", "e3"):
        stored.iloc[:0].to_csv(tmp_path / "reports" / e / "fold_metrics.csv", index=False)
    assert check_original(orig, tmp_path) == len(orig)
    bad = stored.copy()
    bad.loc[0, "layer_mae"] += 0.01
    bad.round(3).to_csv(tmp_path / "reports" / "e1" / "fold_metrics.csv", index=False)
    with pytest.raises(AssertionError):
        check_original(orig, tmp_path)


def test_comparison_flip_rate_counts_sign_changes():
    orig = pd.DataFrame(
        {
            "protocol": "p",
            "fold": ["F1", "F1"],
            "model": ["a", "b"],
            "input_set": "x",
            "layer_mae": [1.0, 2.0],
        }
    )
    draws = pd.concat(
        [
            orig.assign(layer_mae=[1.0, 2.0], scenario="s", sigma=1.0, draw=0),
            orig.assign(layer_mae=[3.0, 2.0], scenario="s", sigma=1.0, draw=1),
        ]
    )
    spec = [{"protocol": "p", "a": "a/x", "b": "b/x", "folds": ["mean"], "metrics": ["layer_mae"]}]
    out = comparisons(orig, draws, spec)
    assert out.flip_rate.iloc[0] == 0.5 and out.diff_original.iloc[0] == -1.0


def test_censored_tools_are_never_scored_as_crossings():
    from machinaiq.pipelines.e9_label_robustness import threshold_summary

    tc = pd.DataFrame(
        {
            "protocol": "p",
            "model": "m",
            "input_set": "x",
            "tool": [1, 2, 3],
            "t_label_s": [1000.0, 1000.0, 1000.0],
            "t_pred_s": [1100.0, 800.0, np.nan],
            "error_s": [100.0, -200.0, np.nan],
            "censored": [False, False, True],
            "error_pct_life": [5.0, -10.0, np.nan],
            "label_layer_bracket_s": 160.0,
            "tool_life_s": [2000.0, 2000.0, 1600.0],
        }
    )
    s = threshold_summary(tc).iloc[0]
    assert s.censored == 1 and s.tools == 3
    # Ordinary statistics use only the two tools that cross.
    assert s.abs_error_s_mean == pytest.approx(150.0)
    assert s.error_s_mean == pytest.approx(-50.0)
    assert s.latest_s == 100.0 and s.earliest_s == -200.0
    assert s.abs_error_pct_life_mean == pytest.approx(7.5)
    # The lower bound counts the censored tool at its smallest possible error (tool life - label crossing).
    assert s.abs_error_s_lower_bound == pytest.approx((100 + 200 + 600) / 3, abs=0.05)
