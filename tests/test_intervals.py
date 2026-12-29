import math

import numpy as np
import pandas as pd
import pytest

from machinaiq.analysis.intervals import (
    bootstrap_coverage,
    coverage_table,
    cv_plus,
    interval,
    kth_score,
    machine_alarm,
    order_index,
    qrf_quantiles,
    simulate_tool,
    tool_scores,
)
from machinaiq.pipelines.e10_intervals import jobs_for

CFG = {"sigma_floor": 1.0, "band_edges": [50, 100], "band_min_layers": 2, "band_min_tools": 2}


def _cal(n_tools=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(1, n_tools + 1):
        for layer in range(6):
            wear = 20.0 * layer + 10
            rows.append(
                {
                    "unit": f"T{t}",
                    "tool": t,
                    "layer": layer,
                    "wear": wear,
                    "pred": wear + rng.normal(0, 3) + t,
                    "sigma": 2.0,
                    "lo": wear - 5,
                    "hi": wear + 5,
                }
            )
    return pd.DataFrame(rows)


def _test():
    return pd.DataFrame(
        {
            "tool": 99,
            "layer": range(6),
            "wear": [10, 30, 50, 70, 90, 110.0],
            "pred": [12, 28, 55, 66, 95, 104.0],
            "sigma": [0.5, 2, 3, 4, 5, 6.0],
            "lo": [5, 20, 45, 60, 85, 99.0],
            "hi": [15, 35, 60, 75, 100, 115.0],
        }
    )


def test_order_index_caps_at_n_and_flags():
    assert order_index(8, 0.1) == (8, True)  # ceil(0.9 * 9) = 9 > 8
    assert order_index(8, 0.2) == (8, False)  # ceil(0.8 * 9) = 8
    assert order_index(6, 0.2) == (6, False)  # ceil(5.6) = 6
    assert order_index(19, 0.1) == (18, False)
    with pytest.raises(ValueError):
        order_index(0, 0.1)


def test_80_and_90_targets_coincide_with_eight_tools():
    cal = _cal()
    a = interval(_test(), cal, "abs", 0.1, CFG)
    b = interval(_test(), cal, "abs", 0.2, CFG)
    assert np.allclose(a.width, b.width)
    assert a.capped.all() and not b.capped.any()
    assert a.q.iloc[0] == tool_scores(cal, "abs").max()


def test_abs_interval_is_symmetric_with_q_in_um():
    iv = interval(_test(), _cal(), "abs", 0.2, CFG)
    assert np.allclose(iv.upper - iv.pred, iv.pred - iv.lower)
    assert np.allclose(iv.width, 2 * iv.q)


def test_norm_q_is_dimensionless_and_uses_sigma_floor():
    cal = _cal()
    iv = interval(_test(), cal, "norm", 0.2, CFG)
    q = (cal.wear - cal.pred).abs().div(np.maximum(cal.sigma, 1.0)).groupby(cal.tool).max().max()
    assert iv.q.iloc[0] == pytest.approx(q)
    # layer 0 has sigma 0.5 < floor 1.0: half width is q * 1.0, not q * 0.5
    assert iv.upper.iloc[0] - iv.pred.iloc[0] == pytest.approx(q * 1.0)
    assert iv.upper.iloc[3] - iv.pred.iloc[3] == pytest.approx(q * 4.0)


def test_qrf_q_can_be_negative_and_crossing_collapses():
    cal = _cal()
    cal["lo"], cal["hi"] = cal.wear - 50, cal.wear + 50  # very wide bounds -> negative scores
    iv = interval(_test(), cal, "qrf", 0.2, CFG)
    assert (iv.q < 0).all()
    assert np.allclose(iv.lower, np.where(iv.flag == "crossed", iv.lower, _test().lo - iv.q))
    t = _test().assign(lo=[0, 0, 0, 0, 0, 0.0], hi=[1, 1, 1, 1, 1, 1.0])
    iv2 = interval(t, cal, "qrf", 0.2, CFG)
    assert (iv2.flag == "crossed").all() and np.allclose(iv2.width, 0)


def test_band_uses_predicted_band_and_falls_back():
    cal = _cal()
    iv = interval(_test(), cal, "band", 0.2, {**CFG, "band_min_tools": 50})
    assert (iv.flag == "band_fallback").all()
    assert np.allclose(iv.q, interval(_test(), cal, "abs", 0.2, CFG).q)
    iv2 = interval(_test(), cal, "band", 0.2, CFG)
    assert (iv2.flag == "").any()


def test_cv_plus_index_zero_gives_infinite_lower_bound():
    cal = _cal()
    test = _test()
    on_test = pd.concat([test.assign(unit=f"T{t}", pred=test.pred + t) for t in range(1, 9)])
    lo, hi, k_lo, k_hi, n = cv_plus(test, cal, on_test, 0.1, clip=False)
    assert (k_lo, k_hi, n) == (0, 9, 8)  # floor(0.9) = 0, ceil(8.1) = 9 > 8
    assert np.isneginf(lo).all() and np.isposinf(hi).all()
    lo, hi, k_lo, k_hi, n = cv_plus(test, cal, on_test, 0.2, clip=False)
    assert (k_lo, k_hi) == (1, 8) and np.isfinite(lo).all() and np.isfinite(hi).all()
    # endpoints use each nested model's own prediction, not the final point estimate
    r = (cal.wear - cal.pred).abs().groupby(cal.tool).max().to_numpy()
    mu = np.array([test.pred.iloc[0] + t for t in range(1, 9)])
    assert lo[0] == pytest.approx(np.sort(mu - r)[0]) and hi[0] == pytest.approx(np.sort(mu + r)[7])
    iv = interval(test, cal, "cv_plus_clipped", 0.1, CFG, on_test)
    assert np.isfinite(iv.width).all() and (iv.flag == "clipped_variant").all()
    iv = interval(test, cal, "cv_plus", 0.1, CFG, on_test)
    assert (iv.flag == "infinite").all()


def test_kth_score_and_coverage_table():
    q, k, n, capped = kth_score(np.array([3.0, 1.0, 2.0]), 0.5)
    assert (q, k, n, capped) == (2.0, 2, 3, False)
    iv = pd.DataFrame(
        {
            "g": "a",
            "tool": [1, 1, 2, 2],
            "wear": [1, 5, 1, 1.0],
            "lower": [0, 0, 0, -np.inf],
            "upper": [2, 2, 2, np.inf],
        }
    )
    iv["width"] = iv.upper - iv.lower
    c = coverage_table(iv, ["g"]).iloc[0]
    assert c.layer_coverage == 0.75 and c.tool_coverage == 0.5
    assert c.infinite_share == 0.25 and c.width_mean == 2.0
    b = bootstrap_coverage(iv, 200, 0)
    assert b["n_tools"] == 2 and 0.5 <= b["coverage_lo"] <= b["coverage_hi"] <= 1.0


def test_qrf_quantiles_match_bruteforce():
    rng = np.random.default_rng(1)
    leaves_tr = rng.integers(0, 4, size=(40, 3))
    leaves_te = leaves_tr[:5].copy()
    y = rng.normal(50, 10, 40)
    got = qrf_quantiles(leaves_tr, leaves_te, y, [0.1, 0.5, 0.9])
    for i in range(5):
        w = np.zeros(40)
        for t in range(3):
            same = leaves_tr[:, t] == leaves_te[i, t]
            w[same] += 1 / same.sum() / 3
        o = np.argsort(y, kind="stable")
        cw = np.cumsum(w[o])
        for j, q in enumerate([0.1, 0.5, 0.9]):
            assert got[i, j] == pytest.approx(y[o][np.searchsorted(cw, q - 1e-12)])


def test_simulate_tool_counts_missed_and_unnecessary():
    tool = pd.DataFrame({"c": [100, 200, 300, 400, 500.0], "wear": [60, 80, 95, 105, 120.0]})
    early = simulate_tool(tool, np.array([70, 90, 101, 110, 130.0]), 100)
    assert early["missed_worn_layers"] == 0 and early["unnecessary_inspections"] == 1
    assert early["lead_time_s"] == pytest.approx((300 + 5 / 10 * 100) - (200 + 10 / 11 * 100))
    late = simulate_tool(tool, tool.wear.to_numpy() - 15, 100)
    assert late["missed_worn_layers"] == 1 and late["unnecessary_inspections"] == 0
    never = simulate_tool(tool, np.zeros(5), 100)
    assert not never["flagged"] and math.isnan(never["lead_time_s"]) and never["missed_worn_layers"] == 2
    always = simulate_tool(tool, np.full(5, np.inf), 100)
    assert always["unnecessary_inspections"] == 3 and always["t_flag_s"] == 100


def test_machine_alarm_is_a_share_of_first_layer_runs():
    assert machine_alarm(np.array([1, 2, 3, 4.0]), 2.5, 0.5)
    assert not machine_alarm(np.array([1, 2, 3, 4.0]), 3.5, 0.5)


def test_nested_jobs_never_train_on_test_or_calibration_tools():
    feats = pd.DataFrame(
        {"tool": np.repeat(np.arange(1, 10), 2), "machine": np.repeat([1, 1, 1, 2, 2, 2, 3, 3, 3], 2)}
    )
    jobs = jobs_for(feats)
    assert len(jobs) == 9 + 72 + 3 + 18 + 6
    for j in jobs:
        assert not set(j["train"]) & set(j["test"]) and not set(j["train"]) & set(j["cal"])
        if j["protocol"] == "leave_one_machine_out":
            test_machine = int(j["fold"][1])
            assert not {(t - 1) // 3 + 1 for t in j["train"]} & {test_machine}
