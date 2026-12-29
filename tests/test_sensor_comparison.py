import numpy as np
import pandas as pd
import pytest

from machinaiq.analysis.sensor_comparison import (
    best_per_fold,
    config_summary,
    input_set_flip_rates,
    paired_input_sets,
    score_configurations,
)

REFS = {"p": ["time_only", "time"]}


def _fm():
    rows = []
    mae = {
        ("rf", "force"): [5, 6, 7],
        ("rf", "both"): [6, 5, 9],
        ("rf", "controller"): [20, 30, 40],
        ("time_only", "time"): [6, 6, 6],
    }
    for (m, i), vals in mae.items():
        for f, v in zip(["A", "B", "C"], vals, strict=True):
            rows.append(
                {
                    "protocol": "p",
                    "fold": f,
                    "model": m,
                    "input_set": i,
                    "layer_mae": float(v),
                    "eol_layer_mae": 2.0 * v,
                    "layer_bias": -v / 2,
                    "n_train": 100,
                }
            )
    return pd.DataFrame(rows)


def test_config_summary_counts_folds_beating_the_reference():
    s = config_summary(_fm(), REFS).set_index(["model", "input_set"])
    r = s.loc[("rf", "force")]
    assert r.layer_mae_mean == pytest.approx(6) and r.layer_mae_worst == 7 and r.worst_fold == "C"
    assert r.folds_beating_time_ref == 1 and r.abs_bias_mean == pytest.approx(3)
    assert s.loc[("rf", "controller"), "folds_beating_time_ref"] == 0
    assert s.loc[("rf", "force"), "rank_in_protocol"] == 1


def test_paired_input_sets_is_fold_by_fold():
    d = paired_input_sets(_fm(), ["force", "both", "controller"], ["layer_mae"])
    r = d[(d.a == "force") & (d.b == "both")].iloc[0]
    assert r.folds == 3 and r.a_wins == 2 and r.diff_mean == pytest.approx((-1 + 1 - 2) / 3)
    assert r.diff_min == -2 and r.diff_max == 1


def test_best_per_fold_and_margin():
    b = best_per_fold(_fm(), ["force", "both", "controller"]).set_index("fold")
    assert b.loc["B", "best_input_set"] == "both" and b.loc["B", "margin_to_second"] == 1
    assert b.loc["C", "best_input_set"] == "force" and b.loc["C", "mae_controller"] == 40


def test_flip_rates_against_draws():
    fm = _fm()
    sub = fm[fm.model == "rf"]
    draws = []
    for k in range(4):  # two draws keep the order, two reverse force vs both
        d = sub.assign(scenario="s", sigma=1.0, draw=k).copy()
        if k >= 2:
            d.loc[d.input_set == "force", "layer_mae"] += 10
        draws.append(d)
    f = input_set_flip_rates(pd.concat(draws), sub, ["force", "both"]).iloc[0]
    assert f.flip_rate == pytest.approx(0.5) and f.diff_original == pytest.approx(-2 / 3)


def test_scorecard_ranks_on_every_criterion():
    s = config_summary(_fm(), REFS)
    s = s[s.model == "rf"]
    crit = [
        {"name": "mae", "protocol": "p", "column": "layer_mae_mean"},
        {"name": "worst", "protocol": "p", "column": "layer_mae_worst"},
    ]
    sc = score_configurations(s, crit)
    assert sc.iloc[0].input_set == "force" and sc.iloc[0].rank_sum == 2
    assert np.isclose(sc.set_index("input_set").loc["controller", "mae"], 30)
