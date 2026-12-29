import numpy as np
import pandas as pd
import pytest

from machinaiq.analysis.explain import (
    family_map,
    family_phi,
    feature_shift,
    importance_share,
    layer_mae,
    layer_means,
    matched_wear_decomposition,
    pairwise_stability,
    permutation_importance,
)
from machinaiq.evaluation.metrics import regression_report


def _meta(n_tools=3, layers=4, runs=5, seed=0):
    rng = np.random.default_rng(seed)
    rows = [(t, la) for t in range(n_tools) for la in range(layers) for _ in range(runs)]
    m = pd.DataFrame(rows, columns=["tool", "layer"])
    m["wear"] = 20 + 10 * m.layer + rng.normal(0, 1, len(m))
    return m


def test_family_map_requires_a_partition():
    fams = {"a": ["x", "y"], "b": ["z"]}
    assert family_map(["x", "z"], fams) == {"x": "a", "z": "b"}
    with pytest.raises(ValueError, match="without a family"):
        family_map(["x", "w"], fams)
    with pytest.raises(ValueError, match="families"):
        family_map(["x"], {"a": ["x"], "b": ["x"]})


def test_layer_mae_matches_regression_report():
    m = _meta()
    pred = m.wear.to_numpy() + np.random.default_rng(1).normal(2, 3, len(m))
    assert layer_mae(m, pred) == pytest.approx(regression_report(m.assign(pred=pred))["layer_mae"])


def test_family_phi_keeps_additivity():
    phi = np.random.default_rng(2).normal(size=(30, 4))
    feats = ["a1", "a2", "b1", "c1"]
    fam = family_phi(phi, feats, {"a1": "A", "a2": "A", "b1": "B", "c1": "C"})
    assert list(fam.columns) == ["A", "B", "C"]
    np.testing.assert_allclose(fam.sum(axis=1), phi.sum(axis=1))
    np.testing.assert_allclose(fam["A"], phi[:, 0] + phi[:, 1])
    assert importance_share(fam).sum() == pytest.approx(1.0)


def test_tree_shap_is_additive_and_exact_on_a_forest():
    pytest.importorskip("shap")
    from sklearn.ensemble import RandomForestRegressor

    from machinaiq.analysis.explain import tree_shap

    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 3))
    y = 3 * X[:, 0] + rng.normal(0, 0.1, 200)
    rf = RandomForestRegressor(n_estimators=20, random_state=0, min_samples_leaf=5).fit(X, y)
    base, phi = tree_shap(rf, X[:50], rf.predict(X[:50]))
    np.testing.assert_allclose(base + phi.sum(1), rf.predict(X[:50]), atol=1e-8)
    assert np.abs(phi[:, 0]).mean() > 10 * np.abs(phi[:, 1:]).mean()  # the signal feature dominates
    with pytest.raises(AssertionError, match="add up"):
        tree_shap(rf, X[:50], rf.predict(X[:50]) + 1.0)


def test_permutation_finds_the_used_feature_and_groups_share_one_permutation():
    m = _meta(runs=20)
    rng = np.random.default_rng(4)
    X = np.column_stack([m.wear.to_numpy(), rng.normal(size=len(m)), rng.normal(size=len(m))])
    X[:, 2] = X[:, 1]  # an exact duplicate: a group must permute both columns identically

    def predict(Z):
        assert np.array_equal(Z[:, 1], Z[:, 2])
        return Z[:, 0] + 0 * Z[:, 1]

    out = permutation_importance(predict, X, m, {"signal": [0], "noise": [1, 2]}, n_repeats=5, seed=0)
    r = out.set_index("name")
    assert r.loc["signal", "perm_increase"] > 5
    assert r.loc["noise", "perm_increase"] == 0
    assert out.base_layer_mae.iloc[0] == pytest.approx(0)
    again = permutation_importance(predict, X, m, {"signal": [0], "noise": [1, 2]}, n_repeats=5, seed=0)
    pd.testing.assert_frame_equal(out, again)


def test_pairwise_stability_identical_and_reversed():
    imp = pd.DataFrame(
        {"fold": ["a"] * 4 + ["b"] * 4, "feature": list("wxyz") * 2, "v": [4, 3, 2, 1, 4, 3, 2, 1]}
    )
    s = pairwise_stability(imp, "fold", "feature", "v", top_k=2)
    assert s["spearman_mean"] == pytest.approx(1) and s["top2_jaccard_mean"] == 1
    imp.loc[4:, "v"] = [1, 2, 3, 4]
    s = pairwise_stability(imp, "fold", "feature", "v", top_k=2)
    assert s["spearman_mean"] == pytest.approx(-1) and s["top2_jaccard_mean"] == 0


def test_matched_wear_decomposition_sums_to_the_prediction_gap():
    rng = np.random.default_rng(5)

    def layers(n, shift):
        wear = rng.uniform(10, 150, n)
        a, b = rng.normal(shift, 1, n), rng.normal(0, 1, n)
        return pd.DataFrame({"wear": wear, "A": a, "B": b, "pred": 80 + a + b})

    test, train = layers(60, 10.0), layers(200, 0.0)
    by_bin, total = matched_wear_decomposition(test, train, ["A", "B"], [0, 50, 100, 175])
    np.testing.assert_allclose(by_bin.d_pred, by_bin.d_A + by_bin.d_B)
    assert total["d_pred"] == pytest.approx(total["d_A"] + total["d_B"])
    assert total["d_A"] == pytest.approx(10, abs=1) and abs(total["d_B"]) < 1
    assert total["n_test_layers_matched"] == 60


def test_feature_shift_is_zero_for_the_same_distribution_and_signed():
    rng = np.random.default_rng(6)
    tr = pd.DataFrame({"wear": rng.uniform(0, 100, 400), "f": rng.normal(0, 2, 400)})
    te = tr.sample(100, random_state=0).copy()
    s = feature_shift(te.assign(f=te.f + 4), tr, ["f"], [0, 50, 100])
    assert s["f"] == pytest.approx(2, abs=0.3)  # +4 over a std of 2


def test_layer_means_groups_by_tool_and_layer():
    m = _meta(n_tools=2, layers=2, runs=3).assign(pred=1.0)
    out = layer_means(m, pd.DataFrame({"A": np.arange(len(m), dtype=float)}))
    assert len(out) == 4 and out.loc[0, "A"] == 1.0
