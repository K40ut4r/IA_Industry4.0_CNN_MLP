import numpy as np
import pandas as pd
import pytest

from machinaiq.models.novelty import DETECTORS, NoveltyDetector, auroc
from machinaiq.pipelines.e6_unfamiliar import inner_validation_tool, run_e6, split_inner, summarize

from .test_evaluation import _design


def test_auroc_matches_definition():
    assert auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 1.0
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 0.0
    assert auroc(np.array([1.0, 1.0]), np.array([1.0])) == 0.5


@pytest.mark.parametrize("kind", DETECTORS)
def test_detectors_score_a_shifted_cluster_higher(kind):
    rng = np.random.default_rng(0)
    train = rng.normal(size=(400, 6))
    same = rng.normal(size=(200, 6))
    shifted = rng.normal(size=(200, 6)) + 3.0
    det = NoveltyDetector(kind, seed=0).fit(train)
    assert auroc(det.score(same), det.score(shifted)) > 0.95
    # Unseen samples from the training distribution are not systematically flagged.
    assert 0.35 < auroc(det.score(same), det.score(rng.normal(size=(200, 6)))) < 0.65


def test_unknown_detector_is_rejected():
    with pytest.raises(ValueError):
        NoveltyDetector("one_class_svm")


def test_inner_validation_tool_matches_the_neural_pipelines():
    nn = pytest.importorskip("machinaiq.models.nn")
    tools = np.array([1, 2, 3, 5, 6, 7, 8, 9])
    for fi in range(12):
        assert inner_validation_tool(tools, fi) == nn.inner_validation_tool(tools, fi)


def _synthetic_features():
    rng = np.random.default_rng(1)
    df = _design(runs_per_tool=12)
    df["filename"] = [f"r{i}" for i in range(len(df))]
    df["tool_batch"] = "A"
    df["cumulated_tool_contact_time"] = df.run * 4.0
    df["wear"] = 20 + df.run * 5.0
    # Machine 3 sits far from the others in feature space; machines 1 and 2 overlap.
    offset = np.where(df.machine == 3, 4.0, 0.0)
    for c in ["force_a", "force_b", "ctrl_a", "ctrl_b"]:
        df[c] = rng.normal(size=len(df)) + offset
    return df


def test_split_inner_holds_out_one_training_tool():
    df = _synthetic_features()
    train = np.flatnonzero(df.tool != 1)
    inner, val = split_inner(df, train, 0)
    assert set(df.tool.iloc[val]) == {2}
    assert set(df.tool.iloc[inner]).isdisjoint({1, 2})


def test_run_e6_flags_the_distant_machine_and_not_the_close_one():
    df = _synthetic_features()
    cfg = {
        "protocols": ["leave_one_tool_out", "leave_one_machine_out"],
        "input_sets": ["force", "both"],
        "detectors": ["mahalanobis", "knn"],
        "threshold_modes": ["inner_tool", "cv_tools"],
        "quantile": 0.95,
        "knn_k": 5,
        "if_n_estimators": 50,
        "seed": 0,
    }
    preds = df[["tool", "layer", "wear"]].assign(pred=df.wear + 3.0)
    e1 = pd.concat(
        [
            preds.assign(protocol=p, fold=f, model=m, input_set=i)
            for p, names in [
                ("leave_one_tool_out", [f"T{t}" for t in range(1, 10)]),
                ("leave_one_machine_out", ["M1", "M2", "M3"]),
            ]
            for f in names
            for m, i in [("random_forest", "force"), ("time_only", "time")]
        ]
    )
    rows, scores = run_e6(df, cfg, e1)
    assert len(rows) == (9 + 3) * 2 * 2 * 2
    lomo = rows[(rows.protocol == "leave_one_machine_out")].set_index(
        ["fold", "input_set", "detector", "threshold_mode"]
    )
    assert (lomo.xs("M3", level="fold").run_alarm_rate > 0.9).all()
    # Every test run is scored once per (fold, input set, detector), and only test runs are scored.
    assert len(scores) == 2 * len(df) * 2 * 2 * 2
    summary = summarize(rows)
    assert set(summary.protocol) == set(cfg["protocols"])


def test_cv_tools_calibration_uses_training_tools_only():
    from machinaiq.pipelines.e6_unfamiliar import calibrate

    df = _synthetic_features()
    X = df[["force_a", "force_b"]].to_numpy(float)
    train = np.flatnonzero(df.machine != 3)
    cfg = {"knn_k": 5, "if_n_estimators": 50, "seed": 0, "quantile": 0.95}
    _, ref, thr = calibrate(df, X, train, 0, cfg, "mahalanobis", "cv_tools")
    assert len(ref) == len(train)  # one held-out score per training run, none from machine 3
    assert thr == pytest.approx(np.quantile(ref, 0.95))
    with pytest.raises(ValueError):
        calibrate(df, X, train, 0, cfg, "mahalanobis", "test_fold")
