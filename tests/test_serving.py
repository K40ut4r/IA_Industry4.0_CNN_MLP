"""Unit tests of the serving layer that need neither the dataset nor the artifacts."""

import json

import h5py
import joblib
import numpy as np
import pandas as pd
import pytest

from machinaiq.serving.contract import check_scenario, scenarios
from machinaiq.serving.decision import (
    MachineState,
    Measurement,
    StateError,
    decide,
    pending_decision,
)
from machinaiq.serving.engine import ArtifactError, load_bundle, load_run_index, read_signals

POLICY = {"threshold_um": 100.0}
FAM_UNFAMILIAR = {"state": "unfamiliar", "runs": 29, "runs_above": 29, "threshold_mode": "cv_tools"}
FAM_FAMILIAR = {"state": "familiar", "runs": 29, "runs_above": 0, "threshold_mode": "cv_tools"}


def _iv(lo, up):
    return {"lower_um": lo, "upper_um": up, "method": "abs", "calibration_source": "cross_machine"}


def _feats():
    machine = {t: (t - 1) // 3 + 1 for t in range(1, 10)}
    return pd.DataFrame(
        {"tool": np.repeat(range(1, 10), 4), "machine": [machine[t] for t in np.repeat(range(1, 10), 4)]}
    )


def test_twelve_scenarios_never_train_on_what_they_replay():
    sc = scenarios(_feats())
    assert [s.scenario_id for s in sc] == ["LOMO-M1", "LOMO-M2", "LOMO-M3"] + [
        f"LOTO-T{t}" for t in range(1, 10)
    ]
    for s in sc:
        check_scenario(s)
        assert s.replay_tool_order == s.held_out_tools == s.calibration_tool_options
    m3 = sc[2]
    assert m3.train_machines == [1, 2] and m3.held_out_tools == [7, 8, 9] and m3.fold_index == 2
    t7 = sc[3 + 6]
    assert t7.held_out_tools == [7] and t7.train_machines == [1, 2, 3] and t7.fold_index == 6


def _calibrating_state(required=3):
    st = MachineState(machine=3, protocol="leave_one_machine_out")
    st.set_familiarity(FAM_UNFAMILIAR, calibration_tool=7, tool_layers=[0, 1, 2, 3, 4], required=required)
    return st


def test_calibration_state_machine_reuses_e8_offset():
    st = _calibrating_state()
    cal = st.calibration
    assert cal.status == "collecting_measurements" and cal.expected_layers == [0, 1, 2]
    assert cal.due(7, 0) and not cal.due(8, 0) and not cal.due(7, 3)
    with pytest.raises(StateError):
        cal.add(Measurement(7, 1, 50.0, "simulated_from_dataset", 60.0, 100.0))  # out of order
    with pytest.raises(StateError):
        cal.add(Measurement(8, 0, 50.0, "simulated_from_dataset", 60.0, 100.0))  # wrong tool
    with pytest.raises(StateError):
        Measurement(7, 0, 50.0, "guess", 60.0, 100.0)  # unknown source
    for layer, (vb, pred) in enumerate([(40, 50), (50, 58), (60, 72)]):
        cal.add(Measurement(7, layer, vb, "simulated_from_dataset", pred, 100.0 * layer))
    assert cal.status == "calibrated"
    assert cal.offset_um == pytest.approx(np.mean([40 - 50, 50 - 58, 60 - 72]))
    assert cal.eligible(8, 0) == "e8_target_tool"
    assert cal.eligible(7, 1) is None and cal.eligible(7, 3) == "e10_policy_extension"
    assert cal.evidence()["validity"].startswith("replay: simulated")
    with pytest.raises(StateError):
        cal.add(Measurement(7, 3, 70.0, "simulated_from_dataset", 80.0, 300.0))


def test_operator_entries_are_not_presented_as_e8_replay():
    st = _calibrating_state(required=2)
    st.calibration.add(Measurement(7, 0, 40, "simulated_from_dataset", 50, 0))
    st.calibration.add(Measurement(7, 1, 50, "operator_entered", 58, 100))
    ev = st.calibration.evidence()
    assert ev["sources"] == ["operator_entered", "simulated_from_dataset"]
    assert "not equivalent to the E8" in ev["validity"]


def test_insufficient_and_invalidated_states():
    st = _calibrating_state()
    st.calibration.mark_insufficient("calibration tool ended before 3 layers")
    assert st.calibration.status == "insufficient_measurements"
    st.calibration.invalidate("scenario reset")
    assert st.calibration.status == "invalidated" and st.calibration.offset_um is None
    with pytest.raises(StateError):
        st.set_familiarity(FAM_FAMILIAR, 7, [0], 3)  # familiarity is decided only once


def _codes(d):
    return [r["code"] for r in d.reasons]


def test_incomplete_layer_has_no_interval_and_no_decision():
    d = pending_decision(100.0, "pending")
    assert d.action is None and d.interval is None and d.status == "awaiting_completed_layer"
    assert _codes(d) == ["LAYER_INCOMPLETE", "FAMILIARITY_PENDING"]
    st = MachineState(machine=1, protocol="leave_one_tool_out")
    with pytest.raises(StateError):
        decide(1, 0, 50.0, _iv(30, 70), st, POLICY)


def test_reasons_are_separate_codes():
    st = _calibrating_state()
    d = decide(7, 0, 80.0, _iv(30, 130), st, POLICY)
    assert d.action == "calibration_inspection" and d.rule_fired
    assert _codes(d) == [
        "UNFAMILIAR_MACHINE",
        "CALIBRATION_INCOMPLETE",
        "CALIBRATION_INSPECTION_DUE",
        "UPPER_BOUND_AT_THRESHOLD",
    ]
    d = decide(8, 0, 80.0, _iv(30, 90), st, POLICY)  # another tool, before calibration: no inspection due
    assert d.action == "continue_monitoring" and "BELOW_THRESHOLD" in _codes(d)
    fam = MachineState(machine=1, protocol="leave_one_tool_out")
    fam.set_familiarity(FAM_FAMILIAR, 1, [0], 8)
    d = decide(1, 5, 105.0, _iv(101, 160), fam, POLICY)
    assert d.action == "inspect_now"
    assert _codes(d) == [
        "UPPER_BOUND_AT_THRESHOLD",
        "LOWER_BOUND_AT_THRESHOLD",
        "POINT_ESTIMATE_AT_THRESHOLD",
    ]
    d = decide(1, 5, 80.0, _iv(70, 95), fam, POLICY, margin_um=10.0)
    assert d.threshold_um == 90.0 and d.action == "inspect_now"


def test_offset_shifts_estimate_and_interval_without_narrowing():
    st = _calibrating_state(required=1)
    st.calibration.add(Measurement(7, 0, 40.0, "simulated_from_dataset", 60.0, 0.0))  # offset -20
    d = decide(8, 2, 90.0, _iv(40, 140), st, POLICY)
    assert d.correction["offset_um"] == pytest.approx(-20.0)
    assert d.estimate_um == pytest.approx(70.0)
    assert (d.interval["lower_um"], d.interval["upper_um"]) == pytest.approx((20.0, 120.0))
    assert "OFFSET_APPLIED" in _codes(d) and "CALIBRATION_INCOMPLETE" not in _codes(d)


def test_bundle_loading_refuses_altered_files(tmp_path):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "reports" / "platform").mkdir(parents=True)
    scen = {"scenario_id": "LOTO-T1"}
    path = tmp_path / "artifacts" / "LOTO-T1.joblib"
    joblib.dump({"scenario": scen}, path)
    import hashlib

    good = hashlib.sha256(path.read_bytes()).hexdigest()
    idx = tmp_path / "artifacts" / "run_index.parquet"
    pd.DataFrame({"filename": ["a"], "tool": [1], "wear": [3]}).to_parquet(idx)
    manifest = {
        "scenarios": [{"scenario": scen, "bundle": {"path": "artifacts/LOTO-T1.joblib", "sha256": good}}],
        "run_index": {
            "path": "artifacts/run_index.parquet",
            "sha256": hashlib.sha256(idx.read_bytes()).hexdigest(),
        },
    }
    (tmp_path / "reports" / "platform" / "manifest.json").write_text(json.dumps(manifest))
    assert load_bundle("LOTO-T1", tmp_path)["scenario"] == scen
    with pytest.raises(ArtifactError):
        load_bundle("LOTO-T9", tmp_path)
    with pytest.raises(ArtifactError, match="labels"):
        load_run_index(tmp_path)  # an index carrying wear labels is refused
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ArtifactError, match="hash"):
        load_bundle("LOTO-T1", tmp_path)


def test_read_signals_drops_the_label_group(fake_raw):
    path = next(fake_raw.glob("*.h5"))
    with h5py.File(path) as f:
        assert "wear" in f["labels"]
    run = read_signals(path)
    assert run.labels == {} and run.sensor and run.machine
