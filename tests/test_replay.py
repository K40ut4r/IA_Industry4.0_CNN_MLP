"""Replay controller and evidence store. Needs the platform artifacts (skipped otherwise, as in CI)."""

import ast
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from machinaiq.analysis.intervals import simulate_tool
from machinaiq.config import PROJECT_ROOT
from machinaiq.serving.replay import ReplayController, ReplayError
from machinaiq.serving.store import EvidenceStore
from tests.platform_guard import requires_platform

ROOT = PROJECT_ROOT
pytestmark = requires_platform
VOLATILE = {"replay_id", "created_at", "inspection_id", "event_id"}
TABLES = ("run_predictions", "layer_results", "inspections", "reference_labels", "events")


def _full(sid, store=None, **cfg):
    store = store or EvidenceStore()
    ctl = ReplayController(sid, store)
    ctl.start(cfg)
    ctl.run_to_end()
    return ctl


def _dump(store, rid):
    return {
        t: [{k: v for k, v in r.items() if k not in VOLATILE} for r in store.rows(t, rid)] for t in TABLES
    }


@pytest.fixture(scope="module")
def t8():
    return _full("LOTO-T8")


@pytest.fixture(scope="module")
def m3():
    return _full("LOMO-M3", calibration_tool=7)


def test_engine_never_imports_the_label_module():
    for mod in ("engine", "decision"):
        tree = ast.parse(Path(ROOT, "src", "machinaiq", "serving", f"{mod}.py").read_text(encoding="utf-8"))
        names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert "machinaiq.serving.reference" not in names


def test_chronological_order_and_layer_boundaries(m3):
    s, rid = m3.store, m3.replay_id
    runs = pd.DataFrame(s.rows("run_predictions", rid))
    layers = pd.DataFrame(s.rows("layer_results", rid))
    assert list(pd.unique(runs.tool)) == [7, 8, 9]  # calibration tool first, then ascending
    assert runs.step.tolist() == list(range(len(runs)))  # one run per step
    for _, g in runs.groupby("tool"):
        assert g.run.is_monotonic_increasing and g.layer.is_monotonic_increasing
    assert not runs.filename.duplicated().any()
    assert set(runs.interval_status) == {"awaiting_completed_layer"}  # no interval before completion
    last = runs.groupby(["tool", "layer"]).step.max()
    count = runs.groupby(["tool", "layer"]).size()
    for _, r in layers.iterrows():
        assert r.step == last[(r.tool, r.layer)] + 1  # decided when the next run (or the end) arrives
        assert r.n_runs == count[(r.tool, r.layer)]
    assert len(layers) == len(count)
    refs = pd.DataFrame(s.rows("reference_labels", rid))
    assert (refs.step.to_numpy() == layers.step.to_numpy()).all()  # labels only after the decision


def test_unfamiliar_machine_runs_the_calibration_state_machine(m3):
    s, rid = m3.store, m3.replay_id
    ev = [e["type"] for e in s.rows("events", rid)]
    assert ev[:2] == ["replay_started", "tool_started"]
    assert (
        ev.index("familiarity_decided") < ev.index("calibration_started") < ev.index("calibration_completed")
    )
    insp = pd.DataFrame(s.rows("inspections", rid))
    cal = insp[insp.kind == "calibration"]
    assert cal.tool.unique().tolist() == [7] and cal.layer.tolist() == list(range(8))
    assert set(cal.source) == {"simulated_from_dataset"}
    layers = pd.DataFrame(s.rows("layer_results", rid))
    assert set(layers.familiarity) == {"unfamiliar"}
    assert layers.calibration_status.iloc[-1] == "calibrated"
    assert m3.status()["calibration"]["offset_um"] is not None


def _policy(store, rid):
    lay = pd.DataFrame(store.rows("layer_results", rid))
    ref = pd.DataFrame(store.rows("reference_labels", rid))
    lay = lay.merge(ref[["tool", "layer", "wear_um"]], on=["tool", "layer"])
    return {
        int(t): simulate_tool(g.rename(columns={"wear_um": "wear"}), g.decision_value_um.to_numpy(), 100.0)
        for t, g in lay.groupby("tool")
    }


@pytest.mark.parametrize("which", ["t8", "m3"])
def test_full_replay_reproduces_e10_policy(which, request):
    ctl = request.getfixturevalue(which)
    cases = pd.read_csv(ROOT / "reports" / "e10" / "policy_cases.csv")
    sc = ctl.scenario
    ref = cases[
        (cases.protocol == sc["protocol"])
        & (cases.fold == sc["fold"])
        & (cases.policy == "interval:abs")
        & (cases.alpha == 0.1)
        & (cases.selection == "e6_cv_tools")
        & (cases.margin == 0.0)
        & (cases.cal_tool == ctl.config["calibration_tool"])
    ].set_index("tool")
    got = _policy(ctl.store, ctl.replay_id)
    assert set(got) == set(ref.index)
    for tool, g in got.items():
        assert g["missed_worn_layers"] == ref.loc[tool, "missed_worn_layers"]
        assert g["unnecessary_inspections"] == ref.loc[tool, "unnecessary_inspections"]
        assert g["t_flag_s"] == pytest.approx(ref.loc[tool, "t_flag_s"], abs=1e-3)


def test_replay_is_deterministic(t8):
    again = _full("LOTO-T8")
    assert _dump(again.store, again.replay_id) == _dump(t8.store, t8.replay_id)


def test_resume_verifies_and_continues_identically(t8):
    store = EvidenceStore()
    ctl = ReplayController("LOTO-T8", store)
    rid = ctl.start()
    ctl.step(300)
    resumed = ReplayController.resume(store, rid)
    assert resumed.cursor == 300 and resumed.state.familiarity == "familiar"
    resumed.run_to_end()
    assert _dump(store, rid) == _dump(t8.store, t8.replay_id)


def test_resume_refuses_tampered_evidence():
    store = EvidenceStore()
    ctl = ReplayController("LOTO-T8", store)
    rid = ctl.start()
    ctl.step(40)
    store.db.execute("UPDATE run_predictions SET run_estimate_um = run_estimate_um + 1 WHERE step = 5")
    with pytest.raises(ReplayError, match="differs"):
        ReplayController.resume(store, rid)


def test_no_run_is_processed_twice_and_reset_starts_over(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.sqlite")
    ctl = ReplayController("LOTO-T8", store)
    rid = ctl.start()
    ctl.step(35)
    with pytest.raises(ReplayError, match="running"):
        ReplayController("LOTO-T8", store).start()  # one running replay per scenario
    row = {k: v for k, v in store.rows("run_predictions", rid)[0].items() if k not in ("replay_id", "step")}
    with pytest.raises(sqlite3.IntegrityError):
        store.add_run(rid, 999, row)  # the same run cannot be stored twice in a replay
    with pytest.raises(RuntimeError, match="cursor"):
        store.advance(rid, 3)  # a stale writer cannot move the cursor
    first = _dump(store, rid)
    ctl.reset("test")
    with pytest.raises(ReplayError):
        ctl.step()
    assert ctl.state.calibration.status == "invalidated"
    assert _dump(store, rid)["run_predictions"] == first["run_predictions"]  # history kept
    ctl2 = ReplayController("LOTO-T8", store)
    rid2 = ctl2.start()
    assert rid2 != rid and ctl2.cursor == 0
    rec = ctl2.step(1)[0]
    assert rec.runs[0]["filename"] == first["run_predictions"][0]["filename"]


def test_step_after_finish_and_bad_config(t8):
    with pytest.raises(ReplayError, match="finished"):
        t8.step()
    for bad in ({"margin_um": 5.0}, {"method": "cv_plus"}, {"calibration_tool": 1}, {"path": "x"}):
        with pytest.raises(ReplayError):
            ReplayController("LOTO-T8", EvidenceStore()).start(bad)


def test_raw_features_replay_matches_precomputed(real_raw):
    a = ReplayController("LOMO-M3", EvidenceStore(), raw=real_raw)
    a.start({"feature_source": "raw", "calibration_tool": 7})
    b = ReplayController("LOMO-M3", EvidenceStore())
    b.start({"calibration_tool": 7})
    ra = [r.runs[0]["run_estimate_um"] for r in a.step(31)]
    rb = [r.runs[0]["run_estimate_um"] for r in b.step(31)]
    assert np.abs(np.array(ra) - np.array(rb)).max() <= 1e-9
