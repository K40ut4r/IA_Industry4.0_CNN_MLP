"""Replay isolation: concurrent scenarios, resets, browser refreshes and two dashboard sessions."""

import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from tests.platform_guard import requires_platform  # noqa: E402
from tests.test_api import Server  # noqa: E402

pytestmark = requires_platform


def _evidence(srv, rid):
    out = {}
    for path in ("runs", "layers", "evaluation"):
        _, rows, _ = srv.call("GET", f"/replays/{rid}/{path}?limit=1000")
        rows = rows["layers"] if path == "evaluation" else rows
        out[path] = [{k: v for k, v in r.items() if k != "replay_id"} for r in rows]
    _, ev, _ = srv.call("GET", f"/replays/{rid}/events?limit=1000")
    out["events"] = [(e["step"], e["type"]) for e in ev]
    return out


def _solo(tmp_path, sid, **cfg):
    srv = Server(tmp_path / f"solo-{sid}.sqlite")
    try:
        _, st, _ = srv.call("POST", "/replay/start", {"scenario_id": sid, "config": cfg})
        while (
            srv.call("POST", "/replay/step", {"scenario_id": sid, "n": 500})[1]["status"]["status"]
            == "running"
        ):
            pass
        return _evidence(srv, st["replay_id"])
    finally:
        srv.stop()


def test_interleaved_scenarios_and_resets_do_not_mix(tmp_path):
    base_m3 = _solo(tmp_path, "LOMO-M3", calibration_tool=7)
    base_t8 = _solo(tmp_path, "LOTO-T8")
    srv = Server(tmp_path / "shared.sqlite")
    try:
        _, m3, _ = srv.call(
            "POST", "/replay/start", {"scenario_id": "LOMO-M3", "config": {"calibration_tool": 7}}
        )
        _, t8, _ = srv.call("POST", "/replay/start", {"scenario_id": "LOTO-T8"})
        # interleave, and reset/restart M3 midway: T8 must not notice
        for _ in range(4):
            srv.call("POST", "/replay/step", {"scenario_id": "LOMO-M3", "n": 60})
            srv.call("POST", "/replay/step", {"scenario_id": "LOTO-T8", "n": 45})
        before_reset = _evidence(srv, m3["replay_id"])
        _, t8_status, _ = srv.call("GET", "/replay/status?scenario_id=LOTO-T8")
        srv.call("POST", "/replay/reset", {"scenario_id": "LOMO-M3", "expected_replay_id": m3["replay_id"]})
        assert srv.call("GET", "/replay/status?scenario_id=LOTO-T8")[1] == t8_status
        assert _evidence(srv, m3["replay_id"])["runs"] == before_reset["runs"]  # history kept
        _, m3b, _ = srv.call(
            "POST", "/replay/start", {"scenario_id": "LOMO-M3", "config": {"calibration_tool": 7}}
        )
        assert m3b["calibration"]["status"] == "not_required" and m3b["familiarity"] == "pending"
        running = {"LOMO-M3", "LOTO-T8"}
        while running:  # finish both, still interleaved
            for sid in sorted(running):
                body = srv.call("POST", "/replay/step", {"scenario_id": sid, "n": 250})[1]
                if body["status"]["status"] != "running":
                    running.discard(sid)
        assert _evidence(srv, m3b["replay_id"]) == base_m3
        assert _evidence(srv, t8["replay_id"]) == base_t8
    finally:
        srv.stop()


def test_stale_replay_id_is_refused(tmp_path):
    srv = Server(tmp_path / "e.sqlite")
    try:
        _, a, _ = srv.call("POST", "/replay/start", {"scenario_id": "LOTO-T8"})
        srv.call("POST", "/replay/reset", {"scenario_id": "LOTO-T8"})
        _, b, _ = srv.call("POST", "/replay/start", {"scenario_id": "LOTO-T8"})
        old = {"scenario_id": "LOTO-T8", "expected_replay_id": a["replay_id"]}
        code, body, _ = srv.call("POST", "/replay/step", old)
        assert code == 409 and "no longer the running replay" in body["detail"]
        assert srv.call("POST", "/replay/reset", old)[0] == 409
        assert srv.call("GET", "/replay/status?scenario_id=LOTO-T8")[1]["cursor"] == 0
        ok = {"scenario_id": "LOTO-T8", "expected_replay_id": b["replay_id"]}
        assert srv.call("POST", "/replay/step", ok)[0] == 200
    finally:
        srv.stop()


# --- dashboard sessions -------------------------------------------------------------------------------
@pytest.fixture
def dash(tmp_path):
    pytest.importorskip("streamlit")
    srv = Server(tmp_path / "dash.sqlite")
    old = os.environ.get("MACHINAIQ_API_URL")
    os.environ["MACHINAIQ_API_URL"] = f"http://127.0.0.1:{srv.port}"
    yield srv
    srv.stop()
    if old is None:
        os.environ.pop("MACHINAIQ_API_URL")
    else:
        os.environ["MACHINAIQ_API_URL"] = old


def _session(sid, choice=None):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(
        "from machinaiq.dashboard.views import overview\noverview.render()\n", default_timeout=120
    )
    at.session_state["scenario_id"] = sid
    if choice is not None:
        at.session_state[f"replay_choice_{sid}"] = choice
    return at.run()


def _metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_refresh_shows_the_api_state(dash):
    _, st, _ = dash.call("POST", "/replay/start", {"scenario_id": "LOTO-T8"})
    dash.call("POST", "/replay/step", {"scenario_id": "LOTO-T8", "n": 77})
    for _ in range(2):  # two fresh sessions = two page loads
        at = _session("LOTO-T8")
        assert not at.exception
        assert _metric(at, "Progress") == "77 / 561"
        assert _metric(at, "Machine familiarity") == "familiar"


def test_two_sessions_cannot_act_on_each_others_replay(dash):
    _, first, _ = dash.call(
        "POST", "/replay/start", {"scenario_id": "LOMO-M3", "config": {"calibration_tool": 7}}
    )
    dash.call("POST", "/replay/step", {"scenario_id": "LOMO-M3", "n": 40})
    a = _session("LOMO-M3")  # session A shows replay `first`
    b = _session("LOMO-M3")
    next(x for x in b.button if x.label == "Reset").click().run()  # B resets and starts a new replay
    next(x for x in b.button if x.label == "Start").click().run()
    assert not b.exception
    _, live, _ = dash.call("GET", "/replay/status?scenario_id=LOMO-M3")
    assert live["replay_id"] != first["replay_id"] and live["cursor"] == 0
    next(x for x in a.button if x.label == "Step 100 runs").click().run()  # A's stale click
    assert any("no longer the running replay" in e.value for e in a.error)
    assert dash.call("GET", "/replay/status?scenario_id=LOMO-M3")[1]["cursor"] == 0  # B's replay untouched

    # switching replays: each view shows only its own replay's state
    old = _session("LOMO-M3", choice=first["replay_id"])
    new = _session("LOMO-M3", choice=live["replay_id"])
    assert _metric(old, "Progress") == "40 / 1779" and _metric(new, "Progress") == "0 / 1779"
    assert _metric(old, "Calibration (E8)") == "invalidated"
    assert (
        _metric(old, "Machine familiarity") == "unfamiliar"
        and _metric(new, "Machine familiarity") == "pending"
    )
    assert any("Viewing closed replay" in i.value for i in old.info)
