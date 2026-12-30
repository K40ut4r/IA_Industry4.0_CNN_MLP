"""HTTP API against a live uvicorn server (no httpx needed). Needs the platform extra and artifacts."""

import json
import re
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

fastapi = pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")

from tests.platform_guard import requires_platform  # noqa: E402

pytestmark = requires_platform
LABEL_IN_NAME = re.compile(r"VB\d|\.h5")


class Server:
    def __init__(self, store_path):
        from machinaiq.api.app import create_app

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        cfg = uvicorn.Config(
            create_app(store_path=str(store_path)), host="127.0.0.1", port=self.port, log_level="warning"
        )
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        # Startup verifies every stored replay before resuming it (re-executes its steps), which takes
        # tens of seconds for a long replay on a loaded machine: allow up to 2 minutes.
        deadline = time.time() + 120
        while not self.server.started and self.thread.is_alive() and time.time() < deadline:
            time.sleep(0.05)
        assert self.server.started

    def stop(self):
        self.server.should_exit = True
        self.thread.join(10)

    def call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                text = r.read().decode()
                return r.status, json.loads(text), text
        except urllib.error.HTTPError as e:
            text = e.read().decode()
            return e.code, json.loads(text), text


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    path = tmp_path_factory.mktemp("store") / "evidence.sqlite"
    srv = Server(path)
    yield srv, path
    srv.stop()


def test_platform_endpoints(api):
    srv, _ = api
    code, body, _ = srv.call("GET", "/health")
    assert code == 200 and body["scenarios"] == 12
    code, body, _ = srv.call("GET", "/version")
    assert code == 200 and len(body["bundles_sha256"]) == 12
    code, body, _ = srv.call("GET", "/scenarios")
    assert [s["scenario_id"] for s in body][:3] == ["LOMO-M1", "LOMO-M2", "LOMO-M3"]
    assert srv.call("GET", "/scenarios/LOTO-T99")[0] == 404
    assert srv.call("GET", "/scenarios/..%2Fetc")[0] == 404


def test_request_validation(api):
    srv, _ = api
    assert srv.call("POST", "/replay/start", {"scenario_id": "X"})[0] == 404
    assert srv.call("POST", "/replay/start", {"scenario_id": "LOTO-T8", "path": "C:/x"})[0] == 422
    assert (
        srv.call("POST", "/replay/start", {"scenario_id": "LOTO-T8", "config": {"margin_um": 5.0}})[0] == 422
    )
    assert (
        srv.call("POST", "/replay/start", {"scenario_id": "LOTO-T8", "config": {"calibration_tool": 1}})[0]
        == 422
    )
    assert srv.call("POST", "/replay/step", {"scenario_id": "LOTO-T8", "n": 10_000})[0] == 422
    assert srv.call("POST", "/replay/step", {"scenario_id": "LOTO-T7"})[0] == 409  # not started


def test_replay_cycle_without_labels_on_the_inference_path(api):
    srv, store_path = api
    code, st, _ = srv.call(
        "POST", "/replay/start", {"scenario_id": "LOMO-M3", "config": {"calibration_tool": 7}}
    )
    assert code == 201 and st["status"] == "running" and st["cursor"] == 0
    rid = st["replay_id"]
    assert srv.call("POST", "/replay/start", {"scenario_id": "LOMO-M3"})[0] == 409  # one running replay
    code, body, text = srv.call("POST", "/replay/step", {"scenario_id": "LOMO-M3", "n": 120})
    assert code == 200 and not LABEL_IN_NAME.search(text)
    runs = [r for s in body["steps"] for r in s["runs"]]
    assert all(r["interval"] is None and r["interval_status"] == "awaiting_completed_layer" for r in runs)
    assert runs[0]["run_id"] == "M3-T7-R1" and "filename" not in runs[0] and "wear" not in runs[0]
    layers = [x for s in body["steps"] for x in s["layers"]]
    assert layers and all(x["interval"]["lower_um"] < x["interval"]["upper_um"] for x in layers)
    assert layers[0]["decision"]["action"] == "calibration_inspection"
    codes = {r["code"] for r in layers[0]["decision"]["reasons"]}
    assert {"UNFAMILIAR_MACHINE", "CALIBRATION_INCOMPLETE", "CALIBRATION_INSPECTION_DUE"} <= codes
    for path in ("runs", "layers", "events"):
        code, _, text = srv.call("GET", f"/replays/{rid}/{path}?limit=1000")
        assert code == 200 and not LABEL_IN_NAME.search(text)
    code, ev, _ = srv.call("GET", f"/replays/{rid}/evaluation")
    assert "interpolated" in ev["note"] and len(ev["layers"]) == len(layers)
    code, st, _ = srv.call("GET", "/replay/status?scenario_id=LOMO-M3")
    assert st["cursor"] == 120 and st["familiarity"] == "unfamiliar"

    # a server restart resumes the running replay from the store, verified step by step
    srv.stop()
    srv2 = Server(store_path)
    try:
        code, h, _ = srv2.call("GET", "/health")
        assert h["resumed_on_startup"] == [rid]
        code, st, _ = srv2.call("GET", "/replay/status?scenario_id=LOMO-M3")
        assert st["cursor"] == 120 and st["calibration"]["done"] == st_cal_done(srv2, rid)
        code, body, _ = srv2.call("POST", "/replay/step", {"scenario_id": "LOMO-M3", "n": 1})
        assert body["steps"][0]["step"] == 120
        code, st, _ = srv2.call("POST", "/replay/reset", {"scenario_id": "LOMO-M3", "reason": "test"})
        assert st["status"] == "reset" and st["calibration"]["status"] == "invalidated"
        assert srv2.call("POST", "/replay/step", {"scenario_id": "LOMO-M3"})[0] == 409
        code, st, _ = srv2.call("POST", "/replay/start", {"scenario_id": "LOMO-M3"})
        assert code == 201 and st["replay_id"] != rid and st["cursor"] == 0
    finally:
        api_restart(srv, srv2)


def st_cal_done(srv, rid):
    _, insp, _ = srv.call("GET", f"/replays/{rid}/events?limit=1000")
    return sum(e["type"] == "calibration_measurement" for e in insp)


def api_restart(old, new):
    old.server, old.thread, old.port = new.server, new.thread, new.port  # later tests use the new server


def test_inspection_queue_and_operator_reading(api):
    srv, _ = api
    code, st, _ = srv.call("POST", "/replay/start", {"scenario_id": "LOTO-T8"})
    rid = st["replay_id"]
    srv.call("POST", "/replay/step", {"scenario_id": "LOTO-T8", "n": 500})
    code, q, _ = srv.call("GET", "/queue?scenario_id=LOTO-T8")
    assert code == 200 and q["open"], "the T8 replay requests inspections near end of life"
    item = q["open"][0]
    req = {"replay_id": rid, "tool": item["tool"], "layer": item["layer"], "vb_um": 92.0}
    code, body, _ = srv.call("POST", "/inspections", req)
    assert code == 201 and body["source"] == "operator_entered" and body["affects_estimates"] is False
    assert srv.call("POST", "/inspections", req)[0] == 409  # already recorded
    assert srv.call("POST", "/inspections", {**req, "vb_um": -1})[0] == 422


def test_diagnostic_prediction(api):
    srv, _ = api
    code, p, text = srv.call("POST", "/predictions", {"scenario_id": "LOTO-T8", "run_id": "M3-T8-R5"})
    assert code == 200 and p["interval"] is None and p["decision"] is None and not LABEL_IN_NAME.search(text)
    assert p["run_estimate_um"] > 0
    assert (
        srv.call("POST", "/predictions", {"scenario_id": "LOTO-T8", "run_id": "M3-T7-R5"})[0] == 422
    )  # trained on
    assert srv.call("POST", "/predictions", {"scenario_id": "LOTO-T8", "run_id": "../../x"})[0] == 422
    assert srv.call("POST", "/predictions", {"scenario_id": "LOTO-T8", "run_id": "M3-T8-R9999"})[0] == 404
