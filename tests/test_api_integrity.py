"""Integrity of the stateful API: concurrency, reset, restart, corrupted stores, label exposure."""

import sqlite3
import threading

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from tests.platform_guard import requires_platform  # noqa: E402
from tests.test_api import Server  # noqa: E402

pytestmark = requires_platform
SID = "LOTO-T8"
FORBIDDEN_KEYS = {"wear", "wear_um", "filename", "fn_wear", "h5_wear"}


def _evidence(srv, rid):
    out = {}
    for path in ("runs", "layers"):
        _, rows, _ = srv.call("GET", f"/replays/{rid}/{path}?limit=1000")
        out[path] = [{k: v for k, v in r.items() if k != "replay_id"} for r in rows]  # ids differ by design
    return out


def _run_all(srv, chunk=500):
    while True:
        _, body, _ = srv.call("POST", "/replay/step", {"scenario_id": SID, "n": chunk})
        if body["status"]["status"] != "running":
            return body["status"]["replay_id"]


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """One uninterrupted replay of the scenario, the baseline for every comparison."""
    srv = Server(tmp_path_factory.mktemp("ref") / "e.sqlite")
    try:
        srv.call("POST", "/replay/start", {"scenario_id": SID})
        rid = _run_all(srv)
        yield _evidence(srv, rid)
    finally:
        srv.stop()


def test_simultaneous_steps_never_skip_or_repeat_a_run(tmp_path):
    srv = Server(tmp_path / "e.sqlite")
    try:
        _, st, _ = srv.call("POST", "/replay/start", {"scenario_id": SID})
        barrier, results = threading.Barrier(4), []

        def worker():
            barrier.wait()
            results.append(srv.call("POST", "/replay/step", {"scenario_id": SID, "n": 25}))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert all(code == 200 for code, _, _ in results)
        steps = sorted(s["step"] for _, body, _ in results for s in body["steps"])
        assert steps == list(range(100))
        _, runs, _ = srv.call("GET", f"/replays/{st['replay_id']}/runs?limit=1000")
        assert [r["step"] for r in runs] == list(range(len(runs)))
        assert len({r["run_id"] for r in runs}) == len(runs)
    finally:
        srv.stop()


def test_reset_then_replay_reproduces_predictions_and_decisions(tmp_path, reference):
    srv = Server(tmp_path / "e.sqlite")
    try:
        srv.call("POST", "/replay/start", {"scenario_id": SID})
        srv.call("POST", "/replay/step", {"scenario_id": SID, "n": 137})
        srv.call("POST", "/replay/reset", {"scenario_id": SID})
        srv.call("POST", "/replay/start", {"scenario_id": SID})
        rid = _run_all(srv)
        assert _evidence(srv, rid) == reference
    finally:
        srv.stop()


def test_restart_does_not_alter_results(tmp_path, reference):
    path = tmp_path / "e.sqlite"
    srv = Server(path)
    srv.call("POST", "/replay/start", {"scenario_id": SID})
    srv.call("POST", "/replay/step", {"scenario_id": SID, "n": 233})  # stops mid-layer
    srv.stop()
    srv = Server(path)
    try:
        _, h, _ = srv.call("GET", "/health")
        assert len(h["resumed_on_startup"]) == 1 and not h["rejected_on_startup"]
        rid = _run_all(srv)
        assert _evidence(srv, rid) == reference
    finally:
        srv.stop()


@pytest.mark.parametrize(
    "tamper",
    [
        "UPDATE run_predictions SET run_estimate_um = run_estimate_um + 0.001 WHERE step = 10",
        "UPDATE layer_results SET action = 'tampered' WHERE rowid = 1",
        "UPDATE layer_results SET interval_json = replace(interval_json, '\"abs\"', '\"band\"')",
        "DELETE FROM reference_labels WHERE rowid = (SELECT MIN(rowid) FROM reference_labels)",
        "UPDATE replays SET cursor = cursor - 5",
    ],
)
def test_corrupted_replay_is_rejected_not_resumed(tmp_path, tamper):
    path = tmp_path / "e.sqlite"
    srv = Server(path)
    _, st, _ = srv.call("POST", "/replay/start", {"scenario_id": SID})
    srv.call("POST", "/replay/step", {"scenario_id": SID, "n": 120})
    srv.stop()
    db = sqlite3.connect(path)
    assert db.execute(tamper).rowcount >= 1
    db.commit()
    db.close()
    srv = Server(path)
    try:
        _, h, _ = srv.call("GET", "/health")
        assert [r["replay_id"] for r in h["rejected_on_startup"]] == [st["replay_id"]] and not h[
            "resumed_on_startup"
        ]
        _, status, _ = srv.call("GET", f"/replay/status?scenario_id={SID}")
        assert status["status"] == "integrity_failed"
        assert srv.call("POST", "/replay/step", {"scenario_id": SID})[0] == 409
        assert srv.call("POST", "/replay/start", {"scenario_id": SID})[0] == 201  # a clean replay can start
    finally:
        srv.stop()


def test_second_process_on_the_same_store_is_refused(tmp_path):
    from machinaiq.api.app import StoreLock

    path = tmp_path / "e.sqlite"
    srv = Server(path)
    try:
        with pytest.raises(RuntimeError, match="single uvicorn worker"):
            StoreLock(str(path))
    finally:
        srv.stop()
    StoreLock(str(path)).release()  # free again once the server has stopped


def _walk(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k, obj
            yield from _walk(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v, path)


def test_no_inference_endpoint_exposes_labels_or_file_names(tmp_path):
    srv = Server(tmp_path / "e.sqlite")
    try:
        bodies = []
        _, st, _ = srv.call(
            "POST", "/replay/start", {"scenario_id": "LOMO-M3", "config": {"calibration_tool": 7}}
        )
        rid = st["replay_id"]
        bodies.append(st)
        for _ in range(4):
            bodies.append(srv.call("POST", "/replay/step", {"scenario_id": "LOMO-M3", "n": 100})[1])
        paths = ["/health", "/version", "/scenarios", "/scenarios/LOMO-M3"]
        paths += ["/replay/status?scenario_id=LOMO-M3", "/queue?scenario_id=LOMO-M3"]
        paths += [f"/replays/{rid}/{t}?limit=1000" for t in ("runs", "layers", "events")]
        for path in paths:
            code, body, text = srv.call("GET", path)
            assert code == 200 and ".h5" not in text and "VB" not in text, path
            bodies.append(body)
        bodies.append(srv.call("POST", "/predictions", {"scenario_id": "LOMO-M3", "run_id": "M3-T9-R3"})[1])
        for body in bodies:
            for path, key, holder in _walk(body):
                assert key not in FORBIDDEN_KEYS, (path, key)
                if key == "vb_um":  # an inspection reading: always tagged with its source
                    assert holder.get("source") in ("simulated_from_dataset", "operator_entered"), path
        _, ev, _ = srv.call("GET", f"/replays/{rid}/evaluation")
        assert ev["layers"] and all(r["label_kind"] == "interpolated_dataset_label" for r in ev["layers"])
    finally:
        srv.stop()


def test_operator_reading_is_evidence_only(tmp_path):
    srv = Server(tmp_path / "e.sqlite")
    try:
        _, st, _ = srv.call("POST", "/replay/start", {"scenario_id": SID})
        rid = st["replay_id"]
        srv.call("POST", "/replay/step", {"scenario_id": SID, "n": 500})
        before_status = srv.call("GET", f"/replay/status?scenario_id={SID}")[1]
        before_layers = srv.call("GET", f"/replays/{rid}/layers?limit=1000")[1]
        item = srv.call("GET", f"/queue?scenario_id={SID}")[1]["open"][0]
        code, body, _ = srv.call("POST", "/inspections", {"replay_id": rid, "tool": item["tool"],
                                                          "layer": item["layer"], "vb_um": 97.0})  # fmt: skip
        assert code == 201 and body["used_for_recalibration"] is False
        assert body["message"] == (
            "Operator measurement recorded. This observation is stored as evidence and has not been used to "
            "recalibrate the model."
        )
        assert srv.call("GET", f"/replay/status?scenario_id={SID}")[1] == before_status
        assert srv.call("GET", f"/replays/{rid}/layers?limit=1000")[1] == before_layers
        srv.stop()
        srv = Server(tmp_path / "e.sqlite")  # a recorded reading does not break resume verification
        assert srv.call("GET", "/health")[1]["resumed_on_startup"] == [rid]
    finally:
        srv.stop()
