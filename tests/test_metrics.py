"""Prometheus metrics: present, bounded, consistent with the replay, and free of labels or file names."""

import re
import urllib.request

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
pytest.importorskip("prometheus_client")

from prometheus_client.parser import text_string_to_metric_families  # noqa: E402

from machinaiq.serving.decision import REASONS  # noqa: E402
from tests.platform_guard import requires_platform  # noqa: E402
from tests.test_api import LABEL_IN_NAME, Server  # noqa: E402

pytestmark = requires_platform

ALLOWED_LABELS = {
    "route", "method", "status", "stage", "scenario", "event", "action", "code", "outcome", "kind", "result",
    "state", "le",
}  # fmt: skip
SCENARIO = re.compile(r"^(LOMO-M[1-3]|LOTO-T[1-9])$")


def scrape(srv) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/metrics", timeout=60) as r:
        text = r.read().decode()
    samples = {}
    for fam in text_string_to_metric_families(text):
        for s in fam.samples:
            samples.setdefault(s.name, []).append((s.labels, s.value))
    return text, samples


def value(samples, name, **labels):
    return sum(v for lab, v in samples.get(name, []) if all(lab.get(k) == x for k, x in labels.items()))


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    srv = Server(tmp_path_factory.mktemp("m") / "evidence.sqlite")
    srv.call("POST", "/replay/start", {"scenario_id": "LOMO-M3", "config": {"calibration_tool": 7}})
    for _ in range(3):
        srv.call("POST", "/replay/step", {"scenario_id": "LOMO-M3", "n": 100})
    srv.call("POST", "/replay/start", {"scenario_id": "LOTO-T8"})
    while (
        srv.call("POST", "/replay/step", {"scenario_id": "LOTO-T8", "n": 500})[1]["status"]["status"]
        == "running"
    ):
        pass
    srv.call("GET", "/replays/1/runs?limit=5")
    srv.call("GET", "/replays/999/layers")  # 404, still a template
    srv.call("POST", "/replay/step", {"scenario_id": "LOMO-M3", "expected_replay_id": 42})  # stale: 409
    yield srv
    srv.stop()


def test_metrics_reflect_the_replay(played):
    _, s = scrape(played)
    _, status, _ = played.call("GET", "/replay/status?scenario_id=LOMO-M3")
    assert value(s, "machinaiq_replay_steps_total", scenario="LOMO-M3") == status["cursor"] == 300
    assert value(s, "machinaiq_replay_progress_ratio", scenario="LOMO-M3") == pytest.approx(300 / 1779)
    assert value(s, "machinaiq_replay_running", scenario="LOMO-M3") == 1
    assert value(s, "machinaiq_replay_lifecycle_total", scenario="LOMO-M3", event="started") == 1
    assert value(s, "machinaiq_replay_lifecycle_total", scenario="LOMO-M3", event="refused_stale") == 1
    _, layers, _ = played.call("GET", "/replays/1/layers?limit=1000")
    assert value(s, "machinaiq_layers_decided_total", scenario="LOMO-M3") == len(layers)
    assert value(s, "machinaiq_familiarity_decisions_total", scenario="LOMO-M3", outcome="unfamiliar") == 1
    assert value(s, "machinaiq_machine_unfamiliar", scenario="LOMO-M3") == 1
    assert value(s, "machinaiq_calibration_state", scenario="LOMO-M3", state="calibrated") == 1
    assert value(s, "machinaiq_calibration_state", scenario="LOMO-M3") == 1  # exactly one state is current
    assert value(s, "machinaiq_decision_reasons_total", code="UNFAMILIAR_MACHINE") == len(layers)
    assert (
        value(s, "machinaiq_bundles", result="verified") == 12
        and value(s, "machinaiq_bundles", result="failed") == 0
    )
    _, t8_layers, _ = played.call("GET", "/replays/2/layers?limit=1000")
    # inference is counted across scenarios: 300 M3 runs + 560 T8 runs
    assert value(s, "machinaiq_inference_duration_seconds_count", stage="run_estimate") == 300 + 560
    assert value(s, "machinaiq_inference_duration_seconds_count", stage="layer_estimate") == len(
        layers
    ) + len(t8_layers)
    assert value(s, "machinaiq_replay_step_duration_seconds_count", scenario="LOMO-M3") == 300
    assert value(s, "machinaiq_errors_total", kind="unexpected") == 0
    assert value(s, "machinaiq_replay_lifecycle_total", scenario="LOTO-T8", event="finished") == 1
    assert (
        value(s, "machinaiq_replays", status="finished") == 1
        and value(s, "machinaiq_replays", status="running") == 1
    )
    assert value(s, "machinaiq_replay_progress_ratio", scenario="LOTO-T8") == 1
    assert value(s, "machinaiq_replay_running", scenario="LOTO-T8") == 0


def test_routes_are_templates_and_labels_are_bounded(played):
    text, s = scrape(played)
    routes = {lab["route"] for lab, _ in s["machinaiq_http_requests_total"]}
    assert {"/replay/step", "/replays/{replay_id}/runs", "/replays/{replay_id}/layers"} <= routes
    assert not any(re.search(r"/\d", r) for r in routes)
    assert value(s, "machinaiq_http_requests_total", route="/replays/{replay_id}/layers", status="404") == 1
    assert value(s, "machinaiq_http_requests_total", route="/replay/step", status="409") == 1
    for name, rows in s.items():
        for lab, _ in rows:
            assert set(lab) <= ALLOWED_LABELS, (name, lab)
            if "scenario" in lab:
                assert SCENARIO.match(lab["scenario"])
            if "code" in lab:
                assert lab["code"] in REASONS


def test_metrics_expose_no_labels_or_file_names(played):
    text, _ = scrape(played)
    assert not LABEL_IN_NAME.search(text)
    assert not re.search(r"M\dT\dR\d", text)  # no run identities
    assert not re.search(r"wear|vb_um|reference|estimate_um|interval_um", text, re.I)
