"""Investigation endpoints: reports whitelist, features, signals and layer explanations."""

import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from tests.platform_guard import requires_platform  # noqa: E402
from tests.test_api import LABEL_IN_NAME, Server  # noqa: E402

pytestmark = requires_platform


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    srv = Server(tmp_path_factory.mktemp("inv") / "e.sqlite")
    _, st, _ = srv.call("POST", "/replay/start", {"scenario_id": "LOTO-T8"})
    srv.call("POST", "/replay/step", {"scenario_id": "LOTO-T8", "n": 70})
    yield srv, st["replay_id"]
    srv.stop()


def test_reports_are_whitelisted_and_label_free(api):
    srv, _ = api
    _, keys, _ = srv.call("GET", "/reports")
    assert "e10.coverage" in keys
    for k in keys:
        code, _, text = srv.call("GET", f"/reports/{k}")
        assert code == 200 and ".h5" not in text, k
    assert srv.call("GET", "/reports/..%2F..%2Fparams")[0] == 404
    assert srv.call("GET", "/reports/e1.missing")[0] == 404


def test_features_only_for_played_runs_and_known_names(api):
    srv, rid = api
    code, rows, text = srv.call(
        "GET", f"/replays/{rid}/features?names=force_xy__rms,ctrl_torque_spindle__mean"
    )
    assert code == 200 and len(rows) == 70 and not LABEL_IN_NAME.search(text)
    assert set(rows[0]) == {
        "step",
        "tool",
        "run",
        "layer",
        "c",
        "run_id",
        "force_xy__rms",
        "ctrl_torque_spindle__mean",
    }
    assert srv.call("GET", f"/replays/{rid}/features?names=wear")[0] == 422
    assert srv.call("GET", f"/replays/{rid}/features?names=filename")[0] == 422


@pytest.mark.skipif(not os.environ.get("MACHINAIQ_RAW_DIR"), reason="real dataset not available")
def test_signals_only_for_played_runs(api):
    srv, rid = api
    code, sig, text = srv.call("GET", f"/replays/{rid}/runs/M3-T8-R5/signals?max_points=200")
    assert code == 200 and not LABEL_IN_NAME.search(text)
    ctrl = sig["signals"]["controller"]
    assert ctrl["bins"] == 200 and "torque_spindle" in ctrl["channels"]
    assert len(ctrl["channels"]["torque_spindle"]["mean"]) == 200
    assert srv.call("GET", f"/replays/{rid}/runs/M3-T8-R500/signals")[0] == 404  # not played yet
    assert srv.call("GET", f"/replays/{rid}/runs/x/signals")[0] == 422


def test_explanation_adds_up_to_the_layer_estimate(api):
    srv, rid = api
    _, layers, _ = srv.call("GET", f"/replays/{rid}/layers")
    x = layers[0]
    code, ex, _ = srv.call("GET", f"/replays/{rid}/layers/{x['tool']}/{x['layer']}/explanation?top=40")
    assert code == 200
    total = ex["base_value_um"] + sum(f["contribution_um"] for f in ex["families"])
    assert total == pytest.approx(x["estimate_um"], abs=1e-6)
    assert sum(f["contribution_um"] for f in ex["features"]) == pytest.approx(
        sum(f["contribution_um"] for f in ex["families"]), abs=1e-6
    )
    assert srv.call("GET", f"/replays/{rid}/layers/8/99/explanation")[0] == 404  # not decided yet
