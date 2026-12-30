"""Dashboard: every page renders against a live API, and the dashboard holds no model logic."""

import ast
import os

import pytest

from machinaiq.config import PROJECT_ROOT
from tests.platform_guard import PLATFORM_BUILT, REASON

DASH = PROJECT_ROOT / "src" / "machinaiq" / "dashboard"
# The dashboard is an API client: it must not load models, compute predictions or decide anything itself.
FORBIDDEN_IMPORTS = (
    "machinaiq.serving",
    "machinaiq.models",
    "machinaiq.analysis",
    "machinaiq.features",
    "machinaiq.pipelines",
    "machinaiq.api",
    "sklearn",
    "joblib",
    "h5py",
    "shap",
)


def test_dashboard_is_only_an_api_client():
    for path in DASH.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for n in names:
                assert not n.startswith(FORBIDDEN_IMPORTS), f"{path.name} imports {n}"
        assert "read_parquet" not in path.read_text(encoding="utf-8"), path.name


NO_ARTIFACTS = not PLATFORM_BUILT
PAGES = ["overview", "explorer", "predictive", "investigation", "quality"]


@pytest.fixture(scope="module")
def live_api(tmp_path_factory):
    for mod in ("streamlit", "plotly", "fastapi", "uvicorn"):
        pytest.importorskip(mod)
    if NO_ARTIFACTS:
        pytest.skip(REASON)
    from tests.test_api import Server

    srv = Server(tmp_path_factory.mktemp("dash") / "e.sqlite")
    old = os.environ.get("MACHINAIQ_API_URL")
    os.environ["MACHINAIQ_API_URL"] = f"http://127.0.0.1:{srv.port}"
    yield srv
    srv.stop()
    if old is None:
        os.environ.pop("MACHINAIQ_API_URL")
    else:
        os.environ["MACHINAIQ_API_URL"] = old


def _render(name: str):
    from streamlit.testing.v1 import AppTest

    script = f"from machinaiq.dashboard.views import {name}\n{name}.render()\n"
    at = AppTest.from_string(script, default_timeout=120)
    at.session_state["scenario_id"] = "LOMO-M3"
    return at.run()


def _text(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [m.label for m in at.metric]
    parts += [x.value for x in at.info] + [x.value for x in at.warning]
    return "\n".join(str(p) for p in parts)


@pytest.mark.parametrize("name", PAGES)
def test_pages_render_before_any_replay(live_api, name):
    at = _render(name)
    assert not at.exception, at.exception
    assert "HISTORICAL DATA REPLAY" in _text(at)


def test_pages_render_during_an_unfamiliar_replay(live_api):
    live_api.call("POST", "/replay/start", {"scenario_id": "LOMO-M3", "config": {"calibration_tool": 7}})
    live_api.call("POST", "/replay/step", {"scenario_id": "LOMO-M3", "n": 300})
    for name in PAGES:
        at = _render(name)
        assert not at.exception, (name, at.exception)
        text = _text(at)
        assert "HISTORICAL DATA REPLAY" in text, name
        if name == "overview":
            assert "unfamiliar" in text and "Calibration (E8)" in text
        if name == "investigation":
            assert "These values explain the model's estimate, not the physical cause of tool wear." in text
            assert "Baseline (expected model output, training data)" in text
            assert "Model estimate (= baseline + sum)" in text
            assert "retrospective evaluation only" in text
        if name == "quality":
            assert "no formal" in text and "simulated from" in text
            assert "not a prediction for other machines" in text


def test_start_button_drives_the_api(live_api):
    live_api.call("POST", "/replay/start", {"scenario_id": "LOTO-T8"})
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(
        "from machinaiq.dashboard.views import overview\noverview.render()\n", default_timeout=120
    )
    at.session_state["scenario_id"] = "LOTO-T8"
    at.run()
    nxt = next(b for b in at.button if b.label == "Next layer")
    nxt.click().run()
    assert not at.exception
    _, st, _ = live_api.call("GET", "/replay/status?scenario_id=LOTO-T8")
    assert 0 < st["cursor"] <= 60  # one layer of about 29 runs, closed at the next run
