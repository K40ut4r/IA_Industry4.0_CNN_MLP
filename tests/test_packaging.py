"""Static checks of the Docker packaging (no Docker needed): pins, mounts, isolation and startup order."""

import importlib.metadata as md
import re

import yaml

from machinaiq.config import PROJECT_ROOT

DOCKER = PROJECT_ROOT / "docker"


def _pins(name: str) -> dict[str, str]:
    lines = (DOCKER / name).read_text(encoding="utf-8").splitlines()
    reqs = [x.strip() for x in lines if x.strip() and not x.startswith("#")]
    assert all(re.fullmatch(r"[A-Za-z0-9_.\-]+==[A-Za-z0-9_.\-]+", r) for r in reqs), (
        "every requirement is pinned"
    )
    return {r.split("==")[0].lower().replace("_", "-"): r.split("==")[1] for r in reqs}


def _installed(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def test_requirements_are_pinned_to_the_local_environment():
    cons = _pins("constraints.txt")
    platform_env = _installed("fastapi") is not None and _installed("streamlit") is not None
    for name in ("requirements-api.txt", "requirements-dashboard.txt"):
        for pkg, ver in _pins(name).items():
            assert cons[pkg] == ver, f"{pkg}: {name} and constraints.txt disagree"
            # The pins must be what the platform runs locally; CI's research-only env is not that env.
            if platform_env:
                assert _installed(pkg) == ver, f"{pkg} {ver} pinned, {_installed(pkg)} installed"


def test_dashboard_image_has_no_model_code_or_ml_dependency():
    text = (DOCKER / "dashboard.Dockerfile").read_text(encoding="utf-8")
    copies = [x.split()[1] for x in text.splitlines() if x.startswith("COPY ")]
    assert copies == [
        "docker/requirements-dashboard.txt",
        "src/machinaiq/__init__.py",
        "src/machinaiq/dashboard",
        ".streamlit/config.toml",
    ]
    assert not {"scikit-learn", "shap", "h5py", "joblib", "fastapi"} & set(
        _pins("requirements-dashboard.txt")
    )


def test_api_image_holds_code_only_and_runs_one_worker():
    text = (DOCKER / "api.Dockerfile").read_text(encoding="utf-8")
    copies = {x.split()[1] for x in text.splitlines() if x.startswith("COPY ")}
    assert copies == {"docker/requirements-api.txt", "src/machinaiq", "params.yaml", "configs"}
    assert '"machinaiq.api"' in text and "--workers" not in text  # the module entry point forces one worker
    assert "--only-binary=:all:" in text and "-c docker/constraints.txt" in text
    ignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert ignore[1] == "*" and not any(x.startswith(("!data", "!artifacts", "!reports")) for x in ignore)


def test_compose_mounts_research_outputs_read_only_and_persists_the_store():
    spec = yaml.safe_load((PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8"))
    api, dash = spec["services"]["api"], spec["services"]["dashboard"]
    mounts = {v.split(":")[-2] if v.count(":") > 1 else v.split(":")[1]: v for v in api["volumes"]}
    for target in ("/app/artifacts/platform", "/app/reports", "/app/data/processed", "/data/raw"):
        assert mounts[target].endswith(":ro"), target
    assert mounts["/var/lib/machinaiq"] == "evidence:/var/lib/machinaiq" and "evidence" in spec["volumes"]
    assert api["environment"]["MACHINAIQ_STORE"].startswith("/var/lib/machinaiq/")
    assert dash["depends_on"]["api"]["condition"] == "service_healthy"
    assert dash["environment"]["MACHINAIQ_API_URL"] == "http://api:8000" and "volumes" not in dash
    assert api["read_only"] and dash["read_only"]
    assert all(p.startswith("127.0.0.1:") for s in (api, dash) for p in s["ports"])
