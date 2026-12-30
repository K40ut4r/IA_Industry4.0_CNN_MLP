"""Whether the platform artifacts are built, for the tests that need them.

``reports/platform/manifest.json`` is a Git-tracked DVC output (``cache: false``), but the bundles and
the run index it describes are DVC-cached under ``artifacts/platform`` and are not in Git. A fresh clone
or CI therefore has the manifest without the bundles, so the guard checks every file the manifest lists,
not the manifest alone.
"""

from __future__ import annotations

import json

import pytest

from machinaiq.config import PROJECT_ROOT

MANIFEST = PROJECT_ROOT / "reports" / "platform" / "manifest.json"


def _built() -> bool:
    if not MANIFEST.exists():
        return False
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    paths = [manifest["run_index"]["path"]] + [s["bundle"]["path"] for s in manifest["scenarios"]]
    return all((PROJECT_ROOT / p).exists() for p in paths)


PLATFORM_BUILT = _built()
REASON = "platform artifacts not built (run `dvc repro platform_artifacts`)"
requires_platform = pytest.mark.skipif(not PLATFORM_BUILT, reason=REASON)
