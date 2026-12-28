"""Project paths and configuration loading."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR_ENV = "MACHINAIQ_RAW_DIR"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache
def data_config() -> dict[str, Any]:
    """Dataset facts from configs/data.yaml."""
    return _load_yaml(PROJECT_ROOT / "configs" / "data.yaml")


@lru_cache
def params() -> dict[str, Any]:
    """Pipeline parameters from params.yaml (tracked by DVC)."""
    return _load_yaml(PROJECT_ROOT / "params.yaml")


def raw_dir() -> Path:
    """The extracted dataset folder: the environment variable wins over params.yaml."""
    value = Path(os.environ.get(RAW_DIR_ENV) or params()["data"]["raw_dir"])
    return value if value.is_absolute() else PROJECT_ROOT / value
