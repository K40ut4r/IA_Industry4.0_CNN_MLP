"""Guard against labels, time proxies and identifiers entering a feature matrix."""

from __future__ import annotations

from collections.abc import Iterable

from machinaiq.config import data_config


class LeakageError(ValueError):
    """A forbidden column was passed as a model feature."""


def forbidden(column: str) -> bool:
    rules = data_config()["leakage"]
    base = column.split("__", 1)[0]
    return base in rules["forbidden_feature_columns"] or any(
        base.startswith(p) for p in rules["forbidden_feature_prefixes"]
    )


def assert_no_leakage(columns: Iterable[str]) -> None:
    """Raise LeakageError if any column is a label, a time proxy, an identifier or geometry."""
    bad = sorted(c for c in columns if forbidden(c))
    if bad:
        raise LeakageError(f"forbidden feature columns: {bad}")
