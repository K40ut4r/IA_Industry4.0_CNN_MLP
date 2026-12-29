"""Grouped validation folds. Measurements are never split at random.

- leave_one_tool_out: 9 folds; the test tool is unseen, but its machine is seen through the other 2 tools.
- leave_one_machine_out: 3 folds; the test machine (and, for M2, the tool batch) is entirely unseen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PROTOCOL_GROUP = {"leave_one_tool_out": "tool", "leave_one_machine_out": "machine"}


@dataclass(frozen=True)
class Fold:
    protocol: str
    name: str
    train: np.ndarray  # positional indices
    test: np.ndarray


def grouped_folds(df: pd.DataFrame, protocol: str) -> list[Fold]:
    if protocol not in PROTOCOL_GROUP:
        raise ValueError(f"unknown protocol {protocol!r}; choose from {sorted(PROTOCOL_GROUP)}")
    col = PROTOCOL_GROUP[protocol]
    groups = df[col].to_numpy()
    folds = []
    for g in sorted(np.unique(groups)):
        test = np.flatnonzero(groups == g)
        train = np.flatnonzero(groups != g)
        _check_disjoint(df, train, test)
        folds.append(Fold(protocol, f"{col[0].upper()}{g}", train, test))
    return folds


def _check_disjoint(df: pd.DataFrame, train: np.ndarray, test: np.ndarray) -> None:
    """No tool, and therefore no run or window, may appear on both sides of a split."""
    shared = set(df["tool"].iloc[train]) & set(df["tool"].iloc[test])
    if shared:
        raise AssertionError(f"tools {sorted(shared)} on both sides of a split")
