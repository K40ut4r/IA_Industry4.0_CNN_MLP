"""Recover workpiece layers from the tool path.

The tool steps across the workpiece run after run and returns to the start at each new layer,
so a large backwards jump of the mean X position marks a layer boundary. Wear was measured
between layers (every one or two layers), which makes the layer the natural evaluation unit.
"""

from __future__ import annotations

import pandas as pd


def assign_layers(
    index: pd.DataFrame, reset_mm: float = 50.0, x_col: str = "tool_position_x__mean"
) -> pd.Series:
    """Return a 0-based layer number per row, computed per tool in run order."""
    order = index.sort_values(["tool", "run"])
    jumps = order.groupby("tool")[x_col].diff() < -reset_mm
    layer = jumps.astype(int).groupby(order["tool"]).cumsum()
    return layer.reindex(index.index).astype("int64")
