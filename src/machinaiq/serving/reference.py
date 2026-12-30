"""Evaluation path: the dataset's reference labels, kept out of the inference path.

The labels are the dataset's interpolated VB values (E0, E9): not a microscope reading of every run.
They are used for two things only, both after a layer has been decided:
- simulating a calibration inspection in replay (recorded as ``simulated_from_dataset``);
- scoring the replay against E10 (``reference_labels`` in the evidence store).

``machinaiq.serving.engine`` never imports this module (a test pins it).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from machinaiq.config import PROJECT_ROOT

LABEL_KIND = "interpolated_dataset_label"


class ReferenceLabels:
    def __init__(self, root: Path = PROJECT_ROOT, tools: list[int] | None = None):
        f = pd.read_parquet(
            root / "data" / "processed" / "features.parquet", columns=["tool", "layer", "wear"]
        )
        if tools is not None:
            f = f[f.tool.isin(tools)]
        self._layer = f.groupby(["tool", "layer"]).wear.mean()

    def layer_wear(self, tool: int, layer: int) -> float:
        """Mean label of a completed layer's runs (the quantity E10 scored)."""
        return float(self._layer.loc[(tool, layer)])
