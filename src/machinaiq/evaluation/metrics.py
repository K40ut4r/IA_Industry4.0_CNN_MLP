"""Regression metrics at run level and at layer level.

Wear was measured between layers and interpolated within them (E0 audit), so the layer, not the run,
carries independent label information. The layer-level metric compares each layer's mean prediction
with its mean label and is the primary metric. Bias (mean prediction minus label) is reported because
a shifted machine shows up as a systematic offset rather than as noise.

End-of-life error (layers labelled at or above ``EOL_UM``) is reported separately: it is the region
where an estimate decides whether a tool gets inspected, and where averages over the whole life hide
failures (a model can track the long linear phase and still miss the final rise).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EOL_UM = 100.0


def _scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    e = p - y
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias": float(np.mean(e)),
    }


def regression_report(frame: pd.DataFrame, pred_col: str = "pred", y_col: str = "wear") -> dict[str, float]:
    """``frame`` needs columns tool, layer, ``y_col`` and ``pred_col``."""
    run = _scores(frame[y_col].to_numpy(float), frame[pred_col].to_numpy(float))
    layers = frame.groupby(["tool", "layer"])[[y_col, pred_col]].mean()
    layer = _scores(layers[y_col].to_numpy(), layers[pred_col].to_numpy())
    eol = layers[layers[y_col] >= EOL_UM]
    eol_scores = _scores(eol[y_col].to_numpy(), eol[pred_col].to_numpy()) if len(eol) else {}
    return {
        **{f"run_{k}": v for k, v in run.items()},
        **{f"layer_{k}": v for k, v in layer.items()},
        "eol_layer_mae": eol_scores.get("mae", float("nan")),
        "eol_layer_bias": eol_scores.get("bias", float("nan")),
        "n_runs": len(frame),
        "n_layers": len(layers),
        "n_eol_layers": len(eol),
    }
