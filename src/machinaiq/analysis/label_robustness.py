"""Label-robustness tools for E9.

The Hannover VB labels are microscope measurements (every one or two layers) linearly interpolated
over contact time; which runs carry a measurement is not recorded (see docs/E9_label_robustness.md).
These helpers re-score *saved* predictions under alternative label sets, so we can see whether the
conclusions depend on label details. They do **not** model the actual microscope process: the
perturbations are sensitivity scenarios.

Perturbation = additive error field. For each tool, anchors are placed at its first run, at every
layer boundary (midway between the last run of a layer and the first run of the next) and at its
last run. Each anchor gets an error; the error is linearly interpolated over contact time onto every
run and added to the original label. With zero error the labels are exactly the original ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from machinaiq.evaluation.metrics import EOL_UM

SCENARIOS = ("anchor_noise", "tool_offset")
PRED_KEYS = ["protocol", "fold", "model", "input_set"]


@dataclass
class ToolOperator:
    """Maps the anchor errors of one tool to the mean label error of each of its layers."""

    tool: int
    layers: np.ndarray  # layer ids, in order
    anchor_c: np.ndarray
    layer_weights: np.ndarray  # (n_layers, n_anchors): layer-mean of the interpolation weights


def anchor_positions(runs: pd.DataFrame) -> np.ndarray:
    """Anchor contact times for one tool's runs (columns ``layer`` and ``c``)."""
    r = runs.sort_values("c")
    by_layer = r.groupby("layer")["c"].agg(["min", "max"]).sort_values("min")
    bounds = (by_layer["max"].to_numpy()[:-1] + by_layer["min"].to_numpy()[1:]) / 2
    return np.concatenate([[r.c.iloc[0]], bounds, [r.c.iloc[-1]]])


def interpolation_weights(c: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """(len(c), len(anchors)) matrix W such that ``W @ e`` linearly interpolates anchor errors ``e``."""
    eye = np.eye(len(anchors))
    return np.stack([np.interp(c, anchors, eye[j]) for j in range(len(anchors))], axis=1)


def build_operators(runs: pd.DataFrame) -> dict[int, ToolOperator]:
    """``runs`` needs columns tool, layer, c (one row per evaluated run)."""
    ops = {}
    for tool, r in runs.groupby("tool"):
        anchors = anchor_positions(r)
        w = interpolation_weights(r["c"].to_numpy(float), anchors)
        frame = pd.DataFrame(w).assign(layer=r["layer"].to_numpy())
        lw = frame.groupby("layer").mean().sort_index()
        ops[int(tool)] = ToolOperator(int(tool), lw.index.to_numpy(), anchors, lw.to_numpy())
    return ops


def draw_layer_errors(
    ops: dict[int, ToolOperator], scenario: str, sigma: float, rng: np.random.Generator
) -> pd.Series:
    """One draw of the mean label error per (tool, layer)."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")
    parts = []
    for tool, op in ops.items():
        n_anchors = op.layer_weights.shape[1]
        if scenario == "anchor_noise":
            e = rng.normal(0.0, sigma, n_anchors)
        else:
            e = np.full(n_anchors, rng.normal(0.0, sigma))
        idx = pd.MultiIndex.from_arrays([np.full(len(op.layers), tool), op.layers], names=["tool", "layer"])
        parts.append(pd.Series(op.layer_weights @ e, index=idx))
    return pd.concat(parts)


def layer_frame(preds: pd.DataFrame) -> pd.DataFrame:
    """Saved run-level predictions -> layer means per prediction set (protocol, fold, model, inputs)."""
    return (
        preds.groupby([*PRED_KEYS, "tool", "layer"])
        .agg(pred=("pred", "mean"), wear=("wear", "mean"), c=("cumulated_tool_contact_time", "mean"))
        .reset_index()
    )


def score_layers(lay: pd.DataFrame, error: pd.Series | None = None) -> pd.DataFrame:
    """Layer MAE, bias and end-of-life MAE per prediction set and fold, against labels + ``error``.

    End-of-life membership is fixed by the *original* layer label, so every label set is scored on
    exactly the same observations.
    """
    wear = lay["wear"].to_numpy()
    if error is not None:
        e = error.reindex(pd.MultiIndex.from_frame(lay[["tool", "layer"]])).to_numpy()
        if np.isnan(e).any():
            raise ValueError("label error missing for some evaluated layers")
        wear = wear + e
    err = lay["pred"].to_numpy() - wear
    frame = lay[PRED_KEYS].assign(abs_err=np.abs(err), err=err, eol=lay["wear"].to_numpy() >= EOL_UM)
    frame["eol_abs_err"] = frame.abs_err.where(frame.eol)
    out = frame.groupby(PRED_KEYS).agg(
        layer_mae=("abs_err", "mean"), layer_bias=("err", "mean"), eol_layer_mae=("eol_abs_err", "mean")
    )
    return out.reset_index()


def crossing_time(c: np.ndarray, y: np.ndarray, threshold: float) -> float:
    """First contact time at which the layer sequence (c, y) reaches ``threshold``.

    Linear interpolation between the last layer below and the first layer at/above the threshold;
    NaN if never reached (censored); the first layer's time if it already starts above.
    """
    order = np.argsort(c)
    c, y = np.asarray(c, float)[order], np.asarray(y, float)[order]
    hit = np.flatnonzero(y >= threshold)
    if len(hit) == 0:
        return float("nan")
    i = hit[0]
    if i == 0:
        return float(c[0])
    return float(c[i - 1] + (threshold - y[i - 1]) * (c[i] - c[i - 1]) / (y[i] - y[i - 1]))
