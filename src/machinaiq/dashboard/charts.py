"""Charts shared by dashboard pages (drawing only: every value comes from the API)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from machinaiq.dashboard.ui import ACTION_COLOR


def wear_chart(
    tool: int, lay: pd.DataFrame, runs: pd.DataFrame, ref: pd.DataFrame | None, thr: float, height: int = 460
) -> go.Figure:
    fig = go.Figure()
    if not lay.empty:
        fig.add_trace(
            go.Scatter(
                x=lay.layer,
                y=lay.upper_um,
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=lay.layer,
                y=lay.lower_um,
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(124,92,255,0.20)",
                name="Interval (completed layers)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=lay.layer,
                y=lay.estimate_um,
                mode="lines+markers",
                name="Layer estimate (E8-corrected once calibrated)",
                line={"color": "#1565c0"},
                marker={"color": [ACTION_COLOR.get(a, "#1565c0") for a in lay.action], "size": 9},
                customdata=lay[["action", "reasons"]].to_numpy(),
                hovertemplate="layer %{x}: %{y:.1f} um<br>%{customdata[0]}<br>%{customdata[1]}"
                "<extra></extra>",
            )
        )
    done = set(lay.layer) if not lay.empty else set()
    cur = runs[~runs.layer.isin(done)]
    if not cur.empty:
        fig.add_trace(
            go.Scatter(
                x=cur.layer + (cur.layer_runs_so_far - 1) / 30.0,
                y=cur.run_estimate_um,
                mode="markers",
                marker={"color": "#90a4ae", "size": 5},
                name="Run estimates, layer in progress (uncorrected, no interval)",
            )
        )
    if ref is not None and not ref.empty:
        fig.add_trace(
            go.Scatter(
                x=ref.layer,
                y=ref.wear_um,
                mode="lines",
                name="Reference label (evaluation only)",
                line={"color": "#6d4c41", "dash": "dot"},
            )
        )
    fig.add_hline(y=100, line={"color": "#c62828", "width": 1}, annotation_text="100 um end of life")
    if thr != 100:
        fig.add_hline(
            y=thr,
            line={"color": "#ef6c00", "dash": "dash", "width": 1},
            annotation_text=f"inspection threshold {thr:.0f} um",
        )
    fig.update_layout(
        title=f"Tool {tool}",
        xaxis_title="layer",
        yaxis_title="flank wear VB (um)",
        height=height,
        margin={"t": 50, "b": 10},
        legend={"orientation": "h", "y": -0.2},
    )
    return fig
