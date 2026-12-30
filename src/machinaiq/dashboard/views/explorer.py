"""Machine Explorer: raw signals of played runs, feature trends and tool comparisons."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from machinaiq.dashboard.client import ApiError
from machinaiq.dashboard.ui import api, current_replay, no_replay_hint, page

DEFAULT_FEATURES = ["ctrl_torque_spindle__mean", "force_xy__rms", "force_z__mean"]
CTRL_CHANNELS = [
    "torque_spindle",
    "torque_axis_x",
    "torque_axis_y",
    "position_control_deviation_axis_x",
    "position_control_deviation_axis_y",
]


def _signal_chart(group: dict, channels: list[str], title: str) -> go.Figure:
    chans = [c for c in channels if c in group["channels"]]
    fig = make_subplots(
        rows=len(chans), cols=1, shared_xaxes=True, subplot_titles=chans, vertical_spacing=0.04
    )
    t = group["time_s"]
    for i, c in enumerate(chans, start=1):
        v = group["channels"][c]
        fig.add_trace(
            go.Scatter(x=t, y=v["max"], line={"width": 0}, showlegend=False, hoverinfo="skip"), i, 1
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=v["min"],
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(84,110,122,0.25)",
                showlegend=False,
                hoverinfo="skip",
            ),
            i,
            1,
        )
        fig.add_trace(
            go.Scatter(x=t, y=v["mean"], line={"width": 1, "color": "#37474f"}, name=c, showlegend=False),
            i,
            1,
        )
    fig.update_layout(height=150 * len(chans) + 60, title=title, margin={"t": 60, "b": 30})
    fig.update_xaxes(title_text="time (s)", row=len(chans), col=1)
    return fig


def render() -> None:
    sid = page("Machine Explorer")
    if sid is None:
        return
    status, rid = current_replay(sid)
    if rid is None:
        no_replay_hint()
        return
    runs = pd.DataFrame(api().runs(rid))
    if runs.empty:
        st.info("No run played yet.")
        return

    st.subheader("Signals of a played run")
    ids = runs.run_id.tolist()
    pick = st.selectbox("Run (latest first)", ids[::-1])
    try:
        sig = api().signals(rid, pick)
        dyn = sig["signals"]["dynamometer"]
        ctrl = sig["signals"]["controller"]
        st.caption(
            f"Tool {sig['tool']}, layer {sig['layer']}. Bin mean with min-max band; controller "
            f"{ctrl['n_samples']} samples in {ctrl['bins']} bins, dynamometer {dyn['n_samples']} samples in "
            f"{dyn['bins']} bins."
        )
        c1, c2 = st.columns(2)
        c1.plotly_chart(_signal_chart(ctrl, CTRL_CHANNELS, "Controller (500 Hz)"), use_container_width=True)
        c2.plotly_chart(
            _signal_chart(dyn, sorted(dyn["channels"]), "Dynamometer (25 kHz)"), use_container_width=True
        )
    except ApiError as exc:
        st.warning(f"Signals unavailable: {exc.detail}")

    st.subheader("Feature trends over the replay")
    schema = api().scenario(sid)["feature_schema"]
    all_features = schema["model"] + [f for f in schema["familiarity"] if f not in schema["model"]]
    chosen = st.multiselect(
        "Features (model: force; familiarity: controller)",
        all_features,
        default=[f for f in DEFAULT_FEATURES if f in all_features],
    )
    if chosen:
        f = pd.DataFrame(api().features(rid, chosen))
        f["tool"] = f.tool.astype(str)
        long = f.melt(id_vars=["step", "tool", "layer", "c", "run_id"], value_vars=chosen, var_name="feature")
        fig = px.scatter(
            long,
            x="c",
            y="value",
            color="tool",
            facet_row="feature",
            height=220 * len(chosen),
            labels={"c": "cumulated contact time (s)"},
            opacity=0.6,
        )
        fig.update_yaxes(matches=None)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Tool comparison")
        box = px.box(long, x="tool", y="value", color="tool", facet_col="feature", points=False)
        box.update_yaxes(matches=None, showticklabels=True)
        box.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        st.plotly_chart(box, use_container_width=True)

    st.subheader("Cross-machine differences (E4, all data)")
    st.caption("From the research diagnostics, not from this replay.")
    st.dataframe(pd.DataFrame(api().report("e4.machine_shift")), hide_index=True, use_container_width=True)
