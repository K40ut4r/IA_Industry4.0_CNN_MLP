"""Predictive Intelligence: wear estimates, completed-layer intervals and decisions per tool."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from machinaiq.dashboard.charts import wear_chart
from machinaiq.dashboard.ui import (
    ACTION_LABEL,
    REFERENCE_NOTE,
    api,
    current_replay,
    layers_frame,
    no_replay_hint,
    page,
)


def render() -> None:
    sid = page("Predictive Intelligence")
    if sid is None:
        return
    status, rid = current_replay(sid)
    if rid is None:
        no_replay_hint()
        return
    runs = pd.DataFrame(api().runs(rid))
    layers_raw = api().layers(rid)
    lay = layers_frame(layers_raw)
    if runs.empty:
        st.info("No run played yet.")
        return
    tools = list(dict.fromkeys(runs.tool))
    tool = st.radio("Tool", tools, index=len(tools) - 1, horizontal=True)
    show_ref = st.toggle("Show reference labels (retrospective evaluation)", value=False)
    ref = None
    if show_ref:
        st.caption(REFERENCE_NOTE)
        ev = pd.DataFrame(api().evaluation(rid)["layers"])
        ref = ev[ev.tool == tool] if not ev.empty else ev
    tl = lay[lay.tool == tool] if not lay.empty else lay
    thr = float(tl.threshold_um.iloc[0]) if not tl.empty else 100.0
    st.plotly_chart(wear_chart(tool, tl, runs[runs.tool == tool], ref, thr), use_container_width=True)
    st.caption(
        "Intervals are issued only for completed layers and are calibrated empirically on held-out tools "
        "(E10): no formal coverage guarantee; coverage measured on this dataset's folds does not carry "
        "over to other machines. On an unfamiliar machine, intervals use the cross-machine "
        "calibration and, once calibrated, are shifted by the E8 offset without being narrowed."
    )

    if tl.empty:
        st.write("No completed layer for this tool yet.")
        return
    st.subheader("Completed layers")
    show = tl[
        ["layer", "runs", "estimate_um", "lower_um", "upper_um", "corrected", "action", "reasons"]
    ].copy()
    show["action"] = show.action.map(ACTION_LABEL)
    st.dataframe(show.round(1), hide_index=True, use_container_width=True)

    st.subheader("Why this decision")
    layer = st.selectbox("Layer", tl.layer.tolist()[::-1])
    x = next(r for r in layers_raw if r["tool"] == tool and r["layer"] == layer)
    d, iv = x["decision"], x["decision"]["interval"]
    c1, c2 = st.columns(2)
    c1.markdown(f"**{ACTION_LABEL[d['action']]}**")
    value = max(iv["upper_um"], d["estimate_um"])
    c1.markdown(
        f"Decision value max(upper bound, estimate) = {value:.1f} um, threshold {d['threshold_um']:.0f} um."
    )
    for r in d["reasons"]:
        c1.markdown(f"- `{r['code']}`: {r['text']}")
    c2.markdown("**Evidence**")
    c2.markdown(
        f"- Model estimate: {x['estimate_um']:.1f} um (mean of {x['n_runs']} runs; "
        f"tree spread {x['sigma_um']:.1f} um)\n"
        f"- Interval: {iv['lower_um']:.1f} to {iv['upper_um']:.1f} um, method `{iv['method']}`, nominal "
        f"{iv['nominal_target']:.0%} (empirical), calibrated on {iv['calibration_tools']} tools "
        f"(`{iv['calibration_source']}`, k={iv['k']} of n={iv['n']})\n"
        f"- Machine familiarity: {x['familiarity']}; calibration: {x['calibration_status']}"
    )
    if d.get("correction"):
        c2.markdown(
            f"- E8 offset applied: {d['correction']['offset_um']:+.1f} um ({d['correction']['eligibility']})"
        )
