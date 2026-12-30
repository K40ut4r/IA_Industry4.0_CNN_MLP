"""Engineering Investigation: layer explanations, replay errors and the research diagnostics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from machinaiq.dashboard.client import ApiError
from machinaiq.dashboard.ui import REFERENCE_NOTE, api, current_replay, layers_frame, no_replay_hint, page

SHAP_NOTE = "These values explain the model's estimate, not the physical cause of tool wear."


def _explanation(rid: int, lay: pd.DataFrame) -> None:
    st.subheader("Why the model estimated this wear")
    c1, c2 = st.columns(2)
    tool = c1.selectbox("Tool", list(dict.fromkeys(lay.tool)))
    layer = c2.selectbox("Layer", lay[lay.tool == tool].layer.tolist()[::-1])
    try:
        ex = api().explanation(rid, tool, layer, top=12)
    except ApiError as exc:
        st.warning(exc.detail)
        return
    st.info(SHAP_NOTE)
    row = lay[(lay.tool == tool) & (lay.layer == layer)].iloc[0]
    total = sum(f["contribution_um"] for f in ex["families"])
    m = st.columns(4)
    m[0].metric("Baseline (expected model output, training data)", f"{ex['base_value_um']:.2f} um")
    m[1].metric("Sum of contributions", f"{total:+.2f} um")
    m[2].metric("Model estimate (= baseline + sum)", f"{ex['estimate_um']:.2f} um")
    if row.corrected:
        m[3].metric("Decision estimate (after E8 offset)", f"{row.estimate_um:.1f} um")
    st.caption(f"{ex['method']}; {ex['n_runs']} runs. Contributions are in um of flank wear (VB).")
    fam = pd.DataFrame(ex["families"]).sort_values("contribution_um", key=abs, ascending=False)
    wf = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["absolute", *["relative"] * len(fam), "total"],
            x=["baseline", *fam.family, "model estimate"],
            y=[ex["base_value_um"], *fam.contribution_um, 0],
            text=[
                f"{ex['base_value_um']:.1f}",
                *[f"{v:+.1f}" for v in fam.contribution_um],
                f"{ex['estimate_um']:.1f}",
            ],
            textposition="outside",
        )
    )
    wf.update_layout(title="From baseline to estimate, by signal family", yaxis_title="VB (um)", height=380)
    st.plotly_chart(wf, use_container_width=True)
    a, b = st.columns(2)
    fam = pd.DataFrame(ex["families"])
    a.plotly_chart(
        px.bar(
            fam, x="contribution_um", y="family", orientation="h", title="By signal family (contribution, um)"
        ),
        use_container_width=True,
    )
    feat = pd.DataFrame(ex["features"]).iloc[::-1]
    b.plotly_chart(
        px.bar(
            feat,
            x="contribution_um",
            y="feature",
            color="family",
            orientation="h",
            title="Largest feature contributions (um)",
        ),
        use_container_width=True,
    )


def render() -> None:
    sid = page("Engineering Investigation")
    if sid is None:
        return
    status, rid = current_replay(sid)
    scen = api().scenario(sid)["scenario"]
    if rid is None:
        no_replay_hint()
    else:
        lay = layers_frame(api().layers(rid))
        if lay.empty:
            st.info("No completed layer yet.")
        else:
            _explanation(rid, lay)
            st.subheader("Replay errors (retrospective evaluation)")
            st.caption(REFERENCE_NOTE)
            ev = pd.DataFrame(api().evaluation(rid)["layers"])
            e = lay.merge(ev[["tool", "layer", "wear_um"]], on=["tool", "layer"])
            e["error_um"] = e.estimate_um - e.wear_um
            e["inside_interval"] = (e.wear_um >= e.lower_um) & (e.wear_um <= e.upper_um)
            m = st.columns(3)
            m[0].metric("Layer MAE so far", f"{e.error_um.abs().mean():.1f} um")
            m[1].metric("Mean bias", f"{e.error_um.mean():+.1f} um")
            m[2].metric("Reference inside interval", f"{e.inside_interval.mean():.0%} of {len(e)} layers")
            fig = px.scatter(
                e,
                x="wear_um",
                y="error_um",
                color=e.tool.astype(str),
                labels={
                    "wear_um": "reference VB (um)",
                    "error_um": "estimate - reference (um)",
                    "color": "tool",
                },
            )
            fig.add_hline(y=0, line={"color": "#9e9e9e"})
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Research context for this scenario (E1, E7)")
    fm = pd.DataFrame(api().report("e1.fold_metrics"))
    fm = fm[(fm.protocol == scen["protocol"]) & (fm.fold == scen["fold"])]
    fm = fm[["model", "input_set", "layer_mae", "layer_bias", "eol_layer_mae"]].sort_values("layer_mae")
    st.caption(
        f"Fold {scen['fold']} of {scen['protocol'].replace('_', ' ')}: layer error of every evaluated model "
        "(E1-E3). The platform serves random_forest / force."
    )
    st.dataframe(fm.round(2), hide_index=True, use_container_width=True)
    if scen["protocol"] == "leave_one_machine_out":
        mb = pd.DataFrame(api().report("e7.machine_bias"))
        mb = mb[(mb.fold == scen["fold"]) & (mb.input_set == "force")]
        st.caption("E7: the held-out machine's bias at matched wear, split into signal families (um).")
        st.dataframe(mb.round(2), hide_index=True, use_container_width=True)
