"""Operations Overview: machine state, replay controls, inspection queue and event log."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from machinaiq.dashboard.charts import wear_chart
from machinaiq.dashboard.client import ApiError
from machinaiq.dashboard.ui import ACTION_BADGE, ACTION_LABEL, api, current_replay, layers_frame, page

FAMILIARITY_TEXT = {
    "pending": "Not decided yet: decided when the first layer of the first tool is complete.",
    "familiar": "Controller signals resemble the training machines (E6 detector).",
    "unfamiliar": "Controller signals differ from every training machine (E6). This flags unfamiliar input; "
    "it is not a measured error.",
}


def _controls(sid: str, status: dict, scen: dict) -> None:
    running = status.get("live", False)
    other_running = status.get("status") != "running" and api().status(sid).get("status") == "running"
    with st.expander("Replay configuration", expanded=not running):
        c1, c2, c3 = st.columns(3)
        method = c1.selectbox("Interval method", ["abs", "band", "norm", "qrf"], help="E10 primary: abs")
        alpha = c2.selectbox("Nominal target", [0.1, 0.2], format_func=lambda a: f"{1 - a:.0%} (empirical)")
        margin = c3.selectbox("Threshold margin (um)", [0.0, 10.0])
        c4, c5 = st.columns(2)
        mode = c4.selectbox(
            "Familiarity threshold",
            ["cv_tools", "inner_tool"],
            help="cv_tools: E10 primary (chosen after the results); inner_tool: pre-registered",
        )
        cal = c5.selectbox("Calibration tool (cut first)", scen["calibration_tool_options"])
        config = {
            "method": method,
            "alpha": alpha,
            "margin_um": margin,
            "threshold_mode": mode,
            "calibration_tool": cal,
        }
    # Callbacks run on the next script run with the arguments bound now: each action names the replay this
    # page showed, and the API refuses it if that replay is no longer the scenario's running replay.
    rid = status.get("replay_id") if running else None
    b = st.columns(6)
    b[0].button(
        "Start",
        disabled=running or other_running,
        type="primary",
        on_click=_act,
        args=("start", sid, None, config),
    )
    b[1].button("Step 1 run", disabled=not running, on_click=_act, args=("step1", sid, rid, None))
    b[2].button(
        "Next layer",
        disabled=not running,
        help="Play runs until the current layer completes",
        on_click=_act,
        args=("layer", sid, rid, None),
    )
    b[3].button("Step 100 runs", disabled=not running, on_click=_act, args=("step100", sid, rid, None))
    b[4].button("Run to end", disabled=not running, on_click=_act, args=("end", sid, rid, None))
    b[5].button("Reset", disabled=not running, on_click=_act, args=("reset", sid, rid, None))
    if not running and status.get("replay_id") is not None:
        st.info(
            f"Viewing closed replay #{status['replay_id']} (read-only). Select the running replay, or start "
            "a new one, to use the controls."
        )
    err = st.session_state.pop("action_error", None)
    if err:
        st.error(err)


def _act(action: str, sid: str, rid: int | None, config: dict | None) -> None:
    try:
        if action == "start":
            started = api().start(sid, config)
            st.session_state[f"replay_choice_{sid}"] = started["replay_id"]  # show the new replay
        elif action == "step1":
            api().step(sid, 1, replay_id=rid)
        elif action == "layer":
            api().step(sid, 200, until_layer=True, replay_id=rid)
        elif action == "step100":
            api().step(sid, 100, replay_id=rid)
        elif action == "end":
            while api().step(sid, 500, replay_id=rid)["status"]["status"] == "running":
                pass
        elif action == "reset":
            api().reset(sid, "reset from dashboard", replay_id=rid)
    except ApiError as exc:
        st.session_state.action_error = exc.detail


def _recommendation(lay_raw: list[dict], layers: pd.DataFrame) -> None:
    """The latest decided layer as an action card: action, numbers and the reasons that produced it."""
    with st.container(border=True):
        st.markdown("**Inspection recommendation**")
        if layers.empty:
            st.badge(ACTION_LABEL[None], color=ACTION_BADGE[None])
            st.caption("No layer completed yet: runs are estimated individually, without an interval.")
            return
        last, x = layers.iloc[-1], lay_raw[-1]
        iv = x["decision"]["interval"]
        st.badge(ACTION_LABEL[last.action], color=ACTION_BADGE.get(last.action, "gray"))
        st.markdown(f"Tool {last.tool}, layer {last.layer} (latest completed layer)")
        st.metric("Layer estimate", f"{last.estimate_um:.1f} um")
        st.metric(
            "Interval",
            f"{last.lower_um:.0f} to {last.upper_um:.0f} um",
            help=f"Method {iv['method']}, nominal {iv['nominal_target']:.0%} target (empirical, no formal "
            f"guarantee), calibrated on {iv['calibration_source']}.",
        )
        st.caption(
            f"Inspect when max(upper bound, estimate) reaches {last.threshold_um:.0f} um. "
            f"Nominal {iv['nominal_target']:.0%} interval, empirical (E10)."
        )
        st.markdown("**Why**")
        for r in x["decision"]["reasons"]:
            st.markdown(f"- `{r['code']}`: {r['text']}")


def render() -> None:
    sid = page("Operations Overview")
    if sid is None:
        return
    status, rid = current_replay(sid)
    scen = api().scenario(sid)["scenario"]
    _controls(sid, status, scen)

    state = status.get("status", "not_started")
    if state == "integrity_failed":
        st.error("This replay failed the integrity check on restart and was closed; start a new replay.")
    layers = layers_frame(api().layers(rid)) if rid is not None else pd.DataFrame()
    q = api().queue(sid)["open"] if rid is not None and status.get("live") else []
    fam = status.get("familiarity") or "pending"
    cal = status.get("calibration")

    m = st.columns(5)
    m[0].metric("Replay", state.replace("_", " "), border=True)
    if status.get("n_steps"):
        m[1].metric(
            "Progress",
            f"{status['cursor']} / {status['n_steps']}",
            f"{status['cursor'] / status['n_steps']:.0%} of steps",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
    else:
        m[1].metric("Progress", "-", border=True)
    m[2].metric("Machine familiarity", fam, border=True, help=FAMILIARITY_TEXT[fam])
    if cal and cal["status"] != "not_required":
        m[3].metric(
            "Calibration (E8)",
            cal["status"].replace("_", " "),
            f"{cal['done']} / {cal['required']} inspections",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
    else:
        m[3].metric("Calibration (E8)", "not required" if fam == "familiar" else "-", border=True)
    m[4].metric("Open inspection requests", len(q), border=True)
    if status.get("n_steps"):
        st.progress(status["cursor"] / status["n_steps"])
    if status.get("familiarity"):
        st.caption(FAMILIARITY_TEXT[fam])
    if cal and cal.get("offset_um") is not None:
        st.caption(
            f"Machine offset from the calibration inspections: {cal['offset_um']:+.1f} um (E8 procedure, "
            "simulated inspections from the dataset's interpolated labels)."
        )
    if rid is None:
        st.info("Configure and start a replay of this scenario.")
        return

    left, right = st.columns([3, 2])
    runs = pd.DataFrame(api().runs(rid))
    with left, st.container(border=True):
        if runs.empty:
            st.caption("No run played yet.")
        else:
            tool = int(runs.tool.iloc[-1])
            tl = layers[layers.tool == tool] if not layers.empty else layers
            thr = float(tl.threshold_um.iloc[0]) if not tl.empty else 100.0
            fig = wear_chart(tool, tl, runs[runs.tool == tool], None, thr, height=380)
            fig.update_layout(title=f"Wear evolution, tool {tool} (current)")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        _recommendation(api().layers(rid), layers)

    st.subheader("Inspection queue")
    if not q:
        st.write("No open inspection requests.")
    else:
        st.dataframe(
            pd.DataFrame(q)[["inspection_id", "tool", "layer", "step", "kind", "status"]], hide_index=True
        )
        with st.form("operator_reading"):
            c1, c2 = st.columns(2)
            choice = c1.selectbox("Request", [f"tool {x['tool']}, layer {x['layer']}" for x in q])
            vb = c2.number_input("Measured VB (um)", min_value=0.0, max_value=1000.0, step=1.0)
            if st.form_submit_button("Record operator measurement"):
                item = q[[f"tool {x['tool']}, layer {x['layer']}" for x in q].index(choice)]
                try:
                    res = api().inspect(rid, item["tool"], item["layer"], vb)
                    st.success(res["message"])
                except ApiError as exc:
                    st.error(exc.detail)

    st.subheader("Event log")
    ev = api().events(rid)
    if ev:
        df = pd.DataFrame(ev)[["step", "type", "payload"]].iloc[::-1].head(100)
        df["payload"] = df.payload.map(
            lambda p: ", ".join(f"{k}={v}" for k, v in p.items() if k != "measurements")
        )
        st.dataframe(df, hide_index=True, use_container_width=True)
