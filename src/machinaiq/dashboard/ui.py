"""Shared layout: the replay banner, the scenario selector and small formatting helpers."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from machinaiq.dashboard.client import Api, ApiError

BANNER = (
    "HISTORICAL DATA REPLAY: recorded runs of the Hannover milling dataset, played back in cutting order. "
    "Not connected to a CNC machine or to live industrial telemetry."
)
ACTION_LABEL = {
    "continue_monitoring": "Continue monitoring",
    "inspect_now": "Inspect now",
    "calibration_inspection": "Calibration inspection",
    None: "Awaiting completed layer",
}
ACTION_BADGE = {  # st.badge colours: theme-aware in light and dark
    "continue_monitoring": "green",
    "inspect_now": "red",
    "calibration_inspection": "orange",
    None: "gray",
}
ACTION_COLOR = {
    "continue_monitoring": "#2e7d32",
    "inspect_now": "#c62828",
    "calibration_inspection": "#ef6c00",
}
REFERENCE_NOTE = (
    "Reference labels are the dataset's interpolated VB values, shown for retrospective evaluation only. "
    "They were never inputs to the model or to the decision."
)


def api() -> Api:
    if "api" not in st.session_state:
        st.session_state.api = Api()
    return st.session_state.api


STYLE = (
    "<style>[data-testid='stMetricValue']{font-size:1.55rem;line-height:1.25}"
    "[data-testid='stMetricLabel'] p{font-size:0.85rem;opacity:0.8}</style>"
)


def banner() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        # Theme-neutral: amber tint and border, text in the theme's own colour (light and dark).
        f"<div style='background:rgba(242,169,59,0.14);border:1px solid rgba(242,169,59,0.6);"
        f"padding:8px 14px;border-radius:0.6rem;font-weight:600;letter-spacing:0.01em;"
        f"margin-bottom:10px'>&#9654; {BANNER}</div>",
        unsafe_allow_html=True,
    )


def scenario_sidebar() -> str | None:
    """Scenario selector shared by every page; returns the scenario id, or None if the API is down."""
    try:
        scen = api().scenarios()
    except ApiError as exc:
        st.error(f"Platform API unavailable: {exc.detail}")
        return None
    ids = [s["scenario_id"] for s in scen]
    current = st.session_state.get("scenario_id", "LOMO-M3")
    sid = st.sidebar.selectbox("Scenario", ids, index=ids.index(current) if current in ids else 0)
    st.session_state.scenario_id = sid
    s = next(x for x in scen if x["scenario_id"] == sid)
    kind = "held-out machine" if s["protocol"] == "leave_one_machine_out" else "held-out tool"
    st.sidebar.caption(
        f"**{sid}** ({kind}). Model trained on tools {s['train_tools']}; replays tools "
        f"{s['held_out_tools']} of machine {s['held_out_machines']}."
    )
    return sid


def page(title: str) -> str | None:
    banner()
    st.title(title)
    return scenario_sidebar()


def current_replay(sid: str) -> tuple[dict, int | None]:
    """The replay selected in the sidebar (default: the latest) and its state, read from the API.

    Every page reads evidence by this replay id only, so replays never mix. For the running replay the
    state is the live controller status; for a closed one it is rebuilt from that replay's own evidence.
    """
    live = api().status(sid)
    reps = api().replays(sid)
    if not reps:
        return {**live, "live": False}, None
    ids = [r["replay_id"] for r in reps][::-1]
    key = f"replay_choice_{sid}"
    if st.session_state.get(key) not in ids:
        st.session_state[key] = ids[0]
    labels = {r["replay_id"]: f"#{r['replay_id']} {r['status']} ({r['cursor']}/{r['n_steps']})" for r in reps}
    rid = st.sidebar.selectbox("Replay", ids, key=key, format_func=labels.get)
    if live.get("status") == "running" and live.get("replay_id") == rid:
        return {**live, "live": True}, rid
    row = next(r for r in reps if r["replay_id"] == rid)
    layers = api().layers(rid)
    events = api().events(rid)
    done = sum(e["type"] == "calibration_measurement" for e in events)
    offset = next(
        (e["payload"].get("offset_um") for e in events if e["type"] == "calibration_completed"), None
    )
    cal_status = layers[-1]["calibration_status"] if layers else None
    if any(e["type"] == "replay_reset" for e in events):
        cal_status = "invalidated" if cal_status not in (None, "not_required") else cal_status
    state = {
        "scenario_id": sid,
        "replay_id": rid,
        "status": row["status"],
        "cursor": row["cursor"],
        "n_steps": row["n_steps"],
        "familiarity": layers[-1]["familiarity"] if layers else None,
        "calibration": None
        if cal_status is None
        else {
            "status": cal_status,
            "done": done,
            "required": api().scenario(sid)["policy"]["calibration_layers"],
            "offset_um": offset,
        },
        "live": False,
    }
    return state, rid


def layers_frame(layers: list[dict]) -> pd.DataFrame:
    rows = []
    for x in layers:
        d, iv = x["decision"], x["decision"]["interval"]
        rows.append(
            {
                "step": x.get("step"),
                "tool": x["tool"],
                "layer": x["layer"],
                "runs": x["n_runs"],
                "estimate_um": d["estimate_um"],
                "lower_um": iv["lower_um"],
                "upper_um": iv["upper_um"],
                "model_estimate_um": x["estimate_um"],
                "corrected": iv.get("corrected", False),
                "threshold_um": d["threshold_um"],
                "action": d["action"],
                "reasons": ", ".join(r["code"] for r in d["reasons"]),
                "familiarity": x["familiarity"],
                "calibration": x["calibration_status"],
                "method": iv["method"],
                "source": iv["calibration_source"],
            }
        )
    return pd.DataFrame(rows)


def no_replay_hint() -> None:
    st.info("No replay of this scenario yet. Start one on the Operations Overview page.")
