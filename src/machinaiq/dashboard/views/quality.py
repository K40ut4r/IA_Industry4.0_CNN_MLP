"""Data & Model Quality: provenance, calibration scope, empirical coverage and replay integrity."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from machinaiq.dashboard.ui import api, page

SCOPE = """
- **Intervals (E10).** Calibrated on held-out tools, cross-fitted. Coverage is empirical: there is **no formal
  finite-sample guarantee**, and on an unseen machine the naive calibration under-covers. That is why the
  cross-machine calibration is used there.
- **Machine calibration (E8).** A constant offset from the first 8 inspected layers of one calibration tool,
  validated on held-out machines (LOMO) and applied to the machine's other tools. Applying it to the
  calibration tool's own later layers is E10's policy extension. In replay, the calibration inspections are
  **simulated from the dataset's interpolated labels**, not microscope readings.
- **Familiarity (E6).** An Isolation Forest on controller features with a 95% quantile threshold. The
  `cv_tools` threshold was chosen after the results; `inner_tool` was pre-registered.
- **Labels.** VB values are interpolated between measurements; which runs were measured directly is not known.
- **Not validated:** live machines, other machines or tools than the three machines and nine tools of this
  dataset, operator-entered measurements (stored as evidence only).
"""

COVERAGE_SCOPE = (
    "Scope: these figures were measured on this dataset only (3 machines, 9 tools, interpolated labels), "
    "over its held-out folds. They are not a prediction for other machines. For example, the cross-machine "
    "layer coverage of 97.7% at a 90% target was measured on the three held-out-machine folds; a future "
    "industrial machine could see lower coverage."
)


def render() -> None:
    sid = page("Data & Model Quality")
    if sid is None:
        return
    entry = api().scenario(sid)
    sc, v = entry["scenario"], entry["verification"]

    st.subheader("Model provenance")
    thr = ", ".join(f"{k} {v:.4f}" for k, v in entry["familiarity"]["thresholds"].items())
    c1, c2 = st.columns(2)
    c1.markdown(
        f"- Scenario **{sid}**: train tools {sc['train_tools']} ({sc['n_train_runs']} runs), held out "
        f"{sc['held_out_tools']} ({sc['n_held_out_runs']} runs)\n"
        f"- Model: `{entry['model']['name']}` on {entry['feature_schema']['n_model']} force features, seed "
        f"{entry['model']['seed']}, {entry['model']['params']}\n"
        f"- Familiarity: `{entry['familiarity']['detector']}` on {entry['feature_schema']['n_familiarity']} "
        f"controller features; thresholds {thr}\n"
        f"- Bundle SHA-256: `{entry['bundle']['sha256'][:16]}...` ({entry['bundle']['bytes'] / 1e6:.1f} MB)"
    )
    c2.markdown(
        "**Reproduction of the experiments (checked when the bundle was built)**\n"
        f"- E1 predictions: max difference {v['e1_rf_max_abs_diff']:.1e} um (tolerance 1e-9)\n"
        f"- E6 scores and thresholds: max difference "
        f"{max(val for k, val in v.items() if k.startswith('e6_')):.1e} (must be 0)\n"
        f"- E10 calibration quantiles equal the report: {v['e10_quantiles_match']}"
    )

    st.subheader("Calibration scope and limits")
    st.markdown(SCOPE)

    st.subheader("Empirical interval coverage (E10)")
    cov = pd.DataFrame(api().report("e10.coverage"))
    cov = cov[
        (cov.protocol == sc["protocol"]) & (cov.model == "random_forest") & (cov.group_type == "overall")
    ]
    keep = [
        "source",
        "method",
        "nominal_target",
        "layer_coverage",
        "tool_coverage",
        "width_mean",
        "infinite_share",
        "n_layers",
        "n_tools",
        "formal_guarantee",
    ]
    if cov.empty:
        st.warning("No E10 coverage rows for this protocol.")
    st.caption(
        "Share of held-out layers whose reference label fell inside the interval, across all folds of this "
        "protocol. Nominal targets are 90% / 80%; these are measured, not guaranteed."
    )
    st.warning(COVERAGE_SCOPE)
    st.dataframe(cov[keep].round(3), hide_index=True, use_container_width=True)

    st.subheader("Replay integrity")
    h = api().health()
    st.markdown(
        f"- Running replays: {h['running_replays']}; resumed after the last restart: "
        f"{h['resumed_on_startup'] or 'none'}; rejected after the last restart: "
        f"{[r['replay_id'] for r in h['rejected_on_startup']] or 'none'}"
    )
    for r in h["rejected_on_startup"]:
        st.error(f"Replay {r['replay_id']} ({r['scenario_id']}) rejected: {r['reason']}")
    reps = pd.DataFrame(api().replays(sid))
    if not reps.empty:
        reps["config"] = reps.config.map(lambda c: ", ".join(f"{k}={v}" for k, v in c.items()))
        st.dataframe(
            reps[["replay_id", "status", "cursor", "n_steps", "config"]],
            hide_index=True,
            use_container_width=True,
        )
    st.caption(
        "Every replay is deterministic. On restart, the server replays the stored steps and refuses any "
        "replay whose stored evidence differs."
    )
