"""The serving layer must reproduce E1, E6 and E10 exactly. Needs the DVC artifacts and outputs.

Skipped when `dvc repro platform_artifacts` has not been run (as in CI). Labels appear here only on
the evaluation path: to simulate an inspection reading and to score decisions, never as an input to
the engine.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from machinaiq.analysis.intervals import simulate_tool
from machinaiq.config import PROJECT_ROOT
from machinaiq.serving.contract import INTERVAL_SOURCE
from machinaiq.serving.decision import MachineState, Measurement, decide
from machinaiq.serving.engine import InferenceEngine, load_bundle, load_manifest, load_run_index
from tests.platform_guard import PLATFORM_BUILT, REASON

ROOT = PROJECT_ROOT
NEEDED = [
    ROOT / "reports" / "platform" / "manifest.json",
    ROOT / "data" / "processed" / "e10_intervals.parquet",
]
pytestmark = pytest.mark.skipif(not (PLATFORM_BUILT and all(p.exists() for p in NEEDED)), reason=REASON)
TIME_COL = "cumulated_tool_contact_time"


@pytest.fixture(scope="module")
def ctx():
    manifest = load_manifest(ROOT)
    feats = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    return {
        "manifest": manifest,
        "index": load_run_index(ROOT, manifest),
        "feats": feats.set_index("filename"),
        "iv": pd.read_parquet(ROOT / "data" / "processed" / "e10_intervals.parquet"),
        "cases": pd.read_csv(ROOT / "reports" / "e10" / "policy_cases.csv"),
        "engines": {},
    }


def _engine(ctx, sid):
    if sid not in ctx["engines"]:
        ctx["engines"][sid] = InferenceEngine(load_bundle(sid, ROOT, ctx["manifest"]))
    return ctx["engines"][sid]


def _layers(ctx, scen):
    idx = ctx["index"][ctx["index"].tool.isin(scen["held_out_tools"])].sort_values(["tool", "run"])
    return {(int(t), int(lay)): g for (t, lay), g in idx.groupby(["tool", "layer"])}


SIDS = ["LOMO-M1", "LOMO-M2", "LOMO-M3"] + [f"LOTO-T{t}" for t in range(1, 10)]


def test_manifest_verification_passed(ctx):
    for e in ctx["manifest"]["scenarios"]:
        v = e["verification"]
        assert v["e1_rf_max_abs_diff"] <= 1e-9 and v["e1_time_max_abs_diff"] <= 1e-9
        assert all(val == 0.0 for k, val in v.items() if k.startswith("e6_"))
        assert v["e10_quantiles_match"]
    assert ctx["manifest"]["run_index"]["labels_included"] is False


@pytest.mark.parametrize("sid", SIDS)
def test_intervals_reproduce_e10(ctx, sid):
    eng = _engine(ctx, sid)
    scen = eng.scenario
    ref = ctx["iv"][
        (ctx["iv"].protocol == scen["protocol"])
        & (ctx["iv"].fold == scen["fold"])
        & (ctx["iv"].model == "random_forest")
    ]
    worst, checked, qrf = 0.0, 0, []
    for (tool, layer), runs in _layers(ctx, scen).items():
        rows = ctx["feats"].loc[runs.filename]
        est = eng.layer_estimate(tool, layer, rows, runs[TIME_COL].mean())
        for source in sorted(set(INTERVAL_SOURCE[scen["protocol"]].values())):
            for method in ("abs", "band", "norm", "qrf"):
                for alpha in (0.1, 0.2):
                    got = eng.interval(est, method, alpha, source)
                    r = ref[
                        (ref.tool == tool)
                        & (ref.layer == layer)
                        & (ref.source == source)
                        & (ref.method == method)
                        & (ref.alpha == alpha)
                    ]
                    assert len(r) == 1
                    assert got["q"] == pytest.approx(r.q.iloc[0], abs=1e-9)  # same calibration quantile
                    d = max(abs(got["lower_um"] - r.lower.iloc[0]), abs(got["upper_um"] - r.upper.iloc[0]))
                    if method == "qrf":
                        qrf.append(d)
                    else:
                        worst = max(worst, d)
                        checked += 1
    assert checked > 0 and worst <= 1e-9, f"{sid}: max interval difference {worst:.2e}"
    # Method D: E10's qrf_quantiles takes one cumulative sum over the whole test batch, so a run whose
    # cumulative weight ties a quantile can flip one label step depending on the batch. Serving computes
    # per layer. The difference is at most one label step (<= 10 um) averaged over the layer's runs.
    qrf = np.array(qrf)
    n_runs = _layers(ctx, scen)
    assert (qrf <= 10.0 / min(len(g) for g in n_runs.values()) + 1e-9).all()
    assert (qrf > 1e-9).mean() < 0.02, f"{sid}: {(qrf > 1e-9).sum()} QRF bounds differ from E10"


def _replay(ctx, sid, cstar, margin=0.0):
    """Drive the engine and the decision engine in cutting order; labels only simulate inspections."""
    eng = _engine(ctx, sid)
    scen = eng.scenario
    layers = _layers(ctx, scen)
    order = [cstar] + [t for t in scen["replay_tool_order"] if t != cstar]
    state = MachineState(machine=scen["held_out_machines"][0], protocol=scen["protocol"])
    required = eng.bundle["policy"]["calibration_layers"]
    out = {}
    for tool in order:
        values, lay_rows = [], []
        for layer in sorted(lay for t, lay in layers if t == tool):
            runs = layers[(tool, layer)]
            rows = ctx["feats"].loc[runs.filename]
            est = eng.layer_estimate(tool, layer, rows, runs[TIME_COL].mean())
            if state.familiarity == "pending":
                cal_layers = sorted(lay for t, lay in layers if t == cstar)
                state.set_familiarity(eng.familiarity(rows), cstar, cal_layers, required)
            iv = eng.interval(est, "abs", 0.1, INTERVAL_SOURCE[scen["protocol"]][state.familiarity])
            d = decide(tool, layer, est.pred, iv, state, eng.bundle["policy"], margin)
            label = float(rows.wear.mean())  # evaluation path only
            if d.action == "calibration_inspection":
                state.calibration.add(
                    Measurement(tool, layer, label, "simulated_from_dataset", est.pred, est.c)
                )
            values.append(d.decision_value_um)
            lay_rows.append({"c": est.c, "wear": label})
        out[tool] = simulate_tool(pd.DataFrame(lay_rows), np.array(values), 100.0 - margin)
    return out, state


@pytest.mark.parametrize("sid", SIDS)
def test_policy_reproduces_e10_decisions(ctx, sid):
    eng = _engine(ctx, sid)
    scen = eng.scenario
    cases = ctx["cases"]
    ref = cases[
        (cases.protocol == scen["protocol"])
        & (cases.fold == scen["fold"])
        & (cases.policy == "interval:abs")
        & (cases.alpha == 0.1)
        & (cases.selection == "e6_cv_tools")
        & (cases.margin == 0.0)
    ]
    for cstar in scen["calibration_tool_options"]:
        got, state = _replay(ctx, sid, cstar)
        r = ref[ref.cal_tool == cstar].set_index("tool")
        assert bool(r.alarm.iloc[0]) == (state.familiarity == "unfamiliar")
        if state.familiarity == "unfamiliar":
            assert state.calibration.status == "calibrated"
            assert len(state.calibration.measurements) == eng.bundle["policy"]["calibration_layers"]
        for tool, g in got.items():
            e = r.loc[tool]
            assert g["missed_worn_layers"] == e.missed_worn_layers
            assert g["unnecessary_inspections"] == e.unnecessary_inspections
            assert g["t_flag_s"] == pytest.approx(e.t_flag_s, abs=1e-3)


def test_features_from_raw_match_training_features(ctx, real_raw: Path):
    eng = InferenceEngine(load_bundle("LOMO-M3", ROOT, ctx["manifest"]), raw=real_raw)
    names = ctx["index"][ctx["index"].tool == 7].filename.iloc[[0, 50, 200]]
    for n in names:
        f = eng.features_from_raw(n)
        ref = ctx["feats"].loc[n]
        assert max(abs(v - ref[c]) for c, v in f.items()) == 0.0
    pred = eng.run_estimate(pd.DataFrame([eng.features_from_raw(n) for n in names]))
    e1 = pd.read_parquet(ROOT / "data" / "processed" / "e1_predictions.parquet")
    e1 = e1[
        (e1.protocol == "leave_one_machine_out")
        & (e1.fold == "M3")
        & (e1.model == "random_forest")
        & (e1.input_set == "force")
    ]
    assert np.abs(pred - e1.set_index("filename").pred.loc[names].to_numpy()).max() <= 1e-9
