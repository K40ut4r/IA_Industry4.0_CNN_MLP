"""E10: cross-fitted, tool-level calibrated intervals and an inspection policy.

Usage: python -m machinaiq.pipelines.e10_intervals

Base model: the E1 Random Forest on force features. The E1 models were not saved, so the final model
of every fold is refitted in memory and must reproduce the saved E1 test predictions (max abs
difference <= ``e10.repro_tol``), as in E7. Nothing in E1-E9 is written.

Calibration predictions come from **nested** models that never saw the test tool or machine:

- leave_one_tool_out, test tool T, source ``nested_tools``: for every other tool c, a model trained
  on the 7 tools other than T and c predicts c (calibration) and T (for CV+).
- leave_one_machine_out, test machine M:
  - ``naive_tools``: for each of the 6 training tools c, a model trained on the other 5 predicts c.
    In-distribution calibration: what a system that never left its known machines would have.
  - ``cross_machine``: for each training machine m, a model trained on the other training machine
    predicts m's tools. The only calibration errors that contain a machine shift.

No interval has a formal finite-sample guarantee (see ``machinaiq.analysis.intervals``). Coverage is
measured, never assumed. The time-only reference (time per machine for unseen tools, time only for
unseen machines) gets method A with the same nesting.

Inspection policy (``e10.policy``): an inspection is triggered when the interval upper bound (or the
point estimate) reaches 100 um minus a margin. The E6 alarm (controller Isolation Forest) is decided
once per machine from the first layer of the first tool cut. On an unfamiliar machine one designated
calibration tool is inspected at its first 8 layers (simulated inspections: the dataset's
*interpolated* labels, not microscope readings); E8's offset is then applied to the rest of that tool
and to the machine's other tools, and the interval keeps its width (shifted, never narrowed). In
leave_one_tool_out there is no cross-machine interval, so a (false) alarm keeps the nested interval
and only adds the 8 inspections and the offset.

Outputs (reports/e10/)
- reproduction.csv: refits vs saved E1 predictions (RF and time models)
- quantiles.csv: q, k, n and the cap flag per fold x source x method x target
- coverage.csv: layer and whole-tool coverage and width, overall / per machine / per true wear band
- bootstrap.csv: coverage and width intervals over test tools resampled with replacement
- naive_vs_cross.csv: the two unseen-machine calibration sources side by side, per machine
- label_sensitivity.csv: coverage when all labels (calibration and test) follow E9's scenarios
- policy_cases.csv, policy_summary.csv, alarm_effect.csv: inspection decisions and their cost
- data/processed/e10_nested_predictions.parquet, data/processed/e10_intervals.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from machinaiq.analysis.intervals import (
    bootstrap_coverage,
    coverage_table,
    interval,
    machine_alarm,
    qrf_quantiles,
    simulate_tool,
)
from machinaiq.analysis.label_robustness import build_operators, draw_layer_errors
from machinaiq.config import PROJECT_ROOT, params
from machinaiq.evaluation.metrics import EOL_UM
from machinaiq.features.signal import feature_groups
from machinaiq.models.classical import MachineTimeBaseline, TimeOnlyBaseline, make_model

LOTO, LOMO = "leave_one_tool_out", "leave_one_machine_out"
TIME_COL = "cumulated_tool_contact_time"
KEY = ["protocol", "fold", "source", "role", "unit"]


def quantile_levels(alphas: list[float]) -> list[float]:
    return sorted({round(a / 2, 6) for a in alphas} | {round(1 - a / 2, 6) for a in alphas})


def jobs_for(feats: pd.DataFrame) -> list[dict]:
    """Every fit E10 needs: final models and nested calibration models, with their targets."""
    tools = sorted(feats.tool.unique())
    machine_of = feats.groupby("tool").machine.first().to_dict()
    jobs = []
    for t in tools:
        fold = f"T{t}"
        jobs.append(
            {
                "protocol": LOTO,
                "fold": fold,
                "source": "final",
                "unit": "",
                "train": [x for x in tools if x != t],
                "cal": [],
                "test": [t],
            }
        )
        for c in tools:
            if c != t:
                train = [x for x in tools if x not in (t, c)]
                jobs.append(
                    {
                        "protocol": LOTO,
                        "fold": fold,
                        "source": "nested_tools",
                        "unit": f"T{c}",
                        "train": train,
                        "cal": [c],
                        "test": [t],
                    }
                )
    for m in sorted(feats.machine.unique()):
        fold, mt = f"M{m}", [t for t in tools if machine_of[t] == m]
        rest = [t for t in tools if machine_of[t] != m]
        jobs.append(
            {
                "protocol": LOMO,
                "fold": fold,
                "source": "final",
                "unit": "",
                "train": rest,
                "cal": [],
                "test": mt,
            }
        )
        for c in rest:
            jobs.append(
                {
                    "protocol": LOMO,
                    "fold": fold,
                    "source": "naive_tools",
                    "unit": f"T{c}",
                    "train": [x for x in rest if x != c],
                    "cal": [c],
                    "test": mt,
                }
            )
        for k in sorted({machine_of[t] for t in rest}):
            cal = [t for t in rest if machine_of[t] == k]
            jobs.append(
                {
                    "protocol": LOMO,
                    "fold": fold,
                    "source": "cross_machine",
                    "unit": f"M{k}",
                    "train": [t for t in rest if machine_of[t] != k],
                    "cal": cal,
                    "test": mt,
                }
            )
    return jobs


def _layer_frame(
    meta: pd.DataFrame, pred: np.ndarray, trees: np.ndarray | None, qv: np.ndarray | None, qs: list[float]
) -> pd.DataFrame:
    runs = meta.assign(pred=pred)
    keys = ["machine", "tool", "layer"]
    lay = runs.groupby(keys).agg(wear=("wear", "mean"), c=(TIME_COL, "mean"), pred=("pred", "mean"))
    if trees is not None:
        codes = runs.groupby(keys).ngroup().to_numpy()
        per_tree = pd.DataFrame(trees.T).groupby(codes).mean().to_numpy()  # (n_layers, n_trees)
        lay["sigma"] = per_tree.std(axis=1)
        qd = pd.DataFrame(qv, columns=[f"q{q:g}" for q in qs]).groupby(codes).mean()
        for col in qd.columns:
            lay[col] = qd[col].to_numpy()
    return lay.reset_index()


def _fit_rf(feats, cols, job, hp, seed, qs, saved):
    tr = feats.tool.isin(job["train"]).to_numpy()
    X, y = feats[cols].to_numpy(float), feats["wear"].to_numpy(float)
    est = make_model("random_forest", hp, seed).set_params(n_jobs=1).fit(X[tr], y[tr])
    leaves_tr = est.apply(X[tr])
    out, repro = [], None
    for role, targets in (("cal", job["cal"]), ("test", job["test"])):
        if not targets:
            continue
        te = feats.tool.isin(targets).to_numpy()
        pred = est.predict(X[te])
        if job["source"] == "final":
            diff = float(np.abs(pred - saved.loc[feats.filename[te]].to_numpy()).max())
            repro = {
                "protocol": job["protocol"],
                "fold": job["fold"],
                "model": "random_forest",
                "n_test": int(te.sum()),
                "max_abs_diff": diff,
            }
        trees = np.stack([t.predict(X[te]) for t in est.estimators_])
        qv = qrf_quantiles(leaves_tr, est.apply(X[te]), y[tr], qs)
        lay = _layer_frame(feats.loc[te, ["machine", "tool", "layer", "wear", TIME_COL]], pred, trees, qv, qs)
        out.append(
            lay.assign(
                protocol=job["protocol"], fold=job["fold"], source=job["source"], unit=job["unit"], role=role
            )
        )
    return pd.concat(out, ignore_index=True), repro


def _fit_time(feats, job, saved):
    per_machine = job["protocol"] == LOTO
    cols = [TIME_COL, "machine"] if per_machine else [TIME_COL]
    est = MachineTimeBaseline() if per_machine else TimeOnlyBaseline()
    tr = feats.tool.isin(job["train"]).to_numpy()
    est.fit(feats.loc[tr, cols].to_numpy(float), feats.loc[tr, "wear"].to_numpy(float))
    out, repro = [], None
    for role, targets in (("cal", job["cal"]), ("test", job["test"])):
        if not targets:
            continue
        te = feats.tool.isin(targets).to_numpy()
        pred = est.predict(feats.loc[te, cols].to_numpy(float))
        if job["source"] == "final":
            diff = float(np.abs(pred - saved.loc[feats.filename[te]].to_numpy()).max())
            repro = {
                "protocol": job["protocol"],
                "fold": job["fold"],
                "model": "time",
                "n_test": int(te.sum()),
                "max_abs_diff": diff,
            }
        lay = _layer_frame(
            feats.loc[te, ["machine", "tool", "layer", "wear", TIME_COL]], pred, None, None, []
        )
        out.append(
            lay.assign(
                protocol=job["protocol"], fold=job["fold"], source=job["source"], unit=job["unit"], role=role
            )
        )
    return pd.concat(out, ignore_index=True), repro


def build_intervals(
    nested: pd.DataFrame, cfg: dict, label_error: pd.Series | None = None, methods=None, alphas=None
) -> pd.DataFrame:
    """Intervals for every protocol x fold x calibration source x model x method x alpha."""
    lay = nested
    if label_error is not None:
        e = label_error.reindex(pd.MultiIndex.from_frame(lay[["tool", "layer"]])).to_numpy()
        lay = lay.assign(wear=lay.wear.to_numpy() + e)
    methods = methods or cfg["methods"]
    alphas = alphas or cfg["alphas"]
    out = []
    for (protocol, fold, model), g in lay.groupby(["protocol", "fold", "model"]):
        test = g[(g.source == "final") & (g.role == "test")]
        for source in sorted(set(g.source) - {"final"}):
            s = g[g.source == source]
            cal, cal_on_test = s[s.role == "cal"], s[s.role == "test"]
            for method in methods if model == "random_forest" else ["abs"]:
                q_cols = method == "qrf"
                for alpha in alphas:
                    t, c = test, cal
                    if q_cols:
                        lo, hi = f"q{alpha / 2:g}", f"q{1 - alpha / 2:g}"
                        t = t.assign(lo=t[lo], hi=t[hi])
                        c = c.assign(lo=c[lo], hi=c[hi])
                    iv = interval(t, c, method, alpha, cfg, cal_on_test)
                    out.append(
                        iv.assign(
                            protocol=protocol,
                            fold=fold,
                            model=model,
                            source=source,
                            method=method,
                            alpha=alpha,
                        )
                    )
    keep = [
        "protocol",
        "fold",
        "model",
        "source",
        "method",
        "alpha",
        "machine",
        "tool",
        "layer",
        "c",
        "wear",
        "pred",
        "lower",
        "upper",
        "width",
        "q",
        "k",
        "n",
        "capped",
        "flag",
    ]
    return pd.concat(out, ignore_index=True)[keep]


def coverage_outputs(iv: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    by = ["protocol", "source", "model", "method", "alpha"]
    edges = cfg["eval_band_edges"]
    labels = (
        [f"<{edges[0]:g}"]
        + [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
        + [f">={edges[-1]:g}"]
    )
    iv = iv.assign(
        true_band=pd.Categorical(np.array(labels)[np.searchsorted(edges, iv.wear, side="right")], labels)
    )
    parts = [coverage_table(iv, by).assign(group_type="overall", group="all")]
    parts.append(
        coverage_table(iv, [*by, "machine"]).rename(columns={"machine": "group"}).assign(group_type="machine")
    )
    b = (
        coverage_table(iv, [*by, "true_band"])
        .rename(columns={"true_band": "group"})
        .assign(group_type="true_wear_band")
    )
    parts.append(b[b.n_layers > 0])
    cov = pd.concat(parts, ignore_index=True)
    cov["group"] = cov.group.astype(str)
    cov.insert(5, "nominal_target", 1 - cov.alpha)
    cov.insert(6, "formal_guarantee", "none (cross-fitted, empirical)")
    return cov


def bootstrap_outputs(iv: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for key, g in iv.groupby(["protocol", "source", "model", "method", "alpha"]):
        rows.append(
            {
                **dict(zip(["protocol", "source", "model", "method", "alpha"], key, strict=True)),
                **bootstrap_coverage(g, cfg["n_boot"], cfg["seed"]),
            }
        )
    return pd.DataFrame(rows)


def label_sensitivity(nested: pd.DataFrame, ops, cfg: dict, e9: dict) -> pd.DataFrame:
    rng = np.random.default_rng(e9["seed"])
    rows = []
    for sc in e9["scenarios"]:
        for sigma in sc["sigmas"]:
            for d in range(cfg["label_draws"]):
                err = draw_layer_errors(ops, sc["name"], sigma, rng)
                iv = build_intervals(nested, cfg, err, cfg["label_methods"])
                cov = coverage_table(iv, ["protocol", "source", "model", "method", "alpha"])
                rows.append(cov.assign(scenario=sc["name"], sigma=float(sigma), draw=d))
    d = pd.concat(rows, ignore_index=True)
    return (
        d.groupby(["protocol", "source", "model", "method", "alpha", "scenario", "sigma"])
        .agg(
            draws=("draw", "nunique"),
            layer_coverage_mean=("layer_coverage", "mean"),
            layer_coverage_p05=("layer_coverage", lambda x: x.quantile(0.05)),
            layer_coverage_p95=("layer_coverage", lambda x: x.quantile(0.95)),
            width_mean=("width_mean", "mean"),
        )
        .reset_index()
    )


def _decision(lay: pd.DataFrame, use_interval: bool) -> np.ndarray:
    return np.maximum(lay.upper, lay.pred).to_numpy(float) if use_interval else lay.pred.to_numpy(float)


def policy_cases(iv: pd.DataFrame, nested: pd.DataFrame, alarms: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Every inspection policy on every case. A case = (protocol, fold, calibration tool c*)."""
    pol = cfg["policy"]
    n_cal = pol["calibration_layers"]
    familiar = {LOTO: "nested_tools", LOMO: "naive_tools"}
    unfamiliar = {LOTO: "nested_tools", LOMO: "cross_machine"}
    final = nested[(nested.source == "final") & (nested.role == "test")]
    rows = []

    def run(protocol, fold, cstar, tools_lay, name, decision_by_tool, margin, extra):
        thr = EOL_UM - margin
        for tool, lay in tools_lay.items():
            r = simulate_tool(lay, decision_by_tool[tool], thr)
            rows.append(
                {
                    "protocol": protocol,
                    "fold": fold,
                    "cal_tool": cstar,
                    "tool": tool,
                    "policy": name,
                    "margin": margin,
                    **extra,
                    **r,
                }
            )

    variants = [(m, a) for m in cfg["methods"] for a in cfg["alphas"]]
    for (protocol, fold), g in iv[iv.model == "random_forest"].groupby(["protocol", "fold"]):
        test_tools = sorted(g.tool.unique())
        fl = final[(final.protocol == protocol) & (final.fold == fold) & (final.model == "random_forest")]
        tl = final[(final.protocol == protocol) & (final.fold == fold) & (final.model == "time")]
        for cstar in test_tools:
            first = fl[fl.tool == cstar].sort_values("c").head(n_cal)
            delta = float((first.wear - first.pred).mean())
            cal_layers = set(first.layer)

            def shaped(lay, alarm, tool, cstar=cstar, cal_layers=cal_layers, delta=delta):
                lay = lay.sort_values("c").copy()
                if alarm:
                    adj = ~((lay.tool == cstar) & lay.layer.isin(cal_layers))
                    for col in ("pred", "lower", "upper"):
                        lay.loc[adj, col] = lay.loc[adj, col] + delta
                return lay

            for margin in pol["margins"]:
                for sel in pol["selections"]:
                    if sel in ("never_alarm", "always_alarm"):
                        alarm = sel == "always_alarm"
                    else:
                        alarm = bool(alarms.loc[(protocol, fold, cstar, sel)])
                    for method, alpha in variants:
                        src = unfamiliar[protocol] if alarm else familiar[protocol]
                        sub = g[(g.source == src) & (g.method == method) & (g.alpha == alpha)]
                        lays = {t: shaped(sub[sub.tool == t], alarm, t) for t in test_tools}
                        dec = {}
                        for t, lay in lays.items():
                            d = _decision(lay, True)
                            if alarm and t == cstar:
                                inspected = lay.layer.isin(cal_layers).to_numpy()
                                d = np.where(inspected & (lay.wear.to_numpy() >= EOL_UM), np.inf, d)
                            dec[t] = d
                        primary = method == pol["primary"]["method"] and alpha == pol["primary"]["alpha"]
                        run(
                            protocol,
                            fold,
                            cstar,
                            lays,
                            f"interval:{method}",
                            dec,
                            margin,
                            {
                                "alpha": alpha,
                                "selection": sel,
                                "alarm": alarm,
                                "source": src,
                                "primary": primary,
                                "calibration_inspections": n_cal if alarm else 0,
                            },
                        )
                lays = {t: fl[fl.tool == t].sort_values("c") for t in test_tools}
                run(
                    protocol,
                    fold,
                    cstar,
                    lays,
                    "point_estimate",
                    {t: _decision(lay, False) for t, lay in lays.items()},
                    margin,
                    {
                        "alpha": np.nan,
                        "selection": "never_alarm",
                        "alarm": False,
                        "source": "",
                        "primary": False,
                        "calibration_inspections": 0,
                    },
                )
                sub = iv[
                    (iv.protocol == protocol)
                    & (iv.fold == fold)
                    & (iv.model == "time")
                    & (iv.source == familiar[protocol])
                    & (iv.alpha == pol["primary"]["alpha"])
                ]
                lays = {t: sub[sub.tool == t].sort_values("c") for t in test_tools}
                run(
                    protocol,
                    fold,
                    cstar,
                    lays,
                    "time_interval:abs",
                    {t: _decision(lay, True) for t, lay in lays.items()},
                    margin,
                    {
                        "alpha": pol["primary"]["alpha"],
                        "selection": "never_alarm",
                        "alarm": False,
                        "source": familiar[protocol],
                        "primary": False,
                        "calibration_inspections": 0,
                    },
                )
                lays = {t: tl[tl.tool == t].sort_values("c") for t in test_tools}
                run(
                    protocol,
                    fold,
                    cstar,
                    lays,
                    "always_inspect",
                    {t: np.full(len(lay), np.inf) for t, lay in lays.items()},
                    margin,
                    {
                        "alpha": np.nan,
                        "selection": "",
                        "alarm": False,
                        "source": "",
                        "primary": False,
                        "calibration_inspections": 0,
                    },
                )
            lays = {t: tl[tl.tool == t].sort_values("c") for t in test_tools}
            run(
                protocol,
                fold,
                cstar,
                lays,
                "oracle (unattainable: knows the true label)",
                {t: lay.wear.to_numpy(float) for t, lay in lays.items()},
                0.0,
                {
                    "alpha": np.nan,
                    "selection": "",
                    "alarm": False,
                    "source": "",
                    "primary": False,
                    "calibration_inspections": 0,
                },
            )
            if protocol == LOTO:
                break  # one tool per fold: the case is the tool itself
    return pd.DataFrame(rows)


def policy_summary(cases: pd.DataFrame) -> pd.DataFrame:
    keys = ["protocol", "policy", "alpha", "selection", "margin", "primary"]
    c = cases.assign(missed=cases.missed_worn_layers > 0)
    per_case = c.groupby([*keys, "fold", "cal_tool"], dropna=False).agg(
        calibration_inspections=("calibration_inspections", "first"), alarm=("alarm", "first")
    )
    out = c.groupby(keys, dropna=False).agg(
        tool_evaluations=("tool", "size"),
        missed_tools=("missed", "sum"),
        missed_worn_layers=("missed_worn_layers", "sum"),
        unnecessary_inspections_per_tool=("unnecessary_inspections", "mean"),
        lead_time_s_mean=("lead_time_s", "mean"),
        lead_time_s_min=("lead_time_s", "min"),
        never_flagged=("flagged", lambda f: int((~f).sum())),
        label_censored=("label_censored", "sum"),
    )
    pc = per_case.groupby(level=keys, dropna=False).agg(
        cases=("alarm", "size"),
        alarm_rate=("alarm", "mean"),
        calibration_inspections_per_case=("calibration_inspections", "mean"),
    )
    return out.join(pc).reset_index()


def alarm_table(e6: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Machine-level alarm per case (protocol, fold, calibration tool) and E6 threshold mode."""
    pol = cfg["policy"]["alarm"]
    s = e6[(e6.input_set == pol["input_set"]) & (e6.detector == pol["detector"])]
    rows = []
    for (protocol, fold, mode, tool), g in s.groupby(["protocol", "fold", "threshold_mode", "tool"]):
        first = g[g.layer == g.layer.min()]
        rows.append(
            {
                "protocol": protocol,
                "fold": fold,
                "cal_tool": int(tool),
                "selection": f"e6_{mode}",
                "alarm": machine_alarm(
                    first.score.to_numpy(), float(first.threshold.iloc[0]), pol["first_layer_share"]
                ),
            }
        )
    return pd.DataFrame(rows).set_index(["protocol", "fold", "cal_tool", "selection"]).alarm


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = ap.parse_args(argv)
    allp = params()
    cfg, e1 = allp["e10"], allp["e1"]
    root = args.root
    feats = pd.read_parquet(root / "data" / "processed" / "features.parquet")
    cols = feature_groups(list(feats.columns))[cfg["base"]["input_set"]]
    e1p = pd.read_parquet(root / "data" / "processed" / "e1_predictions.parquet")
    qs = quantile_levels(cfg["alphas"])

    def saved(protocol, fold, model, input_set):
        s = e1p[
            (e1p.protocol == protocol)
            & (e1p.fold == fold)
            & (e1p.model == model)
            & (e1p.input_set == input_set)
        ]
        return s.set_index("filename").pred

    jobs = jobs_for(feats)
    time_name = cfg["time_models"]
    rf_saved = {
        (j["protocol"], j["fold"]): saved(
            j["protocol"], j["fold"], cfg["base"]["model"], cfg["base"]["input_set"]
        )
        for j in jobs
        if j["source"] == "final"
    }
    tm_saved = {
        (j["protocol"], j["fold"]): saved(j["protocol"], j["fold"], *time_name[j["protocol"]])
        for j in jobs
        if j["source"] == "final"
    }
    print(
        f"{len(jobs)} Random Forest fits ({sum(j['source'] == 'final' for j in jobs)} final, the rest nested)"
    )
    res = Parallel(n_jobs=cfg["n_jobs"], verbose=5)(
        delayed(_fit_rf)(
            feats,
            cols,
            j,
            e1["models"]["random_forest"],
            e1["seed"],
            qs,
            rf_saved.get((j["protocol"], j["fold"])),
        )
        for j in jobs
    )
    tres = [_fit_time(feats, j, tm_saved.get((j["protocol"], j["fold"]))) for j in jobs]
    nested = pd.concat(
        [r[0].assign(model="random_forest") for r in res] + [r[0].assign(model="time") for r in tres],
        ignore_index=True,
    )
    repro = pd.DataFrame([r[1] for r in res + tres if r[1] is not None])
    if (repro.max_abs_diff > cfg["repro_tol"]).any():
        raise AssertionError(f"refit differs from E1:\n{repro[repro.max_abs_diff > cfg['repro_tol']]}")
    print(f"{len(repro)} final refits reproduce E1 (max abs difference {repro.max_abs_diff.max():.1e})")
    for j in jobs:  # leakage guard: no nested model saw its fold's test tools
        assert not set(j["train"]) & set(j["test"]) and not set(j["train"]) & set(j["cal"])

    iv = build_intervals(nested, cfg)
    quant = (
        iv.groupby(
            ["protocol", "fold", "model", "source", "method", "alpha", "q", "k", "n", "capped", "flag"],
            dropna=False,
        )
        .size()
        .rename("test_layers")
        .reset_index()
    )
    cov = coverage_outputs(iv, cfg)
    boot = bootstrap_outputs(iv, cfg)
    m = cov[(cov.protocol == LOMO) & (cov.group_type.isin(["overall", "machine"]))]
    nvc = m.pivot_table(
        index=["model", "method", "alpha", "group"],
        columns="source",
        values=["layer_coverage", "width_mean"],
        aggfunc="first",
    )
    nvc.columns = [f"{a}_{b}" for a, b in nvc.columns]
    nvc = nvc.reset_index()

    runs = feats[["tool", "layer", TIME_COL]].rename(columns={TIME_COL: "c"}).astype({"c": float})
    sens = label_sensitivity(nested, build_operators(runs), cfg, allp["e9"])

    e6 = pd.read_parquet(root / "data" / "processed" / "e6_scores.parquet")
    alarms = alarm_table(e6, cfg)
    cases = policy_cases(iv, nested, alarms, cfg)
    summ = policy_summary(cases)
    prim = cfg["policy"]["primary"]
    eff = summ[(summ.policy == f"interval:{prim['method']}") & (summ.alpha == prim["alpha"])]

    out = root / "reports" / "e10"
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "reproduction": repro,
        "quantiles": quant,
        "coverage": cov,
        "bootstrap": boot,
        "naive_vs_cross": nvc,
        "label_sensitivity": sens,
        "policy_cases": cases,
        "policy_summary": summ,
        "alarm_effect": eff,
    }
    for name, t in tables.items():
        t.round(6).to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    nested.to_parquet(root / "data" / "processed" / "e10_nested_predictions.parquet", index=False)
    iv.to_parquet(root / "data" / "processed" / "e10_intervals.parquet", index=False)
    show = cov[(cov.group_type == "overall") & (cov.model == "random_forest")]
    print(
        show[["protocol", "source", "method", "alpha", "layer_coverage", "tool_coverage", "width_mean"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
