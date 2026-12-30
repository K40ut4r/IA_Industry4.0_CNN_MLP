"""Platform artifacts: one verified bundle per evaluated replay scenario.

Usage: python -m machinaiq.pipelines.platform_artifacts

The experiments never saved their models. This stage re-materialises, for each of the twelve outer
folds (``machinaiq.serving.contract``), exactly what was evaluated there, with no setting changed:

- the E1 Random Forest on force features and the E1 time reference of that protocol;
- the E6 controller Isolation Forest with both thresholds (cv_tools, primary in E10; inner_tool,
  pre-registered), fitted by the E6 code itself (``calibrate``);
- the E10 calibration layers of that fold (from data/processed/e10_nested_predictions.parquet) and
  the E10 interval settings, so intervals are rebuilt by ``machinaiq.analysis.intervals.interval``.

Every bundle is verified before it is written, and the stage fails otherwise:
- Random Forest and time-model test predictions match the saved E1 predictions within
  ``platform.e1_tol``;
- detector scores on the held-out runs and both thresholds equal the saved E6 values exactly;
- the E10 calibration quantiles rebuilt from the bundle equal reports/e10/quantiles.csv.

Outputs
- artifacts/platform/<scenario>.joblib: the bundle (DVC-tracked, not in Git)
- artifacts/platform/run_index.parquet: replay index *without labels* (filename, machine, tool, run,
  contact time, layer). Layers come from the tool path (E0), not from the wear labels.
- reports/platform/manifest.json: contracts, configuration, hashes and verification results
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from machinaiq.analysis.intervals import interval
from machinaiq.config import PROJECT_ROOT, params
from machinaiq.evaluation.splits import grouped_folds
from machinaiq.features.leakage import assert_no_leakage
from machinaiq.features.signal import feature_groups
from machinaiq.models.classical import MachineTimeBaseline, TimeOnlyBaseline, make_model
from machinaiq.pipelines.e6_unfamiliar import calibrate
from machinaiq.serving.contract import INTERVAL_SOURCE, LOTO, TIME_MODEL, Scenario, check_scenario, scenarios

TIME_COL = "cumulated_tool_contact_time"
RUN_INDEX_COLS = ["filename", "machine", "tool", "run", TIME_COL, "layer"]
SERVED_METHODS = ("abs", "band", "norm", "qrf")  # CV+ needs every nested model; not served
BUNDLE_VERSION = 1


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _time_model(protocol: str):
    return (
        (MachineTimeBaseline(), [TIME_COL, "machine"])
        if protocol == LOTO
        else (TimeOnlyBaseline(), [TIME_COL])
    )


def build_bundle(s: Scenario, feats: pd.DataFrame, allp: dict, saved: dict) -> tuple[dict, dict]:
    """Fit and verify everything a scenario serves. ``saved`` holds the E1/E6/E10 reference values."""
    check_scenario(s)
    e1, e6, e10 = allp["e1"], allp["e6"], allp["e10"]
    fold = grouped_folds(feats, s.protocol)[s.fold_index]
    assert fold.name == s.fold
    groups = feature_groups(list(feats.columns))
    model_cols = groups[e10["base"]["input_set"]]
    fam_cfg = e10["policy"]["alarm"]
    fam_cols = groups[fam_cfg["input_set"]]
    assert_no_leakage(model_cols + fam_cols)
    y = feats["wear"].to_numpy(float)
    names = feats["filename"].to_numpy()
    verify: dict = {}

    X = feats[model_cols].iloc[fold.train].to_numpy()
    rf = make_model("random_forest", e1["models"]["random_forest"], e1["seed"]).set_params(n_jobs=1)
    rf.fit(X, y[fold.train])
    pred = rf.predict(feats[model_cols].iloc[fold.test].to_numpy())
    ref = saved["e1"][(s.protocol, s.fold, "random_forest", "force")].loc[names[fold.test]].to_numpy()
    verify["e1_rf_max_abs_diff"] = float(np.abs(pred - ref).max())

    tm, tcols = _time_model(s.protocol)
    tm.fit(feats[tcols].iloc[fold.train].to_numpy(), y[fold.train])
    tpred = tm.predict(feats[tcols].iloc[fold.test].to_numpy())
    tref = saved["e1"][(s.protocol, s.fold, *TIME_MODEL[s.protocol])].loc[names[fold.test]].to_numpy()
    verify["e1_time_max_abs_diff"] = float(np.abs(tpred - tref).max())

    Xf = feats[fam_cols].to_numpy(float)
    detectors = {}
    for mode in e6["threshold_modes"]:
        det, _, thr = calibrate(feats, Xf, fold.train, s.fold_index, e6, fam_cfg["detector"], mode)
        sc = det.score(Xf[fold.test])
        r = saved["e6"][(s.protocol, s.fold, mode)]
        verify[f"e6_{mode}_max_abs_score_diff"] = float(
            np.abs(sc - r.score.loc[names[fold.test]].to_numpy()).max()
        )
        verify[f"e6_{mode}_threshold_diff"] = float(abs(thr - r.threshold.iloc[0]))
        detectors[mode] = {"detector": det, "threshold": float(thr)}

    cal = {}
    qchecks = []
    nested = saved["nested"]
    sources = sorted(set(INTERVAL_SOURCE[s.protocol].values()))
    icfg = {k: e10[k] for k in ("sigma_floor", "band_edges", "band_min_layers", "band_min_tools")}
    for src in sources:
        c = nested[
            (nested.protocol == s.protocol)
            & (nested.fold == s.fold)
            & (nested.model == "random_forest")
            & (nested.source == src)
            & (nested.role == "cal")
        ].reset_index(drop=True)
        cal[src] = c
        for method in SERVED_METHODS:
            for alpha in e10["alphas"]:
                cc = c
                if method == "qrf":
                    cc = c.assign(lo=c[f"q{alpha / 2:g}"], hi=c[f"q{1 - alpha / 2:g}"])
                probe = pd.DataFrame(
                    {"tool": [-1], "layer": [0], "pred": [50.0], "sigma": [2.0], "lo": [40.0], "hi": [60.0]}
                )
                if method == "band":  # one probe per predicted band
                    probe = pd.DataFrame(
                        {
                            "tool": -1,
                            "layer": [0, 1, 2],
                            "pred": [25.0, 75.0, 125.0],
                            "sigma": 2.0,
                            "lo": 0.0,
                            "hi": 1.0,
                        }
                    )
                got = interval(probe, cc, method, alpha, icfg)
                exp = saved["quantiles"][
                    (saved["quantiles"].protocol == s.protocol)
                    & (saved["quantiles"].fold == s.fold)
                    & (saved["quantiles"].model == "random_forest")
                    & (saved["quantiles"].source == src)
                    & (saved["quantiles"].method == method)
                    & (saved["quantiles"].alpha == alpha)
                ]
                exp_q = sorted(exp.q.round(6).unique())
                got_q = sorted(got.q.astype(float).round(6).unique())
                # band: the probe covers every band; the report lists only bands that test layers fell in
                ok = set(exp_q) <= set(got_q) if method == "band" else exp_q == got_q
                qchecks.append(
                    {"source": src, "method": method, "alpha": alpha, "q": got_q, "matches_e10": bool(ok)}
                )
    verify["e10_quantiles_match"] = all(q["matches_e10"] for q in qchecks)

    bundle = {
        "bundle_version": BUNDLE_VERSION,
        "scenario": s.to_dict(),
        "feature_schema": {"model": model_cols, "familiarity": fam_cols},
        "rf": rf,
        "rf_leaves_train": rf.apply(X).astype(np.int32),
        "rf_y_train": y[fold.train],
        "time_model": tm,
        "time_cols": tcols,
        "detectors": detectors,
        "calibration": cal,
        "interval_config": {**icfg, "alphas": list(e10["alphas"]), "methods": list(SERVED_METHODS)},
        "policy": {**e10["policy"], "threshold_um": 100.0},
    }
    meta = {
        "scenario": s.to_dict(),
        "model": {
            "name": "random_forest",
            "input_set": e10["base"]["input_set"],
            "params": e1["models"]["random_forest"],
            "seed": e1["seed"],
            "n_jobs": 1,
            "n_features": len(model_cols),
        },
        "time_model": {"name": TIME_MODEL[s.protocol][0], "inputs": tcols},
        "feature_schema": {
            "model": model_cols,
            "familiarity": fam_cols,
            "n_model": len(model_cols),
            "n_familiarity": len(fam_cols),
        },
        "familiarity": {
            "detector": fam_cfg["detector"],
            "input_set": fam_cfg["input_set"],
            "params": {k: e6[k] for k in ("if_n_estimators", "seed", "quantile")},
            "thresholds": {m: d["threshold"] for m, d in detectors.items()},
            "primary_threshold_mode": "cv_tools",
            "first_layer_share": fam_cfg["first_layer_share"],
        },
        "intervals": {
            "sources": {k: v for k, v in INTERVAL_SOURCE[s.protocol].items()},
            "calibration_tools": {src: sorted(int(t) for t in c.tool.unique()) for src, c in cal.items()},
            "config": bundle["interval_config"],
            "quantiles": qchecks,
            "formal_guarantee": False,
        },
        "policy": bundle["policy"],
        "evidence": {
            "e1": "reports/e1/fold_metrics.csv",
            "e6": "reports/e6/fold_metrics.csv",
            "e8": "docs/E8_early_recalibration.md",
            "e10": "docs/E10_intervals_inspection.md",
        },
        "verification": verify,
    }
    return bundle, meta


def check(meta: dict, tol: float) -> list[str]:
    v, sid = meta["verification"], meta["scenario"]["scenario_id"]
    errs = []
    if v["e1_rf_max_abs_diff"] > tol or v["e1_time_max_abs_diff"] > tol:
        errs.append(
            f"{sid}: E1 not reproduced ({v['e1_rf_max_abs_diff']:.2e}, {v['e1_time_max_abs_diff']:.2e})"
        )
    for k, val in v.items():
        if k.startswith("e6_") and val != 0.0:
            errs.append(f"{sid}: {k} = {val!r} (must be exactly 0)")
    if not v["e10_quantiles_match"]:
        errs.append(f"{sid}: E10 calibration quantiles differ from reports/e10/quantiles.csv")
    return errs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = ap.parse_args(argv)
    root, allp = args.root, params()
    cfg = allp["platform"]
    proc = root / "data" / "processed"
    feats = pd.read_parquet(proc / "features.parquet")
    e1p = pd.read_parquet(proc / "e1_predictions.parquet")
    e6s = pd.read_parquet(proc / "e6_scores.parquet")
    fam = allp["e10"]["policy"]["alarm"]
    e6s = e6s[(e6s.input_set == fam["input_set"]) & (e6s.detector == fam["detector"])]
    saved = {
        "e1": {
            k: g.set_index("filename").pred
            for k, g in e1p.groupby(["protocol", "fold", "model", "input_set"])
        },
        "e6": {k: g.set_index("filename") for k, g in e6s.groupby(["protocol", "fold", "threshold_mode"])},
        "nested": pd.read_parquet(proc / "e10_nested_predictions.parquet"),
        "quantiles": pd.read_csv(root / "reports" / "e10" / "quantiles.csv"),
    }
    scen = scenarios(feats)
    print(f"{len(scen)} scenarios: {', '.join(s.scenario_id for s in scen)}")
    res = Parallel(n_jobs=cfg["n_jobs"], verbose=5)(
        delayed(build_bundle)(s, feats, allp, saved) for s in scen
    )
    errs = [e for _, m in res for e in check(m, cfg["e1_tol"])]
    if errs:
        raise AssertionError("artifact verification failed:\n" + "\n".join(errs))

    out = root / "artifacts" / "platform"
    out.mkdir(parents=True, exist_ok=True)
    index = feats[RUN_INDEX_COLS].sort_values(["tool", "run"]).reset_index(drop=True)
    index.to_parquet(out / "run_index.parquet", index=False)
    entries = []
    for bundle, meta in res:
        sid = meta["scenario"]["scenario_id"]
        path = out / f"{sid}.joblib"
        joblib.dump(bundle, path, compress=cfg["compress"])
        meta["bundle"] = {
            "path": f"artifacts/platform/{sid}.joblib",
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
        entries.append(meta)
    inputs = {
        p: sha256(root / p)
        for p in [
            "data/processed/features.parquet",
            "data/processed/e1_predictions.parquet",
            "data/processed/e6_scores.parquet",
            "data/processed/e10_nested_predictions.parquet",
            "reports/e10/quantiles.csv",
            "src/machinaiq/features/signal.py",
        ]
    }
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "mode": "replay of held-out folds; no model trained on all data is served",
        "run_index": {
            "path": "artifacts/platform/run_index.parquet",
            "sha256": sha256(out / "run_index.parquet"),
            "columns": RUN_INDEX_COLS,
            "labels_included": False,
        },
        "inputs_sha256": inputs,
        "e1_tolerance": cfg["e1_tol"],
        "scenarios": entries,
    }
    rep = root / "reports" / "platform"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n"
    )
    for m in entries:
        v = m["verification"]
        e6max = max(val for k, val in v.items() if k.startswith("e6_"))
        sid, mb = m["scenario"]["scenario_id"], m["bundle"]["bytes"] / 1e6
        print(
            f"{sid:8s} rf {v['e1_rf_max_abs_diff']:.1e} time {v['e1_time_max_abs_diff']:.1e} e6 {e6max:.1e}"
        )
        print(f"{'':8s} e10 quantiles match {v['e10_quantiles_match']}  {mb:.1f} MB")


if __name__ == "__main__":
    main()
