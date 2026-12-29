"""E6: unfamiliar-machine detection. Does a warning fire on a new machine, and where the error is high?

Usage: python -m machinaiq.pipelines.e6_unfamiliar [--no-mlflow]

For every outer fold of both protocols (the same folds as E1-E3), each detector is calibrated on the
training tools only. The alarm threshold is the ``quantile`` of *familiar reference* scores: scores of
tools the detector never saw, from machines it knows. So the threshold aims at a known false-alarm
rate on new tools of known machines, and the test fold never influences it. Two calibrations
(``threshold_mode``):

- inner_tool (pre-registered): one inner validation tool, the same rotation as E2/E3.
- cv_tools (added after the inner_tool results showed the threshold depends strongly on which single
  tool calibrates it): every training tool scored by a detector fitted without it, pooled.

What the folds measure
- leave_one_tool_out: the test tool is new, its machine is known. Alarms here are false alarms.
- leave_one_machine_out: the test machine is new. Alarms here are detections.

Per fold: AUROC (test runs vs. the familiar reference runs), run-level and layer-level alarm rates (a layer
alarms when the median score of its runs exceeds the threshold), the alarm rate within the first
layer of each test tool (can the warning fire early?), and the Spearman correlation between a layer's
median score and the absolute layer error of E1's predictions (Random Forest on force; time-only).

Outputs
- reports/e6/fold_metrics.csv, reports/e6/summary.csv
- data/processed/e6_scores.parquet (one score per test run, per fold x input set x detector)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from machinaiq.config import PROJECT_ROOT, params
from machinaiq.evaluation.splits import grouped_folds
from machinaiq.features.leakage import assert_no_leakage
from machinaiq.features.signal import feature_groups
from machinaiq.models.novelty import NoveltyDetector, auroc

KEEP = ["filename", "machine", "tool", "layer", "cumulated_tool_contact_time", "wear"]
ERROR_MODELS = {"rf_force": ("random_forest", "force"), "time_only": ("time_only", "time")}


def inner_validation_tool(train_tools: np.ndarray, fold_index: int) -> int:
    """Same rule as ``machinaiq.models.nn.inner_validation_tool`` (kept torch-free here; a test pins it)."""
    tools = np.sort(np.unique(train_tools))
    return int(tools[fold_index % len(tools)])


def split_inner(feats: pd.DataFrame, train: np.ndarray, fold_index: int) -> tuple[np.ndarray, np.ndarray]:
    tools = feats["tool"].to_numpy()[train]
    is_val = tools == inner_validation_tool(tools, fold_index)
    return train[~is_val], train[is_val]


def layer_errors(preds: pd.DataFrame) -> pd.Series:
    """Absolute layer-level error |mean prediction - mean label|, indexed by (tool, layer)."""
    lay = preds.groupby(["tool", "layer"])[["wear", "pred"]].mean()
    return (lay["pred"] - lay["wear"]).abs()


def fold_report(scored: pd.DataFrame, val_scores: np.ndarray, thr: float, errors: dict) -> dict:
    s = scored["score"].to_numpy()
    lay = scored.groupby(["tool", "layer"])["score"].median()
    first = scored.groupby("tool")["layer"].transform("min") == scored["layer"]
    out = {
        "threshold": thr,
        "auroc_vs_reference": auroc(val_scores, s),
        "run_alarm_rate": float((s > thr).mean()),
        "layer_alarm_rate": float((lay > thr).mean()),
        "first_layer_alarm_rate": float((scored.loc[first, "score"] > thr).mean()),
        "n_runs": len(scored),
        "n_layers": len(lay),
    }
    for name, err in errors.items():
        e = err.reindex(lay.index)
        ok = e.notna().to_numpy()
        a, b = lay.to_numpy()[ok], e.to_numpy()[ok]
        defined = ok.sum() > 2 and np.ptp(a) > 0 and np.ptp(b) > 0
        out[f"spearman_{name}"] = float(spearmanr(a, b).statistic) if defined else np.nan
    return out


def _detector(cfg: dict, kind: str) -> NoveltyDetector:
    return NoveltyDetector(kind, k=cfg["knn_k"], n_estimators=cfg["if_n_estimators"], seed=cfg["seed"])


def calibrate(feats, X, train, fold_index, cfg, kind, mode):
    """Return (fitted detector, familiar reference scores, threshold), using training tools only.

    - inner_tool: fit on the training tools minus the inner validation tool; the reference scores are
      that tool's scores (the pre-registered design, shared with E2/E3).
    - cv_tools: every training tool is scored by a detector fitted without it; the pooled held-out
      scores are the reference, and the final detector is fitted on all training tools.
    """
    if mode == "inner_tool":
        inner, val = split_inner(feats, train, fold_index)
        det = _detector(cfg, kind).fit(X[inner])
        ref = det.score(X[val])
    elif mode == "cv_tools":
        tools = feats["tool"].to_numpy()[train]
        ref = np.concatenate(
            [
                _detector(cfg, kind).fit(X[train[tools != k]]).score(X[train[tools == k]])
                for k in np.unique(tools)
            ]
        )
        det = _detector(cfg, kind).fit(X[train])
    else:
        raise ValueError(f"unknown threshold mode {mode!r}")
    return det, ref, float(np.quantile(ref, cfg["quantile"]))


def run_e6(feats: pd.DataFrame, cfg: dict, e1_preds: pd.DataFrame | None = None):
    groups = feature_groups(list(feats.columns))
    rows, scores = [], []
    for protocol in cfg["protocols"]:
        for fi, fold in enumerate(grouped_folds(feats, protocol)):
            errors = {}
            if e1_preds is not None:
                p = e1_preds[(e1_preds.protocol == protocol) & (e1_preds.fold == fold.name)]
                for name, (model, inputs) in ERROR_MODELS.items():
                    errors[name] = layer_errors(p[(p.model == model) & (p.input_set == inputs)])
            for input_set in cfg["input_sets"]:
                cols = groups[input_set]
                assert_no_leakage(cols)
                X = feats[cols].to_numpy(float)
                for kind in cfg["detectors"]:
                    for mode in cfg["threshold_modes"]:
                        det, ref, thr = calibrate(feats, X, fold.train, fi, cfg, kind, mode)
                        scored = feats[KEEP].iloc[fold.test].copy()
                        scored["score"] = det.score(X[fold.test])
                        key = {
                            "protocol": protocol,
                            "fold": fold.name,
                            "input_set": input_set,
                            "detector": kind,
                            "threshold_mode": mode,
                        }
                        rows.append({**key, **fold_report(scored, ref, thr, errors)})
                        scored = scored.assign(**key, threshold=thr)
                        scores.append(scored)
    return pd.DataFrame(rows), pd.concat(scores, ignore_index=True)


def summarize(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    g = fold_metrics.groupby(["protocol", "threshold_mode", "input_set", "detector"])
    out = g.agg(
        folds=("fold", "count"),
        auroc_mean=("auroc_vs_reference", "mean"),
        auroc_min=("auroc_vs_reference", "min"),
        run_alarm_mean=("run_alarm_rate", "mean"),
        run_alarm_min=("run_alarm_rate", "min"),
        run_alarm_max=("run_alarm_rate", "max"),
        layer_alarm_mean=("layer_alarm_rate", "mean"),
        first_layer_alarm_mean=("first_layer_alarm_rate", "mean"),
        spearman_rf_force_mean=("spearman_rf_force", "mean"),
        spearman_time_only_mean=("spearman_time_only", "mean"),
    )
    return out.round(3).reset_index()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    cfg = params()["e6"]
    feats = pd.read_parquet(args.root / "data" / "processed" / "features.parquet")
    e1 = pd.read_parquet(args.root / "data" / "processed" / "e1_predictions.parquet")
    fold_metrics, scores = run_e6(feats, cfg, e1)
    summary = summarize(fold_metrics)
    out = args.root / "reports" / "e6"
    out.mkdir(parents=True, exist_ok=True)
    fold_metrics.round(4).to_csv(out / "fold_metrics.csv", index=False, lineterminator="\n")
    summary.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    scores.to_parquet(args.root / "data" / "processed" / "e6_scores.parquet", index=False)
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{(args.root / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("E6_unfamiliar")
        run_params = {
            k: v
            for k, v in cfg.items()
            if k not in ("protocols", "input_sets", "detectors", "threshold_modes")
        }
        for _, r in summary.iterrows():
            with mlflow.start_run(run_name=f"{r.protocol}|{r.threshold_mode}|{r.detector}|{r.input_set}"):
                mlflow.set_tags(
                    {
                        "protocol": r.protocol,
                        "threshold_mode": r.threshold_mode,
                        "detector": r.detector,
                        "input_set": r.input_set,
                    }
                )
                mlflow.log_params(run_params)
                mlflow.log_metrics(
                    {k: float(v) for k, v in r.items() if k.endswith(("mean", "min", "max")) and pd.notna(v)}
                )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
