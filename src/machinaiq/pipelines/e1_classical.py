"""E1: baselines and classical regressors under grouped validation.

Usage: python -m machinaiq.pipelines.e1_classical [--no-mlflow]

For every protocol (leave-one-tool-out, leave-one-machine-out) and every fold:
- train_mean: predicts the training mean
- time_only:  isotonic wear(contact time), pooled over the training tools
- time_per_machine (leave-one-tool-out only): the same, fitted on the test machine's other tools
- random_forest, xgboost, svr: on force, controller and force+controller features
Hyperparameters are fixed in params.yaml (no tuning), so no test fold influences any choice.

Outputs
- reports/e1/fold_metrics.csv: one row per protocol x model x input set x fold
- reports/e1/summary.csv: mean and std over folds, and how many folds beat time_only
- data/processed/e1_predictions.parquet: every out-of-fold prediction
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from machinaiq.config import PROJECT_ROOT, params
from machinaiq.evaluation.metrics import regression_report
from machinaiq.evaluation.splits import grouped_folds
from machinaiq.features.leakage import assert_no_leakage
from machinaiq.features.signal import feature_groups
from machinaiq.models.classical import (
    MachineTimeBaseline,
    TimeOnlyBaseline,
    TrainMeanBaseline,
    make_model,
)

KEEP = ["filename", "machine", "tool", "layer", "cumulated_tool_contact_time", "wear"]
TIME_COL = "cumulated_tool_contact_time"


def run_e1(feats: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = feature_groups(list(feats.columns))
    y = feats["wear"].to_numpy(float)
    preds, rows = [], []
    for protocol in cfg["protocols"]:
        for fold in grouped_folds(feats, protocol):
            jobs = [("train_mean", "none", TrainMeanBaseline(), [TIME_COL])]
            # The only place contact time is allowed as an input: it is the baseline's whole point.
            jobs.append(("time_only", "time", TimeOnlyBaseline(), [TIME_COL]))
            if protocol == "leave_one_tool_out":
                jobs.append(
                    ("time_per_machine", "time+machine", MachineTimeBaseline(), [TIME_COL, "machine"])
                )
            for model_name, hp in cfg["models"].items():
                for input_set in cfg["input_sets"]:
                    cols = groups[input_set]
                    assert_no_leakage(cols)
                    jobs.append((model_name, input_set, make_model(model_name, hp, cfg["seed"]), cols))
            for model_name, input_set, est, cols in jobs:
                t0 = time.perf_counter()
                est.fit(feats[cols].iloc[fold.train].to_numpy(), y[fold.train])
                out = feats[KEEP].iloc[fold.test].copy()
                out["pred"] = est.predict(feats[cols].iloc[fold.test].to_numpy())
                out[["protocol", "fold", "model", "input_set"]] = protocol, fold.name, model_name, input_set
                preds.append(out)
                rep = regression_report(out)
                rows.append(
                    {
                        "protocol": protocol,
                        "fold": fold.name,
                        "model": model_name,
                        "input_set": input_set,
                        "n_train": len(fold.train),
                        **rep,
                        "fit_s": round(time.perf_counter() - t0, 2),
                    }
                )
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def summarize(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean/std/worst over folds, and how often each model beats the strongest time-only reference
    for that protocol (time_per_machine for leave-one-tool-out, time_only for leave-one-machine-out)."""
    keys = ["protocol", "model", "input_set"]
    reference = {"leave_one_tool_out": "time_per_machine", "leave_one_machine_out": "time_only"}
    ref = fold_metrics[fold_metrics.model == fold_metrics.protocol.map(reference)].set_index(
        ["protocol", "fold"]
    )["layer_mae"]
    ref_mae = ref.reindex(pd.MultiIndex.from_frame(fold_metrics[["protocol", "fold"]])).to_numpy()
    fm = fold_metrics.assign(
        beats_time_ref=fold_metrics.layer_mae.to_numpy() < ref_mae, abs_bias=fold_metrics.layer_bias.abs()
    )
    out = fm.groupby(keys).agg(
        folds=("fold", "size"),
        layer_mae_mean=("layer_mae", "mean"),
        layer_mae_std=("layer_mae", "std"),
        layer_mae_worst=("layer_mae", "max"),
        layer_rmse_mean=("layer_rmse", "mean"),
        run_mae_mean=("run_mae", "mean"),
        abs_bias_mean=("abs_bias", "mean"),
        eol_layer_mae_mean=("eol_layer_mae", "mean"),
        eol_layer_bias_mean=("eol_layer_bias", "mean"),
        folds_beating_time_ref=("beats_time_ref", "sum"),
    )
    return out.round(2).reset_index().sort_values(["protocol", "layer_mae_mean"])


def log_mlflow(fold_metrics: pd.DataFrame, summary: pd.DataFrame, cfg: dict, tracking_uri: str) -> None:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("E1_classical")
    for (protocol, model, input_set), g in fold_metrics.groupby(["protocol", "model", "input_set"]):
        with mlflow.start_run(run_name=f"{protocol}|{model}|{input_set}"):
            mlflow.set_tags(
                {"protocol": protocol, "model": model, "input_set": input_set, "experiment": "E1"}
            )
            mlflow.log_params({"seed": cfg["seed"], **cfg["models"].get(model, {})})
            for _, r in g.iterrows():
                for m in ("layer_mae", "layer_rmse", "layer_bias", "run_mae", "eol_layer_mae"):
                    mlflow.log_metric(f"{r.fold}_{m}", r[m])
            s = summary[
                (summary.protocol == protocol) & (summary.model == model) & (summary.input_set == input_set)
            ]
            for c in ("layer_mae_mean", "layer_mae_std", "layer_mae_worst", "abs_bias_mean"):
                mlflow.log_metric(c, float(s[c].iloc[0]))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    cfg = params()["e1"]
    feats = pd.read_parquet(args.root / "data" / "processed" / "features.parquet")
    fold_metrics, preds = run_e1(feats, cfg)
    summary = summarize(fold_metrics)
    out = args.root / "reports" / "e1"
    out.mkdir(parents=True, exist_ok=True)
    fold_metrics.round(3).to_csv(out / "fold_metrics.csv", index=False, lineterminator="\n")
    summary.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    preds.to_parquet(args.root / "data" / "processed" / "e1_predictions.parquet", index=False)
    if not args.no_mlflow:
        log_mlflow(fold_metrics, summary, cfg, f"sqlite:///{(args.root / 'mlflow.db').as_posix()}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
