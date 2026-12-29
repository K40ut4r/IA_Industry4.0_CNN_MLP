"""MLflow logging shared by the experiment pipelines (one MLflow run per protocol x model x inputs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

FOLD_METRICS = ("layer_mae", "layer_rmse", "layer_bias", "run_mae", "eol_layer_mae")
SUMMARY_METRICS = (
    "layer_mae_mean",
    "layer_mae_std",
    "layer_mae_worst",
    "abs_bias_mean",
    "eol_layer_mae_mean",
)


def tracking_uri(root: Path) -> str:
    return f"sqlite:///{(root / 'mlflow.db').as_posix()}"


def log_experiment(
    experiment: str,
    fold_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    run_params: dict[str, dict[str, Any]],
    uri: str,
) -> None:
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    for (protocol, model, input_set), g in fold_metrics.groupby(["protocol", "model", "input_set"]):
        with mlflow.start_run(run_name=f"{protocol}|{model}|{input_set}"):
            mlflow.set_tags(
                {"protocol": protocol, "model": model, "input_set": input_set, "experiment": experiment}
            )
            mlflow.log_params(run_params.get(model, {}))
            for _, r in g.iterrows():
                for m in FOLD_METRICS:
                    if m in r and pd.notna(r[m]):
                        mlflow.log_metric(f"{r.fold}_{m}", float(r[m]))
            s = summary[
                (summary.protocol == protocol) & (summary.model == model) & (summary.input_set == input_set)
            ]
            for c in SUMMARY_METRICS:
                if c in s and len(s) and pd.notna(s[c].iloc[0]):
                    mlflow.log_metric(c, float(s[c].iloc[0]))
