"""E8: early-run recalibration on a new machine.

Usage: python -m machinaiq.pipelines.e8_recalibration [--no-mlflow]

Scenario (leave-one-machine-out): a model trained on two machines meets the third. The engineer
measures VB on the first ``n`` layers of one tool of the new machine (the calibration tool). Those
layers recalibrate the model's predictions, which are then scored on the machine's *other two* tools,
which no step has seen. Every tool of the machine takes a turn as calibration tool, so each machine
gives three cases.

Base predictions are the leave-one-machine-out predictions of E1 (Random Forest on force or
controller features, time-only) and E3 (CNN on force windows); the base models are not retrained.
Methods (``machinaiq.models.recalibration``): none, offset, linear (slope clipped), and
time_from_calibration (isotonic wear(C) fitted on the calibration layers alone, ignoring the base
model; the reference for "just measure and extrapolate in time").

Outputs
- reports/e8/case_metrics.csv: one row per machine x calibration tool x base x method x n
- reports/e8/summary.csv: mean over the 9 cases, and the worst machine (mean over its 3 cases)
- data/processed/e8_predictions.parquet: layer-level predictions on the evaluation tools
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from machinaiq.config import PROJECT_ROOT, params
from machinaiq.evaluation.metrics import EOL_UM
from machinaiq.models.recalibration import Recalibrator

LOMO = "leave_one_machine_out"
CALIBRATION_TIME = "calibration_tool_time"


def layer_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Run-level predictions -> one row per (machine, tool, layer) with mean pred, label and time."""
    return (
        preds.groupby(["machine", "tool", "layer"])
        .agg(pred=("pred", "mean"), wear=("wear", "mean"), c=("cumulated_tool_contact_time", "mean"))
        .reset_index()
    )


def layer_scores(wear: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - wear
    eol = wear >= EOL_UM
    return {
        "layer_mae": float(np.mean(np.abs(err))),
        "layer_bias": float(np.mean(err)),
        "eol_layer_mae": float(np.mean(np.abs(err[eol]))) if eol.any() else np.nan,
        "n_layers": int(len(wear)),
        "n_eol_layers": int(eol.sum()),
    }


def calibration_layers(cal: pd.DataFrame, n: int | str) -> pd.DataFrame:
    cal = cal.sort_values("layer")
    return cal if n == "all" else cal.head(int(n))


def run_e8(bases: dict[str, pd.DataFrame], cfg: dict):
    """``bases`` maps a base-model name to its leave-one-machine-out layer table."""
    rows, preds = [], []
    first_base = next(iter(bases))
    for base, lay in bases.items():
        for machine, gm in lay.groupby("machine"):
            for cal_tool in sorted(gm.tool.unique()):
                cal_all = gm[gm.tool == cal_tool]
                ev = gm[gm.tool != cal_tool]
                for n in cfg["n_layers"]:
                    cal = calibration_layers(cal_all, n)
                    for method in cfg["methods"]:
                        if method == "time_from_calibration" and base != first_base:
                            continue  # independent of the base model: computed once
                        if method == "none" and n != cfg["n_layers"][0]:
                            continue  # no calibration: independent of n
                        rc = Recalibrator(method).fit(cal.pred, cal.wear, cal.c)
                        p = rc.transform(ev.pred, ev.c)
                        name = CALIBRATION_TIME if method == "time_from_calibration" else base
                        key = {
                            "machine": f"M{machine}",
                            "cal_tool": int(cal_tool),
                            "base": name,
                            "method": method,
                            "n_cal_layers": "0" if method == "none" else str(n),
                            "cal_wear_max": float(cal.wear.max()) if method != "none" else np.nan,
                        }
                        rows.append({**key, **layer_scores(ev.wear.to_numpy(), p)})
                        preds.append(ev[["machine", "tool", "layer", "c", "wear"]].assign(pred=p, **key))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def summarize(cases: pd.DataFrame) -> pd.DataFrame:
    keys = ["base", "method", "n_cal_layers"]
    per_machine = cases.groupby([*keys, "machine"])[["layer_mae", "eol_layer_mae"]].mean()
    worst = per_machine.groupby(level=keys).max().add_suffix("_worst_machine")
    g = cases.groupby(keys)
    out = g.agg(
        cases=("layer_mae", "count"),
        layer_mae_mean=("layer_mae", "mean"),
        layer_mae_max=("layer_mae", "max"),
        abs_bias_mean=("layer_bias", lambda s: s.abs().mean()),
        eol_layer_mae_mean=("eol_layer_mae", "mean"),
        cal_wear_max_mean=("cal_wear_max", "mean"),
    ).join(worst)
    return out.round(2).reset_index()


def load_bases(root: Path, cfg: dict) -> dict[str, pd.DataFrame]:
    bases = {}
    for spec in cfg["bases"]:
        p = pd.read_parquet(root / "data" / "processed" / f"{spec['source']}_predictions.parquet")
        p = p[(p.protocol == LOMO) & (p.model == spec["model"]) & (p.input_set == spec["input_set"])]
        if p.empty:
            raise ValueError(f"no leave-one-machine-out predictions for {spec}")
        bases[f"{spec['model']}_{spec['input_set']}"] = layer_table(p)
    return bases


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    cfg = params()["e8"]
    cases, preds = run_e8(load_bases(args.root, cfg), cfg)
    summary = summarize(cases)
    out = args.root / "reports" / "e8"
    out.mkdir(parents=True, exist_ok=True)
    cases.round(3).to_csv(out / "case_metrics.csv", index=False, lineterminator="\n")
    summary.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    preds.to_parquet(args.root / "data" / "processed" / "e8_predictions.parquet", index=False)
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{(args.root / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("E8_recalibration")
        for _, r in summary.iterrows():
            with mlflow.start_run(run_name=f"{r.base}|{r.method}|n={r.n_cal_layers}"):
                mlflow.set_tags({"base": r.base, "method": r.method, "n_cal_layers": r.n_cal_layers})
                mlflow.log_metrics(
                    {
                        k: float(v)
                        for k, v in r.items()
                        if k.startswith(("layer_", "eol_", "abs_")) and pd.notna(v)
                    }
                )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
