"""E5: which sensor configuration to deploy? A consolidation of saved E1–E9 results; no model is trained.

Usage: python -m machinaiq.pipelines.e5_sensor_comparison

Inputs: fold metrics of E1 (RF, XGBoost, SVR), E2 (MLP) and E3 (CNN); the E9 label-perturbation draws
and threshold-timing summary; the E6 detection summary.

Outputs (reports/e5/)
- config_summary.csv: every model x input set x protocol (MAE, worst fold, end of life, bias, folds
  beating the time reference, training-set size)
- paired_input_sets.csv: same model, same fold, input set A vs B
- best_per_fold.csv: which input set wins on each held-out tool or machine, per model
- label_robustness.csv: how often an input-set comparison flips under the E9 label scenarios
- threshold_timing.csv: time-to-100-µm error per input set (from E9)
- detection.csv: unfamiliar-machine detection per input set, range over all E6 configurations
- scorecard.csv: pre-registered ranking criteria for the sensor configurations
- deployment.csv: what each configuration needs on a machine (configs/sensor_deployment.yaml)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from machinaiq.analysis.sensor_comparison import (
    best_per_fold,
    config_summary,
    input_set_flip_rates,
    paired_input_sets,
    score_configurations,
)
from machinaiq.config import PROJECT_ROOT, params


def load_fold_metrics(root: Path) -> pd.DataFrame:
    fm = pd.concat(
        [
            pd.read_csv(root / "reports" / f"e{i}" / "fold_metrics.csv").assign(source=f"e{i}")
            for i in (1, 2, 3)
        ],
        ignore_index=True,
    )
    dup = fm.duplicated(["protocol", "fold", "model", "input_set"])
    if dup.any():
        raise AssertionError("a model appears in more than one experiment")
    return fm


def detection_by_input_set(e6: pd.DataFrame) -> pd.DataFrame:
    """E6 results per input set, over all 3 detectors and both threshold modes (no configuration is
    singled out): AUROC and alarm rate on unseen machines, false-alarm rate on unseen tools."""
    rows = []
    for i, g in e6.groupby("input_set"):
        lomo, loto = g[g.protocol == "leave_one_machine_out"], g[g.protocol == "leave_one_tool_out"]
        rows.append(
            {
                "input_set": i,
                "configurations": len(lomo),
                "lomo_auroc_min": lomo.auroc_mean.min(),
                "lomo_auroc_max": lomo.auroc_mean.max(),
                "lomo_run_alarm_min": lomo.run_alarm_mean.min(),
                "lomo_run_alarm_max": lomo.run_alarm_mean.max(),
                "loto_false_alarm_min": loto.run_alarm_mean.min(),
                "loto_false_alarm_max": loto.run_alarm_mean.max(),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = ap.parse_args(argv)
    cfg = params()["e5"]
    root = args.root
    fm = load_fold_metrics(root)
    sets, models = cfg["input_sets"], cfg["sensor_models"]
    expected = {(p, m, i) for p in cfg["protocols"] for m in models for i in sets}
    found = set(zip(fm.protocol, fm.model, fm.input_set, strict=True))
    if expected - found:
        raise AssertionError(f"missing results: {sorted(expected - found)}")
    keep = fm[fm.model.isin(models + [r[0] for r in cfg["time_references"].values()])]

    summary = config_summary(keep, cfg["time_references"])
    sensor = fm[fm.model.isin(models) & fm.input_set.isin(sets)]
    draws = pd.read_parquet(root / "data" / "processed" / "e9_draws.parquet")
    draws = draws[draws.model.isin(models) & draws.input_set.isin(sets)]
    thr = pd.read_csv(root / "reports" / "e9" / "threshold_summary.csv")
    det = detection_by_input_set(pd.read_csv(root / "reports" / "e6" / "summary.csv"))
    sensor_summary = summary[summary.model.isin(models) & summary.input_set.isin(sets)]

    out = root / "reports" / "e5"
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "config_summary": summary.sort_values(["protocol", "layer_mae_mean"]),
        "paired_input_sets": paired_input_sets(sensor, sets, ["layer_mae", "eol_layer_mae"]),
        "best_per_fold": best_per_fold(sensor, sets),
        "label_robustness": input_set_flip_rates(draws, sensor, sets),
        "threshold_timing": thr[thr.model.isin(models) & thr.input_set.isin(sets)],
        "detection": det,
        "scorecard": score_configurations(sensor_summary, cfg["criteria"]),
        "deployment": pd.DataFrame(
            yaml.safe_load((root / "configs" / "sensor_deployment.yaml").read_text(encoding="utf-8"))[
                "configurations"
            ]
        ),
    }
    for name, t in tables.items():
        t.round(4).to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    print(tables["scorecard"].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
