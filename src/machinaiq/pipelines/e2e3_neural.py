"""E2 (MLP on engineered features) and E3 (1D CNN on raw signal windows).

Usage: python -m machinaiq.pipelines.e2e3_neural --experiment {mlp,cnn} [--no-mlflow]

Same protocols, folds, metrics and time references as E1, so results are directly comparable.
Inside every outer fold, one training tool is held out as the inner validation tool for early
stopping; normalization statistics come from the remaining training tools only.

- mlp: features standardized on inner-train; predictions averaged over ``seeds`` networks.
- cnn: per-run windows (data/processed/windows.npz); each training sample is one window, labelled
  with its run's wear; a run's prediction is the mean over its windows. Inputs: force branch,
  controller branch, or both branches fused before the head. Channels are standardized with
  inner-train statistics (global per channel, not per window, so signal level is preserved).

Outputs (per experiment, X = e2 for mlp, e3 for cnn)
- reports/X/fold_metrics.csv, reports/X/summary.csv (summary also lists E1 baselines and best E1 model)
- data/processed/X_predictions.parquet
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from machinaiq.config import PROJECT_ROOT, params
from machinaiq.evaluation.metrics import regression_report
from machinaiq.evaluation.splits import grouped_folds
from machinaiq.evaluation.tracking import log_experiment, tracking_uri
from machinaiq.features.leakage import assert_no_leakage
from machinaiq.features.signal import feature_groups
from machinaiq.models.nn import (
    MLP,
    TrainConfig,
    WindowCNN,
    device,
    fit,
    inner_validation_tool,
    predict,
    set_seed,
)
from machinaiq.pipelines.e1_classical import KEEP, summarize

EXPERIMENT_DIR = {"mlp": "e2", "cnn": "e3"}
CNN_SOURCES = {"force": ("force",), "controller": ("ctrl",), "both": ("force", "ctrl")}


def _split_inner(feats: pd.DataFrame, train: np.ndarray, fold_index: int) -> tuple[np.ndarray, np.ndarray]:
    val_tool = inner_validation_tool(feats["tool"].to_numpy()[train], fold_index)
    is_val = feats["tool"].to_numpy()[train] == val_tool
    return train[~is_val], train[is_val]


def _mlp_fold(feats, cols, y, inner, val, test, cfg) -> tuple[np.ndarray, dict]:
    X = feats[cols].to_numpy(np.float32)
    mu, sd = X[inner].mean(0), X[inner].std(0) + 1e-6
    Xs = torch.tensor((X - mu) / sd, device=device())
    yt = torch.tensor(y, dtype=torch.float32, device=device())
    preds, infos = [], []
    for seed in range(cfg["seeds"]):
        set_seed(seed)  # before construction, so the initial weights are seeded too
        model = MLP(len(cols), tuple(cfg["hidden"]), cfg["dropout"])
        tc = TrainConfig(
            lr=cfg["lr"],
            batch_size=cfg["batch_size"],
            max_epochs=cfg["max_epochs"],
            patience=cfg["patience"],
            seed=seed,
        )
        model, info = fit(model, {"x": Xs[inner]}, yt[inner], {"x": Xs[val]}, yt[val], tc)
        preds.append(predict(model, {"x": Xs[test]}))
        infos.append(info)
    return np.mean(preds, axis=0), {"epochs_mean": float(np.mean([i["epochs"] for i in infos]))}


def _window_tensors(windows: dict[str, np.ndarray], runs: np.ndarray, k_force: int, k_ctrl: int):
    """Expand runs into window samples.

    Sample j of run r pairs force window j with ctrl window j * k_ctrl // k_force.
    """
    run_idx = np.repeat(runs, k_force)
    kf = np.tile(np.arange(k_force), len(runs))
    kc = kf * k_ctrl // k_force
    return {"force": windows["force"][run_idx, kf], "ctrl": windows["ctrl"][run_idx, kc]}, run_idx


def _cnn_fold(windows, sources, y, inner, val, test, cfg, k_force, k_ctrl) -> tuple[np.ndarray, dict]:
    dev = device()
    tensors, run_of = {}, {}
    for name, runs in (("inner", inner), ("val", val), ("test", test)):
        w, r = _window_tensors(windows, runs, k_force, k_ctrl)
        tensors[name], run_of[name] = w, r
    stats = {
        s: (
            tensors["inner"][s].astype(np.float32).mean(axis=(0, 2), keepdims=True),
            tensors["inner"][s].astype(np.float32).std(axis=(0, 2), keepdims=True) + 1e-6,
        )
        for s in ("force", "ctrl")
    }
    key = {"force": "force", "ctrl": "ctrl"}

    def to_dev(part: str) -> dict[str, torch.Tensor]:
        return {
            key[s]: torch.tensor(
                ((tensors[part][s].astype(np.float32) - stats[s][0]) / stats[s][1]),
                dtype=torch.float16,
                device=dev,
            )
            for s in sources
        }

    yt = {p: torch.tensor(y[run_of[p]], dtype=torch.float32, device=dev) for p in ("inner", "val")}
    tc = TrainConfig(
        lr=cfg["lr"],
        batch_size=cfg["batch_size"],
        max_epochs=cfg["max_epochs"],
        patience=cfg["patience"],
        seed=cfg["seed"],
    )
    set_seed(cfg["seed"])  # before construction, so the initial weights are seeded too
    model = WindowCNN(sources, dropout=cfg["dropout"])
    model, info = fit(model, to_dev("inner"), yt["inner"], to_dev("val"), yt["val"], tc)
    win_pred = predict(model, to_dev("test"))
    per_run = pd.Series(win_pred).groupby(run_of["test"]).mean()
    return per_run.reindex(test).to_numpy(), {"epochs_mean": float(info["epochs"])}


def run_neural(feats: pd.DataFrame, cfg: dict, experiment: str, windows: dict | None = None):
    groups = feature_groups(list(feats.columns))
    y = feats["wear"].to_numpy(np.float32)
    rows, preds = [], []
    for protocol in cfg["protocols"]:
        for fi, fold in enumerate(grouped_folds(feats, protocol)):
            inner, val = _split_inner(feats, fold.train, fi)
            for input_set in cfg["input_sets"]:
                t0 = time.perf_counter()
                if experiment == "mlp":
                    cols = groups[input_set]
                    assert_no_leakage(cols)
                    p, info = _mlp_fold(feats, cols, y, inner, val, fold.test, cfg)
                else:
                    p, info = _cnn_fold(
                        windows,
                        CNN_SOURCES[input_set],
                        y,
                        inner,
                        val,
                        fold.test,
                        cfg,
                        windows["force"].shape[1],
                        windows["ctrl"].shape[1],
                    )
                out = feats[KEEP].iloc[fold.test].copy()
                out["pred"] = p
                out[["protocol", "fold", "model", "input_set"]] = protocol, fold.name, experiment, input_set
                preds.append(out)
                rows.append(
                    {
                        "protocol": protocol,
                        "fold": fold.name,
                        "model": experiment,
                        "input_set": input_set,
                        "n_train": len(inner),
                        "val_tool": int(feats["tool"].iloc[val[0]]),
                        **regression_report(out),
                        **info,
                        "fit_s": round(time.perf_counter() - t0, 1),
                    }
                )
                print(
                    f"{experiment} {protocol} {fold.name} {input_set}: layer MAE {rows[-1]['layer_mae']:.2f} "
                    f"({rows[-1]['fit_s']} s, {info['epochs_mean']:.0f} epochs)",
                    flush=True,
                )
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", choices=sorted(EXPERIMENT_DIR), required=True)
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    exp = args.experiment
    tag = EXPERIMENT_DIR[exp]
    cfg = params()[tag]
    feats = pd.read_parquet(args.root / "data" / "processed" / "features.parquet")
    windows = None
    if exp == "cnn":
        npz = np.load(args.root / "data" / "processed" / "windows.npz")
        if not (npz["filename"] == feats["filename"].to_numpy().astype(str)).all():
            raise AssertionError("windows.npz is not aligned with features.parquet")
        windows = {"force": npz["force"], "ctrl": npz["ctrl"]}
    fold_metrics, preds = run_neural(feats, cfg, exp, windows)
    # Bring in E1's reference rows so the summary ranks against the same baselines and the best E1 models.
    e1 = pd.read_csv(args.root / "reports" / "e1" / "fold_metrics.csv")
    ref = e1[
        e1.model.isin(["time_only", "time_per_machine"])
        | ((e1.model == "random_forest") & (e1.input_set == "force"))
    ]
    summary = summarize(pd.concat([fold_metrics, ref], ignore_index=True))
    out = args.root / "reports" / tag
    out.mkdir(parents=True, exist_ok=True)
    fold_metrics.round(3).to_csv(out / "fold_metrics.csv", index=False, lineterminator="\n")
    summary.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    preds.to_parquet(args.root / "data" / "processed" / f"{tag}_predictions.parquet", index=False)
    if not args.no_mlflow:
        run_params = {exp: {k: v for k, v in cfg.items() if k not in ("protocols", "input_sets")}}
        log_experiment(f"{tag.upper()}_{exp}", fold_metrics, summary, run_params, tracking_uri(args.root))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
