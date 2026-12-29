"""E9: are the E1-E3 conclusions robust to how the wear labels were made?

Usage: python -m machinaiq.pipelines.e9_label_robustness

The directly measured VB values cannot be identified in the Hannover data (see
docs/E9_label_robustness.md), so no measured-only subset is built. Instead, the *saved* E1-E3
predictions (no retraining) are re-scored:

A. under alternative label sets (``machinaiq.analysis.label_robustness``): sensitivity scenarios
   ``anchor_noise`` (independent error at every layer boundary) and ``tool_offset`` (one constant
   error per tool), at several sigmas. They are what-if scenarios, not a model of the microscope.
   The same runs, layers, folds and end-of-life layers are scored as in the original evaluation.
B. with a time-to-threshold metric: when does a test tool's layer-mean VB first reach ``threshold``?

The original metrics are recomputed first and must match reports/e{1,2,3}/fold_metrics.csv exactly;
the run fails otherwise. Nothing in reports/e1-e3 or the saved predictions is written.

Outputs (reports/e9/): model_robustness.csv, fold_robustness.csv, comparisons.csv,
ranking_stability.csv, threshold_crossing.csv, threshold_summary.csv; data/processed/e9_draws.parquet.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from machinaiq.analysis.label_robustness import (
    PRED_KEYS,
    build_operators,
    crossing_time,
    draw_layer_errors,
    layer_frame,
    score_layers,
)
from machinaiq.config import PROJECT_ROOT, params

SOURCES = ("e1", "e2", "e3")
METRICS = ("layer_mae", "eol_layer_mae")


def load_predictions(root: Path) -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(root / "data" / "processed" / f"{e}_predictions.parquet") for e in SOURCES],
        ignore_index=True,
    )


def check_original(scores: pd.DataFrame, root: Path, tol: float = 6e-4) -> int:
    """Recomputed original metrics must equal the stored ones (fold_metrics.csv is rounded to 3 dp)."""
    stored = pd.concat([pd.read_csv(root / "reports" / e / "fold_metrics.csv") for e in SOURCES])
    m = scores.merge(stored[[*PRED_KEYS, *METRICS]], on=PRED_KEYS, suffixes=("", "_stored"), how="inner")
    if not len(m) == len(scores) == len(stored):
        raise AssertionError("fold-level rows do not match the stored fold metrics")
    bad = 0
    for k in METRICS:
        a, b = m[k].to_numpy(float), m[f"{k}_stored"].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        bad += int((~both_nan & ~(np.abs(a - b) <= tol)).sum())
    if bad:
        raise AssertionError(f"{bad} recomputed metrics differ from reports/e*/fold_metrics.csv")
    return len(m)


def run_draws(lay: pd.DataFrame, ops, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    out = []
    for sc in cfg["scenarios"]:
        for sigma in sc["sigmas"]:
            for d in range(cfg["n_draws"]):
                s = score_layers(lay, draw_layer_errors(ops, sc["name"], sigma, rng))
                out.append(s.assign(scenario=sc["name"], sigma=float(sigma), draw=d))
    return pd.concat(out, ignore_index=True)


def _fold_mean(s: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    return s.groupby([*extra, "protocol", "model", "input_set"])[list(METRICS)].mean().reset_index()


def _q(x: pd.Series, q: float) -> float:
    return float(np.nanquantile(x, q)) if x.notna().any() else np.nan


def model_robustness(orig: pd.DataFrame, draws: pd.DataFrame) -> pd.DataFrame:
    o = _fold_mean(orig, [])
    o["rank_original"] = o.groupby("protocol").layer_mae.rank(method="min")
    dm = _fold_mean(draws, ["scenario", "sigma", "draw"])
    dm["rank"] = dm.groupby(["scenario", "sigma", "draw", "protocol"]).layer_mae.rank(method="min")
    g = dm.groupby(["scenario", "sigma", "protocol", "model", "input_set"])
    agg = g.agg(
        layer_mae_mean=("layer_mae", "mean"),
        layer_mae_p05=("layer_mae", lambda x: _q(x, 0.05)),
        layer_mae_p95=("layer_mae", lambda x: _q(x, 0.95)),
        eol_layer_mae_p05=("eol_layer_mae", lambda x: _q(x, 0.05)),
        eol_layer_mae_p95=("eol_layer_mae", lambda x: _q(x, 0.95)),
        rank_p05=("rank", lambda x: _q(x, 0.05)),
        rank_p95=("rank", lambda x: _q(x, 0.95)),
    ).reset_index()
    o = o.rename(columns={"layer_mae": "layer_mae_original", "eol_layer_mae": "eol_layer_mae_original"})
    return agg.merge(o, on=["protocol", "model", "input_set"]).round(3)


def fold_robustness(orig: pd.DataFrame, draws: pd.DataFrame) -> pd.DataFrame:
    keys = ["scenario", "sigma", *PRED_KEYS]
    g = draws.groupby(keys)
    agg = g.agg(
        layer_mae_p05=("layer_mae", lambda x: _q(x, 0.05)),
        layer_mae_p95=("layer_mae", lambda x: _q(x, 0.95)),
        eol_layer_mae_p05=("eol_layer_mae", lambda x: _q(x, 0.05)),
        eol_layer_mae_p95=("eol_layer_mae", lambda x: _q(x, 0.95)),
    ).reset_index()
    o = orig.rename(columns={"layer_mae": "layer_mae_original", "eol_layer_mae": "eol_layer_mae_original"})
    return agg.merge(o[[*PRED_KEYS, "layer_mae_original", "eol_layer_mae_original"]], on=PRED_KEYS).round(3)


def _value(s: pd.DataFrame, protocol: str, spec: str, fold: str, metric: str, extra: list[str]):
    model, inputs = spec.split("/")
    x = s[(s.protocol == protocol) & (s.model == model) & (s.input_set == inputs)]
    if x.empty:
        raise ValueError(f"no predictions for {protocol} {spec}")
    if fold == "mean":
        return x.groupby(extra)[metric].mean() if extra else x[metric].mean()
    x = x[x.fold == fold]
    return x.set_index(extra)[metric] if extra else x[metric].iloc[0]


def comparisons(orig: pd.DataFrame, draws: pd.DataFrame, specs: list[dict]) -> pd.DataFrame:
    rows = []
    extra = ["scenario", "sigma", "draw"]
    for sp in specs:
        for fold in sp["folds"]:
            for metric in sp["metrics"]:
                d0 = _value(orig, sp["protocol"], sp["a"], fold, metric, []) - _value(
                    orig, sp["protocol"], sp["b"], fold, metric, []
                )
                dd = (
                    _value(draws, sp["protocol"], sp["a"], fold, metric, extra)
                    - _value(draws, sp["protocol"], sp["b"], fold, metric, extra)
                ).rename("diff")
                for (scen, sigma), g in dd.reset_index().groupby(["scenario", "sigma"]):
                    rows.append(
                        {
                            "protocol": sp["protocol"],
                            "a": sp["a"],
                            "b": sp["b"],
                            "fold": fold,
                            "metric": metric,
                            "scenario": scen,
                            "sigma": sigma,
                            "diff_original": d0,
                            "diff_p05": _q(g["diff"], 0.05),
                            "diff_p95": _q(g["diff"], 0.95),
                            "flip_rate": float((np.sign(g["diff"]) != np.sign(d0)).mean()),
                        }
                    )
    return pd.DataFrame(rows).round(3)


def ranking_stability(orig: pd.DataFrame, draws: pd.DataFrame) -> pd.DataFrame:
    o = _fold_mean(orig, []).set_index(["protocol", "model", "input_set"]).layer_mae
    dm = _fold_mean(draws, ["scenario", "sigma", "draw"])
    rows = []
    for (scen, sigma, protocol), g in dm.groupby(["scenario", "sigma", "protocol"]):
        ref = o.loc[protocol]
        taus, top_same = [], []
        for _, gd in g.groupby("draw"):
            v = gd.set_index(["model", "input_set"]).layer_mae.reindex(ref.index)
            taus.append(kendalltau(ref.to_numpy(), v.to_numpy()).statistic)
            top_same.append(v.idxmin() == ref.idxmin())
        rows.append(
            {
                "scenario": scen,
                "sigma": sigma,
                "protocol": protocol,
                "n_models": len(ref),
                "best_original": "/".join(ref.idxmin()),
                "p_best_unchanged": float(np.mean(top_same)),
                "kendall_tau_mean": float(np.mean(taus)),
                "kendall_tau_min": float(np.min(taus)),
            }
        )
    return pd.DataFrame(rows).round(3)


def threshold_crossing(lay: pd.DataFrame, ops, cfg: dict) -> pd.DataFrame:
    thr = cfg["threshold_um"]
    # Label crossing per tool (labels are the same in every prediction set: take one).
    first = lay.drop_duplicates(["tool", "layer"]).sort_values(["tool", "c"])
    label_t, bracket, life, spread = {}, {}, {}, {}
    sc = cfg["crossing_spread"]
    rng = np.random.default_rng(cfg["seed"] + 1)
    draws = [draw_layer_errors(ops, sc["scenario"], sc["sigma"], rng) for _ in range(cfg["n_draws"])]
    for tool, g in first.groupby("tool"):
        c, y = g.c.to_numpy(), g.wear.to_numpy()
        t = crossing_time(c, y, thr)
        label_t[tool] = t
        i = int(np.searchsorted(c, t))
        bracket[tool] = float(c[min(i, len(c) - 1)] - c[max(i - 1, 0)])
        life[tool] = float(c[-1])
        idx = pd.MultiIndex.from_arrays([np.full(len(g), tool), g.layer.to_numpy()])
        ts = [crossing_time(c, y + e.reindex(idx).to_numpy(), thr) for e in draws]
        spread[tool] = (_q(pd.Series(ts), 0.05), _q(pd.Series(ts), 0.95))
    rows = []
    for key, g in lay.groupby([*PRED_KEYS, "tool"]):
        tool = key[-1]
        tp = crossing_time(g.c.to_numpy(), g.pred.to_numpy(), thr)
        rows.append(
            {
                **dict(zip([*PRED_KEYS, "tool"], key, strict=True)),
                "t_label_s": label_t[tool],
                "t_pred_s": tp,
                "error_s": tp - label_t[tool],
                "censored": bool(np.isnan(tp)),
                "label_layer_bracket_s": bracket[tool],
                "label_t_p05_s": spread[tool][0],
                "label_t_p95_s": spread[tool][1],
                "tool_life_s": life[tool],
            }
        )
    out = pd.DataFrame(rows)
    out["error_pct_life"] = 100 * out.error_s / out.tool_life_s
    return out.round(2)


def threshold_summary(tc: pd.DataFrame) -> pd.DataFrame:
    """Per prediction set. ``abs_error_s_mean`` uses only tools whose predicted VB reaches the threshold;
    ``abs_error_s_lower_bound`` also counts a censored tool, at its smallest possible error (the
    prediction had not crossed by the tool's last run, so it is at least tool_life - t_label late)."""
    tc = tc.assign(
        bound_s=tc.error_s.abs().where(~tc.censored, tc.tool_life_s - tc.t_label_s),
    )
    g = tc.groupby(["protocol", "model", "input_set"])
    return (
        g.agg(
            tools=("tool", "count"),
            censored=("censored", "sum"),
            abs_error_s_mean=("error_s", lambda x: x.abs().mean()),
            abs_error_s_lower_bound=("bound_s", "mean"),
            error_s_mean=("error_s", "mean"),
            latest_s=("error_s", "max"),
            earliest_s=("error_s", "min"),
            abs_error_pct_life_mean=("error_pct_life", lambda x: x.abs().mean()),
            label_bracket_s_mean=("label_layer_bracket_s", "mean"),
        )
        .round(1)
        .reset_index()
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = ap.parse_args(argv)
    cfg = params()["e9"]
    preds = load_predictions(args.root)
    lay = layer_frame(preds)
    runs = (
        pd.read_parquet(args.root / "data" / "processed" / "features.parquet")[
            ["tool", "layer", "cumulated_tool_contact_time"]
        ]
        .rename(columns={"cumulated_tool_contact_time": "c"})
        .astype({"c": float})
    )
    ops = build_operators(runs)
    orig = score_layers(lay)
    n = check_original(orig, args.root)
    print(f"original metrics reproduced for {n} fold-level rows (protocol x fold x model x inputs)")
    draws = run_draws(lay, ops, cfg)
    out = args.root / "reports" / "e9"
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "model_robustness": model_robustness(orig, draws),
        "fold_robustness": fold_robustness(orig, draws),
        "comparisons": comparisons(orig, draws, cfg["comparisons"]),
        "ranking_stability": ranking_stability(orig, draws),
    }
    tc = threshold_crossing(lay, ops, cfg)
    tables["threshold_crossing"] = tc
    tables["threshold_summary"] = threshold_summary(tc)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    draws.to_parquet(args.root / "data" / "processed" / "e9_draws.parquet", index=False)
    print(tables["ranking_stability"].to_string(index=False))


if __name__ == "__main__":
    main()
