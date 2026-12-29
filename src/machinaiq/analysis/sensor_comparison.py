"""Consolidating saved results by sensor configuration (E5). Nothing here fits a model."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

KEY = ["protocol", "model", "input_set"]


def config_summary(fm: pd.DataFrame, references: dict[str, list[str]]) -> pd.DataFrame:
    """One row per protocol x model x input set from fold-level metrics.

    ``references``: protocol -> [model, input_set] of the time reference each fold is compared with.
    """
    rows = []
    for (p, m, i), g in fm.groupby(KEY):
        ref = fm[(fm.protocol == p) & (fm.model == references[p][0]) & (fm.input_set == references[p][1])]
        ref = ref.set_index("fold").layer_mae.reindex(g.fold)
        rows.append(
            {
                "protocol": p,
                "model": m,
                "input_set": i,
                "folds": len(g),
                "layer_mae_mean": g.layer_mae.mean(),
                "layer_mae_std": g.layer_mae.std(ddof=1),
                "layer_mae_worst": g.layer_mae.max(),
                "worst_fold": g.loc[g.layer_mae.idxmax(), "fold"],
                "eol_mae_mean": g.eol_layer_mae.mean(),
                "eol_mae_worst": g.eol_layer_mae.max(),
                "abs_bias_mean": g.layer_bias.abs().mean(),
                "folds_beating_time_ref": int((g.layer_mae.to_numpy() < ref.to_numpy()).sum()),
                "n_train_mean": g.n_train.mean(),
            }
        )
    out = pd.DataFrame(rows)
    out["rank_in_protocol"] = out.groupby("protocol").layer_mae_mean.rank(method="min").astype(int)
    return out


def paired_input_sets(fm: pd.DataFrame, sets: list[str], metrics: list[str]) -> pd.DataFrame:
    """For each protocol and model, compare every pair of input sets fold by fold (same model, same
    fold): mean difference (A - B; negative = A better) and how many folds A wins."""
    rows = []
    for (p, m), g in fm[fm.input_set.isin(sets)].groupby(["protocol", "model"]):
        for a, b in combinations(sets, 2):
            ga, gb = g[g.input_set == a].set_index("fold"), g[g.input_set == b].set_index("fold")
            folds = ga.index.intersection(gb.index)
            for metric in metrics:
                d = (ga.loc[folds, metric] - gb.loc[folds, metric]).dropna()
                rows.append(
                    {
                        "protocol": p,
                        "model": m,
                        "a": a,
                        "b": b,
                        "metric": metric,
                        "folds": len(d),
                        "diff_mean": d.mean(),
                        "diff_min": d.min(),
                        "diff_max": d.max(),
                        "a_wins": int((d < 0).sum()),
                    }
                )
    return pd.DataFrame(rows)


def best_per_fold(fm: pd.DataFrame, sets: list[str]) -> pd.DataFrame:
    """For each protocol, fold and model: which input set has the lowest layer MAE, and by how much."""
    g = fm[fm.input_set.isin(sets)]
    rows = []
    for (p, f, m), h in g.groupby(["protocol", "fold", "model"]):
        h = h.sort_values("layer_mae")
        rows.append(
            {
                "protocol": p,
                "fold": f,
                "model": m,
                "best_input_set": h.input_set.iloc[0],
                "best_layer_mae": h.layer_mae.iloc[0],
                "margin_to_second": h.layer_mae.iloc[1] - h.layer_mae.iloc[0] if len(h) > 1 else np.nan,
                **{f"mae_{s}": h.set_index("input_set").layer_mae.get(s, np.nan) for s in sets},
            }
        )
    return pd.DataFrame(rows)


def input_set_flip_rates(draws: pd.DataFrame, fm: pd.DataFrame, sets: list[str]) -> pd.DataFrame:
    """Under each E9 label scenario, how often the sign of (fold-mean layer MAE of A - of B) for the
    same model differs from the original sign."""
    orig = fm.groupby(KEY).layer_mae.mean()
    dm = draws.groupby(["scenario", "sigma", "draw", *KEY]).layer_mae.mean()
    rows = []
    for (p, m), _ in fm[fm.input_set.isin(sets)].groupby(["protocol", "model"]):
        for a, b in combinations(sets, 2):
            if (p, m, a) not in orig.index or (p, m, b) not in orig.index:
                continue
            o = np.sign(orig[(p, m, a)] - orig[(p, m, b)])
            for (sc, sg), h in dm.groupby(level=["scenario", "sigma"]):
                h = h.droplevel(["scenario", "sigma"])
                da = h.xs((p, m, a), level=KEY) - h.xs((p, m, b), level=KEY)
                rows.append(
                    {
                        "protocol": p,
                        "model": m,
                        "a": a,
                        "b": b,
                        "scenario": sc,
                        "sigma": sg,
                        "diff_original": orig[(p, m, a)] - orig[(p, m, b)],
                        "flip_rate": float((np.sign(da) != o).mean()),
                    }
                )
    return pd.DataFrame(rows)


def score_configurations(summary: pd.DataFrame, criteria: list[dict]) -> pd.DataFrame:
    """Rank each (model, input set) on pre-registered criteria. Every criterion is a column of the
    protocol's summary where lower is better; ranks are within the sensor configurations only."""
    out = None
    for c in criteria:
        s = summary[summary.protocol == c["protocol"]].set_index(["model", "input_set"])[c["column"]]
        r = s.rank(method="min").rename(f"rank_{c['name']}")
        v = s.rename(c["name"])
        part = pd.concat([v, r], axis=1)
        out = part if out is None else out.join(part, how="outer")
    out["rank_sum"] = out.filter(like="rank_").sum(axis=1)
    return out.sort_values("rank_sum").reset_index()
