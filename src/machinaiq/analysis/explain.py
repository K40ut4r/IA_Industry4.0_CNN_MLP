"""Explaining already-evaluated tree models: SHAP attributions, grouped permutation importance,
stability across folds, and a matched-wear decomposition of a machine's prediction bias.

Everything here describes how a fitted model uses its inputs. None of it is evidence that a signal
causes wear: correlated features share credit arbitrarily, and on an unseen machine a model can be
explained just as fluently when it is wrong.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LAYER_KEYS = ["tool", "layer"]


def family_map(features: list[str], families: dict[str, list[str]]) -> dict[str, str]:
    """Feature -> family. Every feature must belong to exactly one family; families may list features
    absent from this input set (a force-only model has no controller families)."""
    out: dict[str, str] = {}
    for fam, members in families.items():
        for f in members:
            if f in out:
                raise ValueError(f"{f} is in families {out[f]!r} and {fam!r}")
            out[f] = fam
    missing = [f for f in features if f not in out]
    if missing:
        raise ValueError(f"features without a family: {missing}")
    return {f: out[f] for f in features}


def layer_mae(meta: pd.DataFrame, pred: np.ndarray) -> float:
    """Layer-level MAE, as in ``evaluation.metrics.regression_report``. ``meta``: tool, layer, wear."""
    g = meta[LAYER_KEYS].assign(wear=meta["wear"].to_numpy(float), pred=pred).groupby(LAYER_KEYS)
    m = g[["wear", "pred"]].mean()
    return float(np.mean(np.abs(m["pred"].to_numpy() - m["wear"].to_numpy())))


def tree_shap(model, X: np.ndarray, pred: np.ndarray, tol: float = 1e-6) -> tuple[float, np.ndarray]:
    """Exact TreeSHAP (path-dependent: uses the trees' own training-sample proportions, no background
    set). Checks additivity, base + sum(phi) == prediction, for every row."""
    import shap

    ex = shap.TreeExplainer(model)
    phi = np.asarray(ex.shap_values(X, check_additivity=False), dtype=float)
    base = float(np.ravel(ex.expected_value)[0])
    gap = np.abs(base + phi.sum(axis=1) - pred).max() if len(X) else 0.0
    if gap > tol:
        raise AssertionError(f"SHAP values do not add up to the prediction (max gap {gap:.2e})")
    return base, phi


def family_phi(phi: np.ndarray, features: list[str], fmap: dict[str, str]) -> pd.DataFrame:
    """Signed sum of attributions per family, row by row. Sums keep additivity."""
    df = pd.DataFrame(phi, columns=features)
    return df.T.groupby(pd.Series(fmap)[features].to_numpy()).sum().T


def importance_share(contrib: pd.DataFrame) -> pd.Series:
    """Mean |attribution| per column, normalised to sum to 1."""
    m = contrib.abs().mean()
    return m / m.sum()


def permutation_importance(
    predict: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    meta: pd.DataFrame,
    groups: dict[str, list[int]],
    n_repeats: int,
    seed: int,
) -> pd.DataFrame:
    """Increase in layer MAE when a group of columns is shuffled across rows. All columns of a group
    get the same row permutation, so their joint distribution is kept and only their link with the
    other inputs and the target is broken. A single-feature group is ordinary permutation importance."""
    base = layer_mae(meta, predict(X))
    rows = []
    for gi, (name, idx) in enumerate(groups.items()):
        rng = np.random.default_rng([seed, gi])
        inc = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, idx] = X[rng.permutation(len(X))][:, idx]
            inc.append(layer_mae(meta, predict(Xp)) - base)
        rows.append({"name": name, "perm_increase": float(np.mean(inc)), "perm_std": float(np.std(inc))})
    return pd.DataFrame(rows).assign(base_layer_mae=base)


def pairwise_stability(imp: pd.DataFrame, by: str, item: str, value: str, top_k: int) -> dict[str, float]:
    """Agreement of importance rankings between every pair of ``by`` groups (folds)."""
    wide = imp.pivot_table(index=item, columns=by, values=value, aggfunc="first")
    rho, jac = [], []
    for a, b in combinations(wide.columns, 2):
        rho.append(spearmanr(wide[a], wide[b]).statistic)
        ta, tb = set(wide[a].nlargest(top_k).index), set(wide[b].nlargest(top_k).index)
        jac.append(len(ta & tb) / len(ta | tb))
    return {
        "n_folds": wide.shape[1],
        "n_pairs": len(rho),
        "spearman_mean": float(np.mean(rho)),
        "spearman_min": float(np.min(rho)),
        f"top{top_k}_jaccard_mean": float(np.mean(jac)),
        f"top{top_k}_jaccard_min": float(np.min(jac)),
    }


def layer_means(meta: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """Layer means of ``values`` (and of wear and pred if present in ``meta``)."""
    keep = [c for c in ("wear", "pred") if c in meta]
    df = pd.concat([meta[LAYER_KEYS + keep].reset_index(drop=True), values.reset_index(drop=True)], axis=1)
    return df.groupby(LAYER_KEYS).mean().reset_index()


def matched_wear_decomposition(test: pd.DataFrame, train: pd.DataFrame, fams: list[str], edges: list[float]):
    """Why does the model predict more (or less) on the test machine than on the training machines at
    the same wear? Within each label bin (layer means), the difference in mean prediction equals the
    sum over families of the difference in mean attribution (base values are identical and SHAP is
    additive). Bins are weighted by their number of test layers.

    ``test`` and ``train``: one row per layer with columns wear, pred and one column per family.
    Training layers are in-sample for the model, so their predictions sit close to their labels.
    """
    cut = lambda d: pd.cut(d["wear"], edges, right=False)  # noqa: E731
    rows = []
    for b, t in test.groupby(cut(test), observed=True):
        r = train[cut(train) == b]
        if not len(r):
            continue
        row = {
            "bin": str(b),
            "n_test_layers": len(t),
            "n_train_layers": len(r),
            "d_wear": t.wear.mean() - r.wear.mean(),
            "d_pred": t.pred.mean() - r.pred.mean(),
            "test_bias": (t.pred - t.wear).mean(),
            "train_bias": (r.pred - r.wear).mean(),
        }
        row.update({f"d_{f}": t[f].mean() - r[f].mean() for f in fams})
        rows.append(row)
    by_bin = pd.DataFrame(rows)
    w = by_bin.n_test_layers / by_bin.n_test_layers.sum()
    cols = ["d_wear", "d_pred", "test_bias", "train_bias"] + [f"d_{f}" for f in fams]
    total = (by_bin[cols].mul(w, axis=0)).sum().to_dict()
    total["n_test_layers_matched"] = int(by_bin.n_test_layers.sum())
    total["n_test_layers"] = len(test)
    return by_bin, total


def feature_shift(test: pd.DataFrame, train: pd.DataFrame, features: list[str], edges: list[float]):
    """Standardised difference of layer-mean feature values, test machine vs training machines, at
    matched wear: (mean_test - mean_train) / std_train within each bin, weighted by test layers."""
    cut = lambda d: pd.cut(d["wear"], edges, right=False)  # noqa: E731
    acc, wsum = pd.Series(0.0, index=features), 0
    for b, t in test.groupby(cut(test), observed=True):
        r = train[cut(train) == b]
        if len(r) < 2:
            continue
        sd = r[features].std().replace(0, np.nan)
        acc = acc.add(((t[features].mean() - r[features].mean()) / sd).fillna(0) * len(t))
        wsum += len(t)
    return acc / wsum
