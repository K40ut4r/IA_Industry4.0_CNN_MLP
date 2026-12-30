"""Cross-fitted, tool-level calibrated prediction intervals and an inspection policy (E10).

The statistical unit is the tool: layers and runs within a tool are dependent, so every calibration
score is one number per calibration tool (a maximum over that tool's layers). Calibration predictions
come from nested models that never saw the test tool or machine (see the E10 pipeline).

These intervals carry **no formal finite-sample guarantee**: calibration models are trained on fewer
tools than the final model, so calibration and test scores are not exchangeable, and the 9 tools are
nested in 3 machines. Coverage is whatever is measured. The split-conformal order statistic is used as
a construction rule only:

    k = ceil((1 - alpha) * (n + 1)),   q = k-th smallest of the n tool scores,

capped at k = n (the largest score) when k > n. The cap is flagged; with n = 8 it applies at the 90%
target, and at 80% k = 8 already, so both targets give the same interval for methods A, C and D.

Methods (y_hat = final-model layer-mean prediction; lo, hi = quantile-forest bounds):

- abs (A):  s_t = max |y - y_hat|                          interval [y_hat - q, y_hat + q]          q in um
- band (B): s_t,b = max |y - y_hat| over layers whose *predicted* wear is in band b (tools with at
            least ``min_layers`` such layers); interval [y_hat - q_b, y_hat + q_b] for the band of the
            test layer's y_hat; fewer than ``min_tools`` tools -> A's q, flagged            q in um
- norm (C): s_t = max |y - y_hat| / max(sigma, floor)      interval y_hat -+ q * max(sigma, floor)
            q dimensionless
            (sigma = standard deviation over trees of the layer-mean prediction)
- qrf (D):  s_t = max max(lo - y, y - hi)                  interval [lo - q, hi + q]                q in um
            (q may be negative; a crossed interval collapses to its midpoint, flagged)
- cv_plus:  standard CV+ (Barber et al. 2021) with tools as units. For calibration tool t with score
            R_t = max |y - mu_-t| and test prediction mu_-t(x) of the model that excluded t:
            lower = floor(alpha (n+1))-th smallest of mu_-t(x) - R_t   (index 0 -> -inf)
            upper = ceil((1-alpha)(n+1))-th smallest of mu_-t(x) + R_t (index > n -> +inf)
- cv_plus_clipped: the same with both indices clipped to [1, n]. A modified empirical variant, not CV+.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import sparse

from machinaiq.evaluation.metrics import EOL_UM

METHODS = ("abs", "band", "norm", "qrf", "cv_plus", "cv_plus_clipped")


def order_index(n: int, alpha: float) -> tuple[int, bool]:
    """Split-conformal order index k (1-based) for n scores, capped at n; returns (k, capped)."""
    if n < 1:
        raise ValueError("no calibration scores")
    k = math.ceil((1 - alpha) * (n + 1) - 1e-12)
    return min(k, n), k > n


def kth_score(scores: np.ndarray, alpha: float) -> tuple[float, int, int, bool]:
    s = np.sort(np.asarray(scores, float))
    k, capped = order_index(len(s), alpha)
    return float(s[k - 1]), k, len(s), capped


def bands(pred: np.ndarray, edges: list[float]) -> np.ndarray:
    """Band index of each predicted wear: edges [50, 100] -> 0 (<50), 1 (50-100), 2 (>=100)."""
    return np.searchsorted(np.asarray(edges, float), np.asarray(pred, float), side="right")


def tool_scores(cal: pd.DataFrame, method: str, sigma_floor: float = 1.0) -> pd.Series:
    """One calibration score per tool. ``cal`` has columns tool, wear, pred (+ sigma or lo, hi)."""
    y, p = cal["wear"].to_numpy(float), cal["pred"].to_numpy(float)
    if method == "abs":
        r = np.abs(y - p)
    elif method == "norm":
        r = np.abs(y - p) / np.maximum(cal["sigma"].to_numpy(float), sigma_floor)
    elif method == "qrf":
        r = np.maximum(cal["lo"].to_numpy(float) - y, y - cal["hi"].to_numpy(float))
    else:
        raise ValueError(f"no single tool score for method {method!r}")
    return pd.Series(r, index=cal["tool"].to_numpy()).groupby(level=0).max()


def band_scores(cal: pd.DataFrame, edges: list[float], min_layers: int) -> dict[int, pd.Series]:
    """Per predicted-wear band: max |y - y_hat| per tool, for tools with >= ``min_layers`` layers in it."""
    b = bands(cal["pred"], edges)
    r = pd.DataFrame(
        {"tool": cal["tool"].to_numpy(), "band": b, "r": np.abs(cal["wear"] - cal["pred"]).to_numpy()}
    )
    out = {}
    for band in range(len(edges) + 1):
        g = r[r.band == band].groupby("tool").r.agg(["max", "size"])
        out[band] = g.loc[g["size"] >= min_layers, "max"]
    return out


def interval(
    test: pd.DataFrame,
    cal: pd.DataFrame,
    method: str,
    alpha: float,
    cfg: dict,
    cal_on_test: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Interval for every test layer. ``test``: tool, layer, wear, pred (+ sigma, lo, hi as needed).

    ``cal``: calibration layers with a ``unit`` column naming the nested model that predicted them.
    ``cal_on_test`` (CV+ only): those nested models' predictions on the test layers (unit, tool,
    layer, pred). Returns test with lower, upper, q, k, n, capped and flag columns.
    """
    t = test.copy()
    t["flag"] = ""
    if method in ("abs", "norm", "qrf"):
        q, k, n, capped = kth_score(tool_scores(cal, method, cfg["sigma_floor"]).to_numpy(), alpha)
        t["q"], t["k"], t["n"], t["capped"] = q, k, n, capped
        if method == "abs":
            t["lower"], t["upper"] = t.pred - q, t.pred + q
        elif method == "norm":
            s = np.maximum(t.sigma, cfg["sigma_floor"])
            t["lower"], t["upper"] = t.pred - q * s, t.pred + q * s
        else:
            lo, hi = t.lo - q, t.hi + q
            crossed = lo > hi
            mid = (t.lo + t.hi) / 2
            t["lower"], t["upper"] = np.where(crossed, mid, lo), np.where(crossed, mid, hi)
            t.loc[crossed, "flag"] = "crossed"
    elif method == "band":
        fallback = kth_score(tool_scores(cal, "abs").to_numpy(), alpha)
        per_band = band_scores(cal, cfg["band_edges"], cfg["band_min_layers"])
        tb = bands(t.pred, cfg["band_edges"])
        cols = {c: np.empty(len(t), dtype=object) for c in ("q", "k", "n", "capped")}
        for band, s in per_band.items():
            sel = tb == band
            if len(s) >= cfg["band_min_tools"]:
                vals = kth_score(s.to_numpy(), alpha)
            else:
                vals = fallback
                t.loc[sel, "flag"] = "band_fallback"
            for c, v in zip(cols, vals, strict=True):
                cols[c][sel] = v
        for c, v in cols.items():
            t[c] = v
        t["q"] = t.q.astype(float)
        t["lower"], t["upper"] = t.pred - t.q, t.pred + t.q
    elif method in ("cv_plus", "cv_plus_clipped"):
        if cal_on_test is None:
            raise ValueError("CV+ needs the nested models' predictions on the test layers")
        lo, hi, k_lo, k_hi, n = cv_plus(t, cal, cal_on_test, alpha, clip=method == "cv_plus_clipped")
        t["lower"], t["upper"] = lo, hi
        t["q"], t["k"], t["n"], t["capped"] = np.nan, k_hi, n, False
        t["k_lower"] = k_lo
        if method == "cv_plus":
            t.loc[~np.isfinite(lo) | ~np.isfinite(hi), "flag"] = "infinite"
        else:
            t["flag"] = "clipped_variant"
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    t["width"] = t.upper - t.lower
    return t


def cv_plus(
    test: pd.DataFrame, cal: pd.DataFrame, cal_on_test: pd.DataFrame, alpha: float, clip: bool
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Tool-level CV+. Each calibration tool t contributes R_t (its max |residual| under the nested
    model that excluded it) and that model's prediction on every test layer."""
    r = (cal.wear - cal.pred).abs().groupby([cal.unit, cal.tool]).max().rename("R").reset_index()
    n = len(r)
    k_lo = math.floor(alpha * (n + 1) + 1e-12)
    k_hi = math.ceil((1 - alpha) * (n + 1) - 1e-12)
    if clip:
        k_lo, k_hi = min(max(k_lo, 1), n), min(max(k_hi, 1), n)
    mu = cal_on_test.pivot_table(index=["tool", "layer"], columns="unit", values="pred", aggfunc="first")
    mu = mu.reindex(pd.MultiIndex.from_frame(test[["tool", "layer"]]))
    m = mu[r.unit.to_numpy()].to_numpy()  # (n_test, n): column j = model of calibration tool j
    if np.isnan(m).any():
        raise ValueError("nested-model predictions missing for some test layers")
    rr = r.R.to_numpy()
    low = np.sort(m - rr, axis=1)
    up = np.sort(m + rr, axis=1)
    lower = low[:, k_lo - 1] if k_lo >= 1 else np.full(len(test), -np.inf)
    upper = up[:, k_hi - 1] if k_hi <= n else np.full(len(test), np.inf)
    return lower, upper, k_lo, k_hi, n


def qrf_quantiles(
    leaves_train: np.ndarray, leaves_test: np.ndarray, y_train: np.ndarray, qs: list[float]
) -> np.ndarray:
    """Quantile-forest bounds (Meinshausen 2006): weight of training run i for test run x is the mean
    over trees of 1[i in leaf(x)] / |leaf(x)|, with leaves from ``apply`` on all training runs.
    Returns the weighted quantiles, shape (n_test, len(qs))."""
    n_tr, n_trees = leaves_train.shape
    n_te = leaves_test.shape[0]
    order_y = np.argsort(y_train, kind="stable")
    rank = np.empty(n_tr, dtype=np.int64)
    rank[order_y] = np.arange(n_tr)
    rows, cols, vals = [], [], []
    for t in range(n_trees):
        lt = leaves_train[:, t]
        order = np.argsort(lt, kind="stable")
        sorted_leaves = lt[order]
        start = np.searchsorted(sorted_leaves, leaves_test[:, t], side="left")
        stop = np.searchsorted(sorted_leaves, leaves_test[:, t], side="right")
        cnt = stop - start
        if (cnt == 0).any():
            raise AssertionError("a test run fell in a leaf with no training runs")
        total = int(cnt.sum())
        offs = np.repeat(start - np.cumsum(cnt) + cnt, cnt) + np.arange(total)
        rows.append(np.repeat(np.arange(n_te), cnt))
        cols.append(rank[order[offs]])
        vals.append(np.repeat(1.0 / (cnt * n_trees), cnt))
    w = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_te, n_tr)
    )
    w.sum_duplicates()
    w.sort_indices()
    cum = np.cumsum(w.data)
    base = np.concatenate([[0.0], cum])[w.indptr[:-1]]
    y_sorted = y_train[order_y]
    out = np.empty((n_te, len(qs)))
    for j, q in enumerate(qs):
        pos = np.searchsorted(cum, base + q - 1e-12, side="left")
        pos = np.minimum(pos, w.indptr[1:] - 1)
        out[:, j] = y_sorted[w.indices[pos]]
    return out


def coverage_table(iv: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Layer coverage, whole-tool coverage and width. ``iv``: wear, lower, upper, width, tool."""
    d = iv.assign(covered=(iv.wear >= iv.lower) & (iv.wear <= iv.upper))
    d["finite"] = np.isfinite(d.width)
    g = d.groupby(by, dropna=False, observed=True)
    out = g.agg(
        n_layers=("covered", "size"),
        n_tools=("tool", "nunique"),
        layer_coverage=("covered", "mean"),
        infinite_share=("finite", lambda f: 1 - f.mean()),
    )
    out["tool_coverage"] = (
        d.groupby([*by, "tool"], dropna=False, observed=True)
        .covered.all()
        .groupby(level=by, observed=True)
        .mean()
    )
    fin = d[d.finite].groupby(by, dropna=False, observed=True).width
    out["width_mean"] = fin.mean()
    out["width_median"] = fin.median()
    return out.reset_index()


def bootstrap_coverage(iv: pd.DataFrame, n_boot: int, seed: int) -> dict[str, float]:
    """Layer coverage and mean width over test tools resampled with replacement (tools are the unit)."""
    d = iv.assign(covered=(iv.wear >= iv.lower) & (iv.wear <= iv.upper))
    per = d.groupby("tool").agg(cov=("covered", "sum"), n=("covered", "size"))
    fin = d[np.isfinite(d.width)].groupby("tool").width.agg(["sum", "size"]).reindex(per.index).fillna(0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    cov = per["cov"].to_numpy()[idx].sum(1) / per["n"].to_numpy()[idx].sum(1)
    with np.errstate(invalid="ignore"):
        wid = fin["sum"].to_numpy()[idx].sum(1) / fin["size"].to_numpy()[idx].sum(1)
    return {
        "n_tools": len(per),
        "coverage_lo": float(np.quantile(cov, 0.025)),
        "coverage_hi": float(np.quantile(cov, 0.975)),
        "width_lo": float(np.nanquantile(wid, 0.025)) if np.isfinite(wid).any() else np.nan,
        "width_hi": float(np.nanquantile(wid, 0.975)) if np.isfinite(wid).any() else np.nan,
    }


def crossing_time(c: np.ndarray, y: np.ndarray, threshold: float) -> float:
    """First contact time at which (c, y) reaches ``threshold`` (linear interpolation, NaN if never).
    The same rule as E9 (``machinaiq.analysis.label_robustness.crossing_time``), restated here with
    -inf/+inf support: an infinite upper bound reaches any threshold at the first layer."""
    order = np.argsort(c)
    c, y = np.asarray(c, float)[order], np.asarray(y, float)[order]
    hit = np.flatnonzero(y >= threshold)
    if len(hit) == 0:
        return float("nan")
    i = hit[0]
    if i == 0 or not np.isfinite(y[i]) or not np.isfinite(y[i - 1]):
        return float(c[i])
    return float(c[i - 1] + (threshold - y[i - 1]) * (c[i] - c[i - 1]) / (y[i] - y[i - 1]))


def machine_alarm(first_layer_scores: np.ndarray, threshold: float, share: float) -> bool:
    """Machine-level unfamiliarity decision from the runs of the first layer cut on the machine."""
    s = np.asarray(first_layer_scores, float)
    return bool(len(s) and np.mean(s > threshold) >= share)


def simulate_tool(tool: pd.DataFrame, decision: np.ndarray, threshold: float = EOL_UM) -> dict[str, float]:
    """Score one tool under an inspection rule.

    ``tool``: layers in cutting order with c (contact time) and wear (label); ``decision``: per layer,
    the value compared with ``threshold`` (the interval upper bound, or the point estimate). A layer
    whose decision value reaches the threshold triggers an inspection at the end of that layer.
    """
    tool = tool.sort_values("c")
    c, y = tool.c.to_numpy(float), tool.wear.to_numpy(float)
    d = np.asarray(decision, float)
    fire = d >= threshold
    worn = y >= EOL_UM
    life = np.arange(len(y)) <= (int(np.argmax(worn)) if worn.any() else len(y) - 1)  # replaced once worn
    first_fire = int(np.argmax(fire)) if fire.any() else len(y)
    t_label = crossing_time(c, y, EOL_UM)
    t_flag = crossing_time(c, d, threshold)
    return {
        "flagged": bool(fire.any()),
        "missed_worn_layers": int(worn[:first_fire].sum()),
        "unnecessary_inspections": int((fire & ~worn & life).sum()),
        "t_label_s": t_label,
        "t_flag_s": t_flag,
        "lead_time_s": t_label - t_flag if np.isfinite(t_flag) and np.isfinite(t_label) else np.nan,
        "label_censored": not np.isfinite(t_label),
    }
