"""Model-free diagnostics of how machines and tools differ (E4).

Nothing here fits a predictive model. Comparisons are made between layer means at matched wear (same
label bin), so that a difference in a signal is not just a difference in how worn the tools were.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LAYER = ["machine", "tool", "layer"]
TIME_COL = "cumulated_tool_contact_time"


def layer_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """One row per (machine, tool, layer): mean wear, mean contact time and mean of ``cols``."""
    return df.groupby(LAYER)[["wear", TIME_COL, *cols]].mean().reset_index()


def wear_bins(wear: pd.Series, edges: list[float]) -> pd.Series:
    return pd.cut(wear, edges, right=False)


REFERENCES = ("other_machines", "sibling_tools", "other_tools")


def _reference(lay: pd.DataFrame, mine: pd.Series, ref: str) -> pd.Series:
    """Reference layers: every other machine, the other tools of the same machine, or every other tool
    (what a leave-one-tool-out model is trained on)."""
    mach = lay.loc[mine, "machine"].iloc[0]
    if ref == "other_machines":
        return lay.machine != mach
    if ref == "sibling_tools":
        return (lay.machine == mach) & ~mine
    if ref == "other_tools":
        return ~mine
    raise ValueError(f"unknown reference {ref!r}; choose from {REFERENCES}")


def matched_shift(lay: pd.DataFrame, features: list[str], edges: list[float], unit: str, ref: str):
    """Standardised shift of each ``unit`` (machine or tool) against a reference group at matched wear.

    ``ref`` = "other_machines": the reference is the layers of every other machine.
    ``ref`` = "sibling_tools": the reference is the other tools of the same machine.
    ``ref`` = "other_tools": the reference is every other tool, on any machine.
    Within each wear bin: (mean_unit - mean_ref) / std_ref, then a weighted mean over bins with the
    unit's layer counts as weights. Bins with fewer than 2 reference layers are skipped.
    """
    b = wear_bins(lay.wear, edges)
    rows = []
    for u in sorted(lay[unit].unique()):
        mine = lay[unit] == u
        other = _reference(lay, mine, ref)
        acc, w = pd.Series(0.0, index=features), 0
        for bin_ in b[mine].dropna().unique():
            t, r = lay[mine & (b == bin_)], lay[other & (b == bin_)]
            if len(r) < 2:
                continue
            sd = r[features].std().replace(0, np.nan)
            acc += ((t[features].mean() - r[features].mean()) / sd).fillna(0) * len(t)
            w += len(t)
        rows.append({unit: u, "n_layers_matched": w, **(acc / w if w else acc * np.nan).to_dict()})
    return pd.DataFrame(rows)


def wear_equivalent(lay: pd.DataFrame, feature: str, edges: list[float], unit: str, ref: str) -> pd.DataFrame:
    """Raw difference of one feature against the reference group at matched wear (same weighting as
    ``matched_shift``, in the feature's own units), per bin and overall, converted to µm of wear with
    the reference group's own least-squares slope of the feature on wear. A positive equivalent means
    the unit looks *more worn* than it is, to anything that reads the feature the way the reference
    tools do."""
    b = wear_bins(lay.wear, edges)
    rows = []
    for u in sorted(lay[unit].unique()):
        mine = lay[unit] == u
        other = _reference(lay, mine, ref)
        slope = np.polyfit(lay.loc[other, "wear"], lay.loc[other, feature], 1)[0]
        for bin_ in sorted(b[mine].dropna().unique()):
            t, r = lay[mine & (b == bin_)], lay[other & (b == bin_)]
            if len(r) < 2:
                continue
            d = t[feature].mean() - r[feature].mean()
            rows.append(
                {
                    "unit_type": unit,
                    "unit": u,
                    "ref": ref,
                    "feature": feature,
                    "bin": str(bin_),
                    "n_layers": len(t),
                    "difference": d,
                    "ref_slope_per_um": slope,
                    "um_equivalent": d / slope,
                }
            )
    out = pd.DataFrame(rows)
    w = out.n_layers
    total = (
        out.assign(dw=out.difference * w)
        .groupby(["unit_type", "unit", "ref", "feature"])
        .agg(n_layers=("n_layers", "sum"), dw=("dw", "sum"), ref_slope_per_um=("ref_slope_per_um", "first"))
    )
    total["difference"] = total.dw / total.n_layers
    total["um_equivalent"] = total.difference / total.ref_slope_per_um
    total = total.drop(columns="dw").reset_index().assign(bin="all")
    return pd.concat([out, total], ignore_index=True)


def variance_shares(lay: pd.DataFrame, features: list[str], edges: list[float]) -> pd.DataFrame:
    """Within each wear bin, split the variance of each feature's layer means into a between-machine
    part, a between-tool-within-machine part and a within-tool remainder (sums of squares). Shares are
    pooled over bins. A large machine share means the feature mostly describes the machine."""
    b = wear_bins(lay.wear, edges)
    ss = {f: np.zeros(3) for f in features}
    for _, g in lay.groupby(b, observed=True):
        for f in features:
            x = g[f]
            grand = x.mean()
            m_mean = g.groupby("machine")[f].transform("mean")
            t_mean = g.groupby("tool")[f].transform("mean")
            ss[f] += [
                ((m_mean - grand) ** 2).sum(),
                ((t_mean - m_mean) ** 2).sum(),
                ((x - t_mean) ** 2).sum(),
            ]
    rows = []
    for f, (sm, st, sr) in ss.items():
        tot = sm + st + sr
        rows.append(
            {"feature": f, "machine_share": sm / tot, "tool_share": st / tot, "within_tool_share": sr / tot}
        )
    return pd.DataFrame(rows)


def wear_sensitivity(lay: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """How each feature moves with wear, per tool and per machine (descriptive, layer level).

    - Spearman(feature, wear) per tool, and whether its sign is the same on all tools;
    - least-squares slope per machine, in units of the pooled within-machine std per 10 µm of wear;
    - the ratio between the largest and smallest machine slope (gain mismatch between machines).
    """
    rows = []
    for f in features:
        sd = lay.groupby("machine")[f].std().mean()
        rho = {t: spearmanr(g[f], g.wear).statistic for t, g in lay.groupby("tool")}
        slope = {m: np.polyfit(g.wear, g[f], 1)[0] * 10 / sd for m, g in lay.groupby("machine")}
        s = np.array(list(slope.values()))
        signs = np.sign(list(rho.values()))
        rows.append(
            {
                "feature": f,
                **{f"rho_T{t}": v for t, v in rho.items()},
                "rho_min": min(rho.values()),
                "rho_max": max(rho.values()),
                "same_sign_all_tools": bool(np.all(signs == signs[0])),
                **{f"slope_M{m}": v for m, v in slope.items()},
                "slope_ratio": float(np.abs(s).max() / np.abs(s).min())
                if np.all(np.sign(s) == np.sign(s[0]))
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def tool_life(df: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    """Per tool: contact time to reach each VB threshold (first run at or above it), tool life (last
    run), final VB, and the wear rate between the first two thresholds."""
    rows = []
    for (m, t), g in df.sort_values(TIME_COL).groupby(["machine", "tool"]):
        row = {
            "machine": m,
            "tool": t,
            "tool_batch": g.tool_batch.iloc[0],
            "n_runs": len(g),
            "n_layers": g.layer.nunique(),
            "first_vb": g.wear.iloc[0],
            "final_vb": g.wear.iloc[-1],
            "tool_life_s": g[TIME_COL].iloc[-1],
        }
        for th in thresholds:
            hit = g[g.wear >= th]
            row[f"t_vb{int(th)}_s"] = hit[TIME_COL].iloc[0] if len(hit) else np.nan
        a, b = thresholds[0], thresholds[1]
        row[f"rate_{int(a)}_{int(b)}_um_per_ks"] = (
            (b - a) / (row[f"t_vb{int(b)}_s"] - row[f"t_vb{int(a)}_s"]) * 1000
        )
        rows.append(row)
    return pd.DataFrame(rows)


def error_by_wear(preds: pd.DataFrame, edges: list[float], unit: str) -> pd.DataFrame:
    """Layer-level bias and MAE of saved predictions, per protocol, model, inputs, ``unit`` and wear bin.
    ``preds`` needs protocol, model, input_set, machine, tool, layer, wear, pred."""
    keys = ["protocol", "model", "input_set", "machine", "tool", "layer"]
    lay = preds.groupby(keys)[["wear", "pred"]].mean().reset_index()
    lay["err"] = lay.pred - lay.wear
    lay["bin"] = wear_bins(lay.wear, edges).astype(str)
    g = lay.groupby(["protocol", "model", "input_set", unit, "bin"], observed=True)
    out = g.agg(n_layers=("err", "size"), bias=("err", "mean"), mae=("err", lambda e: e.abs().mean()))
    return out.reset_index()


def band_share(f: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Share of total power (rows of ``psd``) between lo and hi Hz."""
    sel = (f >= lo) & (f < hi)
    return psd[:, sel].sum(axis=1) / psd.sum(axis=1)


def alias_frequency(f: float, fs: float) -> float:
    """Frequency at which a tone at ``f`` appears after sampling at ``fs`` without an anti-alias filter."""
    r = f % fs
    return min(r, fs - r)
