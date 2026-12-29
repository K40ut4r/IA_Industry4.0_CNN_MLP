"""E4: cross-machine diagnostics. Which measurable differences between machines and tools go with the
differences in model performance seen in E1–E9? No model is trained.

Usage: python -m machinaiq.pipelines.e4_diagnostics

Inputs: run features, the saved E1–E3 predictions and the raw-data probe (e4_raw_probe).

Outputs (reports/e4/)
- tool_life.csv: wear trajectory summary per tool
- error_by_wear.csv: layer bias and MAE of selected saved predictions by wear bin, per machine and tool
- machine_shift.csv, tool_shift.csv: standardised feature shift at matched wear (machine vs the other
  machines; tool vs its sibling tools), per feature
- shift_by_family.csv: median |shift| per family for every machine and tool
- variance_shares.csv: at matched wear, how much of each feature's variance is between machines,
  between tools of one machine, and within a tool
- wear_sensitivity.csv: per tool Spearman with wear, per machine slope
- torque_spectrum.csv, torque_bands.csv: spindle-torque spectrum per machine and the aliasing check
- wear_equivalent.csv: raw matched-wear difference of key features, converted to µm of wear
- equivalent_vs_bias.csv: those equivalents next to the saved models' bias on the same unit
- sensor_offsets.csv: dynamometer air level per tool, and its size in µm of wear on the Z-force scale
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from machinaiq.analysis.diagnostics import (
    alias_frequency,
    band_share,
    error_by_wear,
    layer_table,
    matched_shift,
    tool_life,
    variance_shares,
    wear_equivalent,
    wear_sensitivity,
)
from machinaiq.config import PROJECT_ROOT, params
from machinaiq.features.signal import MACHINE_HZ, feature_groups
from machinaiq.pipelines.e4_raw_probe import psd_frequencies


def load_predictions(root: Path, keep: list[dict]) -> pd.DataFrame:
    frames = [pd.read_parquet(root / "data" / "processed" / f"e{i}_predictions.parquet") for i in (1, 2, 3)]
    p = pd.concat(frames, ignore_index=True)
    sel = np.zeros(len(p), dtype=bool)
    for k in keep:
        sel |= (p.model == k["model"]).to_numpy() & (p.input_set == k["input_set"]).to_numpy()
    p = p[sel]
    found = set(zip(p.model, p.input_set, strict=True))
    missing = [k for k in keep if (k["model"], k["input_set"]) not in found]
    if missing:
        raise AssertionError(f"saved predictions not found: {missing}")
    return p


def family_summary(shift: pd.DataFrame, unit: str, fmap: dict[str, str]) -> pd.DataFrame:
    long = shift.melt(id_vars=[unit, "n_layers_matched"], var_name="feature", value_name="shift")
    long["family"] = long.feature.map(fmap)
    g = long.groupby([unit, "family"])["shift"]
    out = g.agg(median_abs_shift=lambda s: s.abs().median(), max_abs_shift=lambda s: s.abs().max())
    return out.reset_index().rename(columns={unit: "unit"}).assign(unit_type=unit)


def torque_tables(probe: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = psd_frequencies()
    psd = probe.filter(like="psd_").to_numpy()
    rel = psd / psd[:, 1:].sum(axis=1, keepdims=True)  # share of power, DC bin excluded
    spec = pd.DataFrame(rel, columns=f).assign(machine=probe.machine.to_numpy())
    spectrum = spec.groupby("machine").median().T.rename_axis("freq_hz").reset_index()
    spectrum.columns = ["freq_hz"] + [f"M{m}" for m in spectrum.columns[1:]]

    rev = cfg["tooth_hz"] / cfg["n_edges"]
    bands = []
    for k in range(1, cfg["n_rev_harmonics"] + 1):
        tone = k * rev
        at = alias_frequency(tone, MACHINE_HZ)
        kind = "below Nyquist" if tone < MACHINE_HZ / 2 else "aliased"
        share = band_share(f, rel, at - cfg["band_hz"], at + cfg["band_hz"])
        row = {
            "harmonic_of_rev": k,
            "tone_hz": tone,
            "appears_at_hz": at,
            "kind": kind,
            "is_tooth_pass": k % cfg["n_edges"] == 0,
        }
        for m in sorted(probe.machine.unique()):
            row[f"M{m}_median_share"] = float(np.median(share[probe.machine.to_numpy() == m]))
        bands.append(row)
    return spectrum, pd.DataFrame(bands)


def equivalent_vs_bias(weq: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Overall wear equivalents (machine vs other machines; tool vs every other tool) next to the
    layer-level bias of each saved prediction set on the same unit (LOMO for machines, LOTO for tools)."""
    w = weq[(weq.bin == "all") & weq.ref.isin(["other_machines", "other_tools"])]
    w = w.pivot_table(index=["unit_type", "unit"], columns="feature", values="um_equivalent").add_prefix(
        "um_eq_"
    )
    parts = []
    for unit_type, protocol in (("machine", "leave_one_machine_out"), ("tool", "leave_one_tool_out")):
        p = preds[preds.protocol == protocol]
        lay = (
            p.groupby(["model", "input_set", *dict.fromkeys([unit_type, "tool"]), "layer"])[["wear", "pred"]]
            .mean()
            .reset_index()
        )
        lay["err"] = lay.pred - lay.wear
        b = lay.pivot_table(index=unit_type, columns=["model", "input_set"], values="err", aggfunc="mean")
        b.columns = [f"bias_{m}_{i}" for m, i in b.columns]
        parts.append(
            b.rename_axis("unit").assign(unit_type=unit_type).reset_index().set_index(["unit_type", "unit"])
        )
    return w.join(pd.concat(parts), how="left").reset_index()


def sensor_offsets(probe: pd.DataFrame, feats: pd.DataFrame, z_slope: float) -> pd.DataFrame:
    p = probe.merge(feats[["filename", "force_xy__mean", "force_z__mean"]], on="filename")
    rows = []
    for (m, t), g in p.groupby(["machine", "tool"]):
        row = {"machine": m, "tool": t, "n_runs": len(g), "air_pre_s_median": g.air_pre_s.median()}
        for a in ("x", "y", "z"):
            row[f"air_pre_{a}_median"] = g[f"air_pre_{a}"].median()
            row[f"air_pre_{a}_iqr"] = g[f"air_pre_{a}"].quantile(0.75) - g[f"air_pre_{a}"].quantile(0.25)
            row[f"drift_{a}_median"] = (g[f"air_post_{a}"] - g[f"air_pre_{a}"]).median()
            row[f"cut_{a}_median"] = g[f"cut_{a}"].median()
        row["force_xy_mean_median"] = g.force_xy__mean.median()
        row["air_xy_magnitude_median"] = np.hypot(g.air_pre_x, g.air_pre_y).median()
        row["air_pre_z_um_equivalent"] = row["air_pre_z_median"] / z_slope
        row["drift_z_um_equivalent"] = row["drift_z_median"] / z_slope
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = ap.parse_args(argv)
    allp = params()
    cfg = allp["e4"]
    proc = args.root / "data" / "processed"
    feats = pd.read_parquet(proc / "features.parquet")
    cols = feature_groups(list(feats.columns))["both"]
    fmap = {f: fam for fam, members in allp["e7"]["families"].items() for f in members}
    if set(cols) - set(fmap):
        raise AssertionError(f"features without a family: {sorted(set(cols) - set(fmap))}")
    lay = layer_table(feats, cols)
    edges = cfg["wear_bin_edges"]

    ms = matched_shift(lay, cols, edges, "machine", "other_machines")
    ts = matched_shift(lay, cols, edges, "tool", "sibling_tools")
    preds = load_predictions(args.root, cfg["models"])
    err = pd.concat(
        [
            error_by_wear(preds, edges, u).rename(columns={u: "unit"}).assign(unit_type=u)
            for u in ("machine", "tool")
        ],
        ignore_index=True,
    )
    var = variance_shares(lay, cols, edges).assign(family=lambda d: d.feature.map(fmap))
    sens = wear_sensitivity(lay, cols).assign(family=lambda d: d.feature.map(fmap))
    probe = pd.read_parquet(proc / "e4_raw_probe.parquet")
    if len(probe) != len(feats):
        raise AssertionError("raw probe does not cover every run")
    spectrum, bands = torque_tables(probe, cfg["torque"])
    weq = pd.concat(
        [
            wear_equivalent(lay, f, edges, u, r)
            for f in cfg["key_features"]
            for u, r in (("machine", "other_machines"), ("tool", "sibling_tools"), ("tool", "other_tools"))
        ],
        ignore_index=True,
    )
    z_slope = float(np.polyfit(lay.wear, lay.force_z__mean, 1)[0])

    out = args.root / "reports" / "e4"
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "tool_life": tool_life(feats, cfg["vb_thresholds"]),
        "error_by_wear": err,
        "machine_shift": ms,
        "tool_shift": ts,
        "shift_by_family": pd.concat([family_summary(ms, "machine", fmap), family_summary(ts, "tool", fmap)]),
        "variance_shares": var,
        "wear_sensitivity": sens,
        "torque_spectrum": spectrum,
        "torque_bands": bands,
        "wear_equivalent": weq,
        "equivalent_vs_bias": equivalent_vs_bias(weq, preds),
        "sensor_offsets": sensor_offsets(probe, feats, z_slope),
    }
    for name, t in tables.items():
        t.round(6).to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    print(tables["tool_life"].to_string(index=False))
    print(bands.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
