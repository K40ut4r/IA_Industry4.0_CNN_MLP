"""E0 audit stage: build a validated run index with per-run signal summaries.

Usage: python -m machinaiq.data.audit [--raw-dir DIR] [--out-dir DIR]

Outputs
- data/interim/run_index.parquet: one row per run, with labels, layer and simple signal statistics
- reports/audit_summary.json: the counts quoted in docs/E0_data_audit.md
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from machinaiq.config import PROJECT_ROOT, data_config, params, raw_dir
from machinaiq.data.io import parse_filename, read_run
from machinaiq.data.layers import assign_layers
from machinaiq.data.schemas import FILELIST_SCHEMA, check_design, check_labels_consistent


def summarize_run(path: Path) -> dict[str, float | int | str]:
    """Labels and per-channel summary statistics of one run (no feature engineering here)."""
    run = read_run(path)
    fn = parse_filename(run.filename)
    row: dict[str, float | int | str] = {"filename": run.filename, "fn_wear": fn.wear}
    row.update({f"h5_{k}": v for k, v in run.labels.items()})
    for group in (run.machine, run.sensor):
        for name, x in group.items():
            x64 = x.astype(np.float64)
            row[f"{name}__n"] = x64.size
            row[f"{name}__nan"] = int(np.isnan(x64).sum())
            if x64.size and not name.startswith("time_"):
                row[f"{name}__mean"] = float(np.nanmean(x64))
                row[f"{name}__std"] = float(np.nanstd(x64))
                row[f"{name}__rms"] = float(np.sqrt(np.nanmean(x64**2)))
                row[f"{name}__min"] = float(np.nanmin(x64))
                row[f"{name}__max"] = float(np.nanmax(x64))
    for name, t in (("time_machine", run.t_machine), ("time_sensor", run.t_sensor)):
        dt = np.diff(t.astype(np.float64))
        row[f"{name}__duration"] = float(t[-1] - t[0]) if t.size else np.nan
        row[f"{name}__dt_median"] = float(np.median(dt)) if dt.size else np.nan
        row[f"{name}__non_increasing"] = int((dt <= 0).sum())
    return row


def build_index(raw: Path, workers: int = 1, layer_reset_mm: float = 50.0) -> pd.DataFrame:
    filelist = FILELIST_SCHEMA.validate(pd.read_csv(raw / "filelist.csv"))
    paths = [raw / f for f in filelist["filename"]]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} files listed in filelist.csv are missing, e.g. {missing[:3]}"
        )
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(summarize_run, paths, chunksize=32))
    else:
        rows = [summarize_run(p) for p in paths]
    index = filelist.merge(pd.DataFrame(rows), on="filename", validate="one_to_one")
    if (index["fn_wear"] != index["wear"]).any():
        raise AssertionError("wear in file name differs from filelist.csv")
    check_labels_consistent(index)
    check_design(index)
    batches = {int(m): v["tool_batch"] for m, v in data_config()["design"]["machines"].items()}
    index["tool_batch"] = index["machine"].map(batches)
    index["layer"] = assign_layers(index, reset_mm=layer_reset_mm)
    return index.sort_values(["machine", "tool", "run"]).reset_index(drop=True)


def summarize_index(index: pd.DataFrame) -> dict:
    per_tool = index.groupby(["machine", "tool"]).agg(
        runs=("run", "size"),
        layers=("layer", "nunique"),
        contact_time_s_max=("cumulated_tool_contact_time", "max"),
        wear_min_um=("wear", "min"),
        wear_max_um=("wear", "max"),
    )
    runs_per_layer = index.groupby(["tool", "layer"]).size()
    n_cols = [c for c in index.columns if c.endswith("__nan")]
    return {
        "n_runs": int(len(index)),
        "n_tools": int(index["tool"].nunique()),
        "n_machines": int(index["machine"].nunique()),
        "n_layers": int(runs_per_layer.size),
        "runs_per_layer": {str(k): int(v) for k, v in runs_per_layer.value_counts().sort_index().items()},
        "files_with_nan": int((index[n_cols].sum(axis=1) > 0).sum()),
        "non_increasing_time_samples": int(
            index[["time_machine__non_increasing", "time_sensor__non_increasing"]].to_numpy().sum()
        ),
        "per_tool": [
            {"machine": int(m), "tool": int(t), **{k: int(v) for k, v in r.items()}}
            for (m, t), r in per_tool.iterrows()
        ],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT)
    args = ap.parse_args(argv)
    p = params()["audit"]
    raw = args.raw_dir or raw_dir()
    index = build_index(raw, workers=p["workers"], layer_reset_mm=p["layer_reset_mm"])
    (args.out_dir / "data" / "interim").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "reports").mkdir(parents=True, exist_ok=True)
    index.to_parquet(args.out_dir / "data" / "interim" / "run_index.parquet", index=False)
    summary = summarize_index(index)
    # LF on every OS, so the DVC hash matches the Git checkout everywhere.
    (args.out_dir / "reports" / "audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"audited {summary['n_runs']} runs, {summary['n_tools']} tools, {summary['n_layers']} layers")


if __name__ == "__main__":
    main()
