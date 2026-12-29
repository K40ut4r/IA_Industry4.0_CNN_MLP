"""Feature stage: one row of steady-cut features per run.

Usage: python -m machinaiq.features.build
Output: data/processed/features.parquet (id/label columns + feature columns)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from machinaiq.config import PROJECT_ROOT, params, raw_dir
from machinaiq.data.io import read_run
from machinaiq.features.leakage import assert_no_leakage
from machinaiq.features.signal import feature_groups, run_features

ID_COLUMNS = [
    "filename",
    "machine",
    "tool",
    "tool_batch",
    "run",
    "layer",
    "cumulated_tool_contact_time",
    "wear",
]


def _features_for(path: Path) -> dict[str, float | str]:
    return {"filename": path.name, **run_features(read_run(path))}


def build_features(index: pd.DataFrame, raw: Path, workers: int = 1) -> pd.DataFrame:
    paths = [raw / f for f in index["filename"]]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_features_for, paths, chunksize=32))
    else:
        rows = [_features_for(p) for p in paths]
    feats = pd.DataFrame(rows)
    groups = feature_groups(list(feats.columns))
    assert_no_leakage(groups["both"])
    return index[ID_COLUMNS].merge(feats, on="filename", validate="one_to_one")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = ap.parse_args(argv)
    index = pd.read_parquet(args.root / "data" / "interim" / "run_index.parquet")
    feats = build_features(index, args.raw_dir or raw_dir(), workers=params()["features"]["workers"])
    out = args.root / "data" / "processed" / "features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out, index=False)
    print(f"features: {feats.shape[0]} runs x {feats.shape[1] - len(ID_COLUMNS)} columns")


if __name__ == "__main__":
    main()
