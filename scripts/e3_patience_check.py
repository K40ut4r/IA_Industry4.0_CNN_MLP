"""E3 sensitivity check: does a longer early-stopping patience change the leave-one-machine-out result?

Many E3 fits stopped at epoch 7 with patience 6, i.e. the best inner-validation epoch was the first.
This reruns LOMO with patience 20 (max 40 epochs). It is reported next to E3, never used to choose
the E3 configuration: the held-out machines must not influence model selection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from machinaiq.config import PROJECT_ROOT, params
from machinaiq.pipelines.e2e3_neural import run_neural


def main() -> None:
    cfg = dict(params()["e3"], protocols=["leave_one_machine_out"], patience=20)
    feats = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
    npz = np.load(PROJECT_ROOT / "data" / "processed" / "windows.npz")
    windows = {"force": npz["force"], "ctrl": npz["ctrl"]}
    rows, _ = run_neural(feats, cfg, "cnn", windows)
    rows.insert(4, "patience", 20)
    rows.round(3).to_csv(
        PROJECT_ROOT / "reports" / "e3" / "sensitivity_patience20.csv", index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    main()
