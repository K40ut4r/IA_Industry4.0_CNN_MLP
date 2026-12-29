"""Figure for E5: layer MAE by sensor configuration, model and protocol.

Usage: python scripts/plot_e5.py
Output: reports/e5/sensor_configurations.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETS = [("force", "force (22)"), ("controller", "controller (18)"), ("both", "force + controller (40)")]
MODELS = [
    ("random_forest", "RF", "#d1495b", "o"),
    ("xgboost", "XGBoost", "#edae49", "s"),
    ("svr", "SVR", "#66a182", "D"),
    ("mlp", "MLP*", "#30638e", "^"),
    ("cnn", "CNN*", "#00798c", "v"),
]
REFS = {
    "leave_one_tool_out": ("time_per_machine", "time per machine"),
    "leave_one_machine_out": ("time_only", "time only"),
}
TITLES = {
    "leave_one_tool_out": "unseen tool, known machine (9 folds)",
    "leave_one_machine_out": "unseen machine (3 folds)",
}


def main() -> None:
    s = pd.read_csv(ROOT / "reports" / "e5" / "config_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for ax, protocol in zip(axes, ("leave_one_tool_out", "leave_one_machine_out"), strict=True):
        g = s[s.protocol == protocol]
        for k, (model, label, color, marker) in enumerate(MODELS):
            h = g[g.model == model].set_index("input_set")
            x = np.arange(len(SETS)) + (k - 2) * 0.12
            y = [h.layer_mae_mean.get(i, np.nan) for i, _ in SETS]
            hi = [h.layer_mae_worst.get(i, np.nan) for i, _ in SETS]
            ax.vlines(x, y, hi, color=color, lw=0.8, alpha=0.6)
            ax.scatter(
                x, y, color=color, marker=marker, s=40, label=label, zorder=3, edgecolor="black", lw=0.4
            )
        ref_model, ref_label = REFS[protocol]
        ref = g[g.model == ref_model].layer_mae_mean.iloc[0]
        ax.axhline(ref, color="black", lw=0.9, ls="--", label=f"{ref_label} ({ref:.1f} µm)")
        ax.set_xticks(range(len(SETS)), [lab for _, lab in SETS])
        ax.set_ylabel("layer MAE, mean over folds (µm)")
        ax.set_title(TITLES[protocol], fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.suptitle(
        "Sensor configurations: mean (marker) and worst fold (top of line). "
        "*MLP and CNN train on one tool fewer",
        fontsize=10,
    )
    fig.savefig(ROOT / "reports" / "e5" / "sensor_configurations.png", dpi=130)


if __name__ == "__main__":
    main()
