"""Figure for E8: layer MAE on a new machine's other tools vs. how much of the first tool was measured.

Usage: python scripts/plot_e8.py
Output: reports/e8/recalibration_curve.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHOW = [
    ("random_forest_force", "offset", "RF force + offset", "#d1495b", "-"),
    ("random_forest_force", "linear", "RF force + linear", "#d1495b", ":"),
    ("time_only_time", "linear", "time-only (known machines) + linear", "#888888", "-"),
    ("cnn_force", "offset", "CNN force + offset", "#edae49", "-"),
    ("calibration_tool_time", "time_from_calibration", "time curve of the calibration tool", "#2e86ab", "-"),
]


def main() -> None:
    s = pd.read_csv(ROOT / "reports" / "e8" / "summary.csv", dtype={"n_cal_layers": str})
    order = [n for n in ["1", "2", "4", "8", "12", "16", "20", "all"] if n in set(s.n_cal_layers)]
    x = range(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True)
    for ax, metric, title in [
        (axes[0], "layer_mae_mean", "all layers"),
        (axes[1], "eol_layer_mae_mean", "end of life (VB ≥ 100 µm)"),
    ]:
        for base, method, label, color, ls in SHOW:
            g = s[(s.base == base) & (s.method == method)].set_index("n_cal_layers").reindex(order)
            ax.plot(x, g[metric], color=color, ls=ls, marker="o", ms=3.5, lw=1.5, label=label)
        none = s[(s.base == "random_forest_force") & (s.method == "none")][metric].iloc[0]
        ax.axhline(none, color="#d1495b", lw=0.9, ls="--", label="RF force, no recalibration")
        ax.set_title(f"layer MAE on the other tools, {title}")
        ax.set_ylim(0, 60)
        ax.set_xticks(list(x))
        wear = (
            s[s.method == "time_from_calibration"]
            .set_index("n_cal_layers")
            .reindex(order)["cal_wear_max_mean"]
        )
        ax.set_xticklabels([f"{n}\n({w:.0f} µm)" for n, w in zip(order, wear, strict=True)], fontsize=8)
        ax.set_xlabel("measured layers on the calibration tool (mean VB reached)")
    axes[0].set_ylabel("µm (mean over 9 cases)")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("E8: recalibrating on a new machine from the first tool's measurements", fontsize=11)
    fig.tight_layout()
    out = ROOT / "reports" / "e8" / "recalibration_curve.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
