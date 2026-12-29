"""Figure for E1: predicted vs. labelled wear along tool life, per held-out machine.

Usage: python scripts/plot_e1.py
Output: reports/e1/lomo_trajectories.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHOW = [("time_only", "time", "time-only", "#888888"), ("random_forest", "force", "RF on force", "#d1495b")]


def main() -> None:
    p = pd.read_parquet(ROOT / "data" / "processed" / "e1_predictions.parquet")
    p = p[p.protocol == "leave_one_machine_out"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (fold, g) in zip(axes, p.groupby("fold"), strict=True):
        for i, (_, gt) in enumerate(g[g.model == "time_only"].groupby("tool")):
            lay = gt.groupby("layer").agg(c=("cumulated_tool_contact_time", "mean"), y=("wear", "mean"))
            ax.plot(lay.c, lay.y, color="black", lw=1.5, label="label (interpolated)" if i == 0 else None)
        for model, inp, label, color in SHOW:
            gm = g[(g.model == model) & (g.input_set == inp)]
            for i, (_, gt) in enumerate(gm.groupby("tool")):
                lay = gt.groupby("layer").agg(c=("cumulated_tool_contact_time", "mean"), p=("pred", "mean"))
                ax.plot(lay.c, lay.p, color=color, lw=1, alpha=0.9, label=label if i == 0 else None)
        ax.set_title(f"held-out machine {fold}")
        ax.set_xlabel("cumulated contact time [s]")
        ax.axhline(150, color="#bbbbbb", lw=0.8, ls=":")
    axes[0].set_ylabel("flank wear VB [µm] (layer mean)")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("E1, leave-one-machine-out: neither time nor force features transfer reliably", fontsize=11)
    fig.tight_layout()
    out = ROOT / "reports" / "e1" / "lomo_trajectories.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
