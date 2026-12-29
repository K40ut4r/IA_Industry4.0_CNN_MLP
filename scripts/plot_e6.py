"""Figure for E6: unfamiliarity score along tool life on each held-out machine, next to the error of
E1's Random Forest on force features.

Usage: python scripts/plot_e6.py
Output: reports/e6/lomo_unfamiliarity.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODE = "cv_tools"
SHOW = [
    ("isolation_forest", "controller", "Isolation Forest, controller", "#2e86ab"),
    ("mahalanobis", "force", "Mahalanobis, force", "#d1495b"),
]


def main() -> None:
    s = pd.read_parquet(ROOT / "data" / "processed" / "e6_scores.parquet")
    s = s[(s.protocol == "leave_one_machine_out") & (s.threshold_mode == MODE)]
    p = pd.read_parquet(ROOT / "data" / "processed" / "e1_predictions.parquet")
    p = p[(p.protocol == "leave_one_machine_out") & (p.model == "random_forest") & (p.input_set == "force")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4), sharex="col", sharey="row", height_ratios=[3, 2])
    for col, fold in enumerate(["M1", "M2", "M3"]):
        top, bottom = axes[0, col], axes[1, col]
        for det, inputs, label, color in SHOW:
            g = s[(s.fold == fold) & (s.detector == det) & (s.input_set == inputs)]
            for i, (_, gt) in enumerate(g.groupby("tool")):
                lay = gt.groupby("layer").agg(
                    c=("cumulated_tool_contact_time", "mean"), r=("score", "median")
                )
                thr = gt["threshold"].iloc[0]
                top.plot(lay.c, lay.r / thr, color=color, lw=1.2, alpha=0.85, label=label if i == 0 else None)
        top.axhline(1.0, color="black", lw=0.8, ls="--", label="alarm threshold" if col == 0 else None)
        top.set_yscale("log")
        top.set_title(f"held-out machine {fold}")
        g = p[p.fold == fold]
        for _, gt in g.groupby("tool"):
            lay = gt.groupby("layer").agg(
                c=("cumulated_tool_contact_time", "mean"), y=("wear", "mean"), yhat=("pred", "mean")
            )
            bottom.plot(lay.c, lay.yhat - lay.y, color="#555555", lw=1.0)
        bottom.axhline(0, color="black", lw=0.6)
        bottom.set_xlabel("cumulated contact time (s)")
    axes[0, 0].set_ylabel("layer median score / threshold")
    axes[1, 0].set_ylabel("RF-force error (µm)")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "E6: unfamiliarity on a new machine (threshold from training tools only) vs. E1 Random Forest error",
        fontsize=11,
    )
    fig.tight_layout()
    out = ROOT / "reports" / "e6" / "lomo_unfamiliarity.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
