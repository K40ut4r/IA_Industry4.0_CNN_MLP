"""Figures for E10.

Usage: python scripts/plot_e10.py
Outputs (reports/e10/):
- coverage_width.png: layer coverage against mean width per method and calibration source
- trajectories.png: intervals along the life of each tool of one unseen machine
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "e10"
METHODS = {
    "abs": ("A abs", "o"),
    "band": ("B band", "s"),
    "norm": ("C norm", "D"),
    "qrf": ("D qrf", "^"),
    "cv_plus_clipped": ("CV+ clipped", "v"),
}
PANELS = [
    ("leave_one_tool_out", "nested_tools", "unseen tool: nested calibration"),
    ("leave_one_machine_out", "naive_tools", "unseen machine: naive (known machines only)"),
    ("leave_one_machine_out", "cross_machine", "unseen machine: cross-machine"),
]
COLORS = {"all": "black", "1": "#d1495b", "2": "#edae49", "3": "#00798c"}


def coverage_width(cov: pd.DataFrame) -> None:
    c = cov[(cov.model == "random_forest") & (cov.alpha == 0.1) & cov.group_type.isin(["overall", "machine"])]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True, constrained_layout=True)
    for ax, (protocol, source, title) in zip(axes, PANELS, strict=True):
        g = c[(c.protocol == protocol) & (c.source == source)]
        for method, (label, marker) in METHODS.items():
            for _, r in g[g.method == method].iterrows():
                is_all = r.group == "all"
                ax.scatter(
                    r.width_mean,
                    r.layer_coverage,
                    marker=marker,
                    s=70 if is_all else 30,
                    color=COLORS.get(str(r.group), "grey"),
                    edgecolor="black",
                    lw=0.4,
                    label=label if is_all else None,
                    zorder=3 if is_all else 2,
                )
        ax.axhline(0.9, color="grey", ls="--", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("mean interval width (µm)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("layer coverage (measured)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower right", title="black = all tools", title_fontsize=8)
    for m, col in COLORS.items():
        if m != "all":
            axes[2].scatter([], [], color=col, s=30, label=f"M{m}")
    axes[2].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle(
        "Nominal 90% target, no formal guarantee. Coloured: per machine. Standard CV+ at 90% is infinite.",
        fontsize=10,
    )
    fig.savefig(OUT / "coverage_width.png", dpi=130)


def trajectories(iv: pd.DataFrame, machine: int = 3) -> None:
    g = iv[
        (iv.protocol == "leave_one_machine_out")
        & (iv.model == "random_forest")
        & (iv.method == "abs")
        & (iv.alpha == 0.1)
        & (iv.machine == machine)
    ]
    tools = sorted(g.tool.unique())
    fig, axes = plt.subplots(1, len(tools), figsize=(15, 4.2), sharey=True, constrained_layout=True)
    for ax, tool in zip(axes, tools, strict=True):
        for source, color in (("cross_machine", "#9ecae1"), ("naive_tools", "#3182bd")):
            s = g[(g.tool == tool) & (g.source == source)].sort_values("c")
            ax.fill_between(s.c, s.lower, s.upper, color=color, alpha=0.6, label=source.replace("_", " "))
        s = g[(g.tool == tool) & (g.source == "naive_tools")].sort_values("c")
        ax.plot(s.c, s.wear, color="black", lw=1.4, label="label (interpolated)")
        ax.plot(s.c, s.pred, color="#d1495b", lw=1.2, label="RF estimate")
        ax.axhline(100, color="grey", ls="--", lw=0.8)
        ax.set_title(f"T{tool} (machine M{machine} unseen)", fontsize=10)
        ax.set_xlabel("contact time (s)")
    axes[0].set_ylabel("VB (µm)")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Method A, nominal 90% target: naive vs cross-machine calibration", fontsize=10)
    fig.savefig(OUT / "trajectories.png", dpi=130)


def main() -> None:
    coverage_width(pd.read_csv(OUT / "coverage.csv"))
    trajectories(pd.read_parquet(ROOT / "data" / "processed" / "e10_intervals.parquet"))


if __name__ == "__main__":
    main()
