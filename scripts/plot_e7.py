"""Figures for E7.

Usage: python scripts/plot_e7.py
Outputs
- reports/e7/family_shares.png: SHAP share of each feature family, per fold
- reports/e7/machine_bias.png: matched-wear decomposition of each held-out machine's prediction gap
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = [
    ("force_xy_level", "force XY level", "#d1495b"),
    ("force_xy_spectrum", "force XY spectrum", "#edae49"),
    ("force_z_level", "force Z level", "#00798c"),
    ("force_shape", "force shape (skew, kurtosis)", "#66a182"),
    ("spindle_torque", "spindle torque", "#30638e"),
    ("contour_deviation", "contour deviation", "#888888"),
]
PROTO = {"leave_one_tool_out": "unseen tool (LOTO)", "leave_one_machine_out": "unseen machine (LOMO)"}
INPUTS = {"force": "force", "both": "force + controller"}


def family_shares() -> None:
    f = pd.read_csv(ROOT / "reports" / "e7" / "family_importance.csv")
    fig, axes = plt.subplots(
        2, 2, figsize=(13, 7), sharey=True, gridspec_kw={"width_ratios": [9, 3]}, constrained_layout=True
    )
    for i, input_set in enumerate(INPUTS):
        for j, protocol in enumerate(PROTO):
            ax = axes[i, j]
            g = f[(f.protocol == protocol) & (f.input_set == input_set)]
            w = g.pivot_table(index="fold", columns="family", values="shap_share", aggfunc="first")
            bottom = np.zeros(len(w))
            for fam, label, color in FAMILIES:
                if fam in w:
                    ax.bar(w.index, w[fam], bottom=bottom, color=color, label=label, width=0.75)
                    bottom += w[fam].to_numpy()
            ax.set_title(f"{INPUTS[input_set]}, {PROTO[protocol]}", fontsize=10)
            ax.set_ylim(0, 1)
            if j == 0:
                ax.set_ylabel("share of mean |SHAP|")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle("Which feature families the Random Forest relies on, per held-out fold", fontsize=12)
    fig.savefig(ROOT / "reports" / "e7" / "family_shares.png", dpi=130)


def machine_bias() -> None:
    b = pd.read_csv(ROOT / "reports" / "e7" / "machine_bias.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True, constrained_layout=True)
    for ax, input_set in zip(axes, INPUTS, strict=True):
        g = b[b.input_set == input_set].set_index("fold")
        x = np.arange(len(g))
        fams = [(f, lab, c) for f, lab, c in FAMILIES if f"d_{f}" in g and g[f"d_{f}"].notna().any()]
        w = 0.8 / (len(fams) + 1)
        for k, (fam, label, color) in enumerate(fams):
            ax.bar(x + k * w, g[f"d_{fam}"], width=w, color=color, label=label)
        ax.bar(x + len(fams) * w, g.d_pred, width=w, color="black", label="total prediction gap")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x + 0.4 - w / 2, [f"{m} held out\n(bias {v:+.1f} µm)" for m, v in g.test_bias.items()])
        ax.set_title(INPUTS[input_set], fontsize=10)
        ax.set_ylabel("held-out minus training machines, µm")
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(
        "Prediction gap at matched wear, split by feature family (SHAP; describes the model, not a cause)",
        fontsize=11,
    )
    fig.savefig(ROOT / "reports" / "e7" / "machine_bias.png", dpi=130)


def main() -> None:
    family_shares()
    machine_bias()


if __name__ == "__main__":
    main()
