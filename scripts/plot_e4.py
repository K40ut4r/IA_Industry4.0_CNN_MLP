"""Figures for E4 (cross-machine diagnostics).

Usage: python scripts/plot_e4.py
Outputs (reports/e4/)
- wear_trajectories.png: VB vs contact time for every tool
- bias_by_wear.png: layer bias of the saved predictions on each unseen machine, by wear bin
- equivalent_vs_bias.png: matched-wear force offsets in µm of wear vs the Random Forest's bias
- torque_spectrum.png: median spindle-torque spectrum per machine, with where each spindle harmonic
  would appear without an anti-alias filter
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "e4"
MCOL = {1: "#30638e", 2: "#edae49", 3: "#d1495b"}
BINS = ["[0, 25)", "[25, 50)", "[50, 75)", "[75, 100)", "[100, 125)", "[125, 175)"]


def wear_trajectories() -> None:
    f = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    for (m, t), g in f.groupby(["machine", "tool"]):
        ax.plot(
            g.cumulated_tool_contact_time,
            g.wear,
            color=MCOL[m],
            lw=1.2,
            label=f"M{m}" if t % 3 == 1 else None,
        )
        ax.annotate(
            f"T{t}", (g.cumulated_tool_contact_time.iloc[-1], g.wear.iloc[-1]), fontsize=7, color=MCOL[m]
        )
    ax.axhline(100, color="black", lw=0.6, ls=":")
    ax.set_xlabel("cumulated contact time (s)")
    ax.set_ylabel("VB (µm)")
    ax.set_title("Wear trajectories: M2 (tool batch B) reaches 100 µm about 1.6× later", fontsize=11)
    ax.legend(frameon=False)
    fig.savefig(OUT / "wear_trajectories.png", dpi=130)


def bias_by_wear() -> None:
    e = pd.read_csv(OUT / "error_by_wear.csv")
    e = e[(e.protocol == "leave_one_machine_out") & (e.unit_type == "machine")]
    show = [
        ("time_only", "time", "time-only"),
        ("random_forest", "force", "RF force"),
        ("random_forest", "both", "RF force + controller"),
        ("cnn", "force", "CNN force"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True, constrained_layout=True)
    x = np.arange(len(BINS))
    for ax, m in zip(axes, (1, 2, 3), strict=True):
        for (model, inp, label), ls in zip(show, ("-", "-", "--", ":"), strict=True):
            g = e[(e.unit == m) & (e.model == model) & (e.input_set == inp)].set_index("bin").reindex(BINS)
            ax.plot(
                x,
                g.bias,
                ls=ls,
                marker="o",
                ms=3.5,
                label=label,
                color="#888888"
                if model == "time_only"
                else ("#d1495b" if model == "random_forest" else "#00798c"),
            )
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x, [b.replace(", ", "–").strip("[)") for b in BINS], fontsize=8)
        ax.set_xlabel("true VB bin (µm)")
        ax.set_title(f"M{m} held out", fontsize=10)
    axes[0].set_ylabel("layer bias, prediction − label (µm)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Where along tool life each unseen machine's error arises", fontsize=11)
    fig.savefig(OUT / "bias_by_wear.png", dpi=130)


def equivalent_vs_bias() -> None:
    e = pd.read_csv(OUT / "equivalent_vs_bias.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, feat, label in [
        (axes[0], "um_eq_force_z__mean", "Z force mean"),
        (axes[1], "um_eq_force_xy__mean", "XY force mean"),
    ]:
        for unit_type, marker in (("tool", "o"), ("machine", "s")):
            g = e[e.unit_type == unit_type]
            colors = [MCOL[(u - 1) // 3 + 1] if unit_type == "tool" else MCOL[u] for u in g.unit]
            ax.scatter(
                g[feat],
                g.bias_random_forest_force,
                c=colors,
                marker=marker,
                s=40 if marker == "o" else 70,
                edgecolor="black",
                lw=0.5,
            )
            for u, xv, yv in zip(g.unit, g[feat], g.bias_random_forest_force, strict=True):
                ax.annotate(
                    ("T" if unit_type == "tool" else "M") + str(u),
                    (xv, yv),
                    fontsize=7,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        lim = [-25, 25]
        ax.plot(lim, lim, color="black", lw=0.6, ls=":")
        ax.axhline(0, color="#bbbbbb", lw=0.5)
        ax.axvline(0, color="#bbbbbb", lw=0.5)
        ax.set_xlabel(f"{label}: offset at matched wear, in µm of wear")
        ax.set_title(label, fontsize=10)
    axes[0].set_ylabel("Random Forest (force) bias, µm")
    fig.suptitle(
        "Force offsets at the same wear vs the model's bias (circles: tools, LOTO; squares: machines, LOMO)",
        fontsize=10,
    )
    fig.savefig(OUT / "equivalent_vs_bias.png", dpi=130)


def torque_spectrum() -> None:
    s = pd.read_csv(OUT / "torque_spectrum.csv")
    b = pd.read_csv(OUT / "torque_bands.csv")
    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    for m in (1, 2, 3):
        ax.semilogy(s.freq_hz, s[f"M{m}"].clip(lower=1e-6), color=MCOL[m], lw=1.1, label=f"M{m}")
    for _, r in b.iterrows():
        ax.axvline(r.appears_at_hz, color="black", lw=0.5, ls="-" if r.kind == "below Nyquist" else ":")
        ax.annotate(
            f"{int(r.harmonic_of_rev)}×rev", (r.appears_at_hz, 0.5), fontsize=7, rotation=90, va="top"
        )
    ax.set_xlabel("frequency (Hz), sampled at 500 Hz")
    ax.set_ylabel("share of power (median over runs)")
    ax.set_title(
        "Spindle torque: dotted lines mark where spindle harmonics above 250 Hz would fold without a filter",
        fontsize=10,
    )
    ax.legend(frameon=False)
    fig.savefig(OUT / "torque_spectrum.png", dpi=130)


def main() -> None:
    wear_trajectories()
    bias_by_wear()
    equivalent_vs_bias()
    torque_spectrum()


if __name__ == "__main__":
    main()
