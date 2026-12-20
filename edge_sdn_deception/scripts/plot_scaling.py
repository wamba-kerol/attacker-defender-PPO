#!/usr/bin/env python3
"""Scaling curves (R2-Q10) from scaling_<scenario>.csv.

    python3 scripts/plot_scaling.py revision_20261216/results/scaling_iot.csv

Writes fig_scaling.png and fig_scaling.pdf next to the CSV (or in --out).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE = "#257de0"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

PANELS = [
    ("step_ms", "Duration of one simulation step", "ms", False),
    ("defender_inference_ms", "Defender inference (1 decision)", "ms", False),
    ("atk_actions", "Attacker action space", "actions", True),
    ("def_actions", "Defender action space", "actions", False),
    ("rules_installed", "OpenFlow rules installed", "rules", True),
    ("flowmods_per_mtd", "FlowMods per MTD mutation", "FlowMods", False),
]


def fmt(v):
    if v >= 100 or float(v).is_integer():
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out")
    a = ap.parse_args()
    df = pd.read_csv(a.csv).sort_values("total_nodes")
    out = Path(a.out) if a.out else Path(a.csv).parent
    out.mkdir(parents=True, exist_ok=True)
    x = df["total_nodes"]

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, (col, title, unit, logy) in zip(axes.flat, PANELS):
        y = df[col]
        ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=6,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.annotate(fmt(y.iloc[0]), (x.iloc[0], y.iloc[0]), textcoords="offset points",
                    xytext=(-8, 4), ha="right", fontsize=8.5, color=TEXT)
        ax.annotate(fmt(y.iloc[-1]), (x.iloc[-1], y.iloc[-1]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8.5, color=TEXT)
        ax.set_title(title, fontsize=10, loc="left", color=TEXT)
        ax.set_ylabel(unit + (" (log scale)" if logy else ""), color=TEXT2)
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, y.max() * 1.2)
        ax.set_xticks(list(x))
        ax.set_xlim(-25, x.max() * 1.08)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Total number of nodes", color=TEXT2)
    fig.suptitle("Scaling: 32 → 320 nodes (measured cost, no retraining)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_scaling.{ext}", dpi=200, facecolor="white")
    print("written:", out / "fig_scaling.png", "and .pdf")


if __name__ == "__main__":
    main()
