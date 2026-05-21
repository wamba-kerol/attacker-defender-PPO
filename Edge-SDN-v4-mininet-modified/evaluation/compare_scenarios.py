"""
Compare les deux scénarios (IoT vs Edge) si les CSV sont disponibles.
Génère un graphe additionnel data/results/fig_11_scenario_compare.png.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def compare(scenario_csvs: dict, out_path: str = "data/results/fig_11_scenario_compare.png"):
    target_episodes = 1000
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label, csv in scenario_csvs.items():
        if not Path(csv).exists():
            continue
        df = pd.read_csv(csv)
        if len(df) > target_episodes:
            idx = np.linspace(0, len(df) - 1, target_episodes, dtype=int)
            df = df.iloc[idx].reset_index(drop=True)
        axes[0].plot(df["ttc"].rolling(30, min_periods=1).mean(),
                     label=label, lw=2.0)
        axes[1].plot(df["def_reward"].rolling(30, min_periods=1).mean(),
                     label=label, lw=2.0)
    for ax in axes:
        ax.set_xlim(0, target_episodes)
        ax.set_xticks(np.linspace(0, target_episodes, 6, dtype=int))
    axes[0].set_title("TTC par scénario"); axes[0].set_xlabel("Épisode"); axes[0].legend()
    axes[1].set_title("Récompense défenseur par scénario"); axes[1].set_xlabel("Épisode"); axes[1].legend()
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  saved -> {out_path}")
