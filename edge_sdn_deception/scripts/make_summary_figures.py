#!/usr/bin/env python3
"""Generates each summary figure (a to f) inside the folder of its data, one image per scenario.

    python3 scripts/make_summary_figures.py [--rev revision_20261216] [--force]

  (a) runs/seeds_<sc>/fig_a_phase3_learning.png            <- runs/seeds_<sc>/s*/episodes.csv (+ runs/ryu_<sc>_s0)
  (b) results/<sc>/fig_b_dsr_by_phase.png                  <- results/<sc>/stats_per_seed.csv
  (c) results/<sc>/holdout/fig_c_holdout.png               <- results/<sc>/holdout/holdout.csv
  (d) results/<sc>/ablation/fig_d_ablation.png             <- results/<sc>/ablation/summary.csv (+ reproduce.log)
  (e) results/<sc>/ids/fig_e_ids.png                       <- results/<sc>/ids/ids_robustness.csv
  (f) results/fig_f_scaling.png                            <- results/scaling_iot.csv
Paths are relative to the revision folder. PNG at 110 dpi. The data are not modified.
Existing images are not overwritten unless --force is given.
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st

_ap = argparse.ArgumentParser()
_ap.add_argument("--rev", default=str(Path(__file__).resolve().parent.parent / "revision_20261216"))
_ap.add_argument("--force", action="store_true", help="overwrite existing images")
ARGS = _ap.parse_args()
REV = Path(ARGS.rev).resolve()
SCEN = {"iot": "Scenario 1 (IoT)", "edge": "Scenario 2 (Edge)"}
COL = {"iot": "#257de0", "edge": "#f47230"}
C3 = "#00b894"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
DPI, WIN, BLK = 110, 200, 100
HOR = {"iot": 50, "edge": 80}
ATT = {"coevolved": "co-evolved ph.3", "phase2": "PPO frozen ph.2", "phase1": "PPO frozen ph.1", "oracle": "scripted oracle",
       "greedy": "scripted greedy", "stealthy": "scripted stealthy", "random": "random"}
DEF = {"ppo": "dynamic PPO (this work)", "static": "static (phase 2)", "rule_adaptive": "threshold MTD [8]",
       "rhm": "periodic RHM [12]", "none": "none", "omniscient": "omniscient bound"}
VARIANT = {"honeypot+mtd": "honeypot + MTD (full)", "honeypot_seul": "honeypot only", "mtd_seul": "MTD only",
           "sans_reflexe_seuils": "no threshold reflex", "seuils_en_masque": "thresholds as action mask"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False})
written = []


def ci95(x):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    return float(st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def save(fig, path):
    if path.exists() and not ARGS.force:
        raise FileExistsError(f"{path} already exists: nothing is overwritten (use --force)")
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    written.append(path)


def blocks(run, col):
    e = pd.read_csv(run / "episodes.csv", usecols=["phase", "episode", col])
    e = e[e.phase == 3].sort_values("episode").reset_index(drop=True)
    return e.groupby(e.index // BLK)[col].mean().values


def fig_a(s):
    runs = sorted((p for p in (REV / "runs" / f"seeds_{s}").glob("s[0-9]*") if p.is_dir()), key=lambda p: int(p.name[1:]))
    emu = REV / "runs" / f"ryu_{s}_s0"
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for ax, (k, lab) in zip(axes, (("defense_success", "defense success"), ("ttc", "TTC (s)"))):
        M = np.vstack([blocks(r, k) for r in runs]); mu = M.mean(0)
        ci = np.array([ci95(M[:, t]) for t in range(M.shape[1])]); x = (np.arange(M.shape[1]) + 1) * BLK
        ax.fill_between(x, mu - ci, mu + ci, color=COL[s], alpha=0.18, lw=0)
        ax.plot(x, mu, color=COL[s], lw=2, label=f"simulation, {len(runs)} seeds (± 95% CI)")
        if (emu / "episodes.csv").exists():
            ax.plot(x, blocks(emu, k), color=TXT, lw=1.2, ls="--", label="Ryu + Mininet emulation, seed 0")
        if k == "ttc":
            ax.axhline(HOR[s], color=TXT2, lw=1, ls="--")
            ax.text(x[0], HOR[s], f"horizon {HOR[s]} s", va="bottom", fontsize=7.5, color=TXT2)
        ax.set_ylabel(lab); ax.grid(axis="y", color=GRID)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    axes[0].set_title(f"{SCEN[s]} — phase-3 learning (blocks of 100 episodes)", loc="left", fontsize=10)
    axes[1].set_xlabel("phase-3 episode")
    fig.tight_layout()
    save(fig, REV / "runs" / f"seeds_{s}" / "fig_a_phase3_learning.png")


def fig_b(s):
    ps = pd.read_csv(REV / "results" / s / "stats_per_seed.csv")
    g = ps.groupby("phase").defense_success
    mus, cis, n = g.mean(), g.apply(ci95), g.size()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(3), mus.values, 0.6, color=COL[s], yerr=cis.values, capsize=3, ecolor=TXT2)
    for i, (m, c) in enumerate(zip(mus.values, cis.values)):
        ax.text(i, m + c + 0.02, f"{m:.3f} ± {c:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(["phase 1\n(no defense)", "phase 2\n(static defense)", "phase 3\n(co-evolution)"])
    ax.set_ylim(0, 1); ax.grid(axis="y", color=GRID); ax.set_ylabel("defense success (last 200 episodes)")
    ax.set_title(f"{SCEN[s]} — defense success by phase, mean ± 95% CI (n = {n.iloc[0]} seeds)", loc="left", fontsize=10)
    save(fig, REV / "results" / s / "fig_b_dsr_by_phase.png")


def fig_c(s):
    h = pd.read_csv(REV / "results" / s / "holdout" / "holdout.csv")
    akeys = [k for k in ATT if k in set(h.attacker_key)]
    seen = h.groupby("attacker_key").seen_in_training.first()
    M = np.array([[h[(h.defender_key == d) & (h.attacker_key == a)].defense_success.iloc[0] for a in akeys] for d in DEF])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(akeys)))
    ax.set_xticklabels([ATT[k] + ("\n[seen]" if seen[k] else "\n[unseen]") for k in akeys], rotation=45, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(DEF))); ax.set_yticklabels(list(DEF.values()), fontsize=7.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.55 else TXT)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="defense success")
    ax.set_title(f"{SCEN[s]} — defenders × attackers (seed-0 run, 300 episodes per cell)", loc="left", fontsize=10)
    save(fig, REV / "results" / s / "holdout" / "fig_c_holdout.png")


def fig_d(s, reflex):
    sm = pd.read_csv(REV / "results" / s / "ablation" / "summary.csv")
    labels, mus, cis = [VARIANT.get(v, v) for v in sm.variant], list(sm.defense_success), list(sm.defense_success_ci95)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(range(len(labels)), mus, 0.7, color=COL[s], yerr=cis, capsize=3, ecolor=TXT2)
    if reflex is not None:
        ax.bar(len(labels), reflex, 0.7, color="white", edgecolor=COL[s], hatch="///", lw=1.2)
        labels.append("reflex only\n(1 eval., no CI)"); mus.append(reflex); cis.append(0.0)
    for i, (m, c) in enumerate(zip(mus, cis)):
        ax.text(i, min(m + c, 1.08) + 0.02, f"{m:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1.2); ax.grid(axis="y", color=GRID); ax.set_ylabel("defense success (phase 3, last 200 ep.)")
    ax.set_title(f"{SCEN[s]} — ablation, mean ± 95% CI (3 seeds)", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, REV / "results" / s / "ablation" / "fig_d_ablation.png")


def fig_e(s):
    d = pd.read_csv(REV / "results" / s / "ids" / "ids_robustness.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for col, sc in zip((COL["iot"], COL["edge"], C3), (1.0, 0.75, 0.5)):
        g = d[d.detection_scale == sc].sort_values("false_positive_rate")
        ax.fill_between(g.false_positive_rate, g.defense_success - g.defense_success_ci95,
                        g.defense_success + g.defense_success_ci95, color=col, alpha=0.15, lw=0)
        ax.plot(g.false_positive_rate, g.defense_success, color=col, lw=2, marker="o", ms=5, markeredgecolor="white",
                label=f"detection × {sc}")
    ax.set_ylim(0, 1); ax.grid(axis="y", color=GRID); ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("false positives per step"); ax.set_ylabel("defense success")
    ax.set_title(f"{SCEN[s]} — imperfect IDS (seed-0 run, 300 ep. per point, band = 95% CI)", loc="left", fontsize=10)
    save(fig, REV / "results" / s / "ids" / "fig_e_ids.png")


def fig_f():
    d = pd.read_csv(REV / "results" / "scaling_iot.csv").sort_values("total_nodes")
    pan = [("step_ms", "step duration (ms)", False), ("defender_inference_ms", "defender inference (ms)", False),
           ("atk_actions", "attacker actions (log)", True), ("def_actions", "defender actions", False),
           ("rules_installed", "OpenFlow rules (log)", True), ("flowmods_per_mtd", "FlowMods / MTD mutation", False)]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
    for ax, (col, lab, lg) in zip(axes.flat, pan):
        ax.plot(d.total_nodes, d[col], color=COL["iot"], lw=2, marker="o", ms=5, markeredgecolor="white")
        ax.set_title(lab, loc="left", fontsize=9); ax.set_xticks(list(d.total_nodes)); ax.grid(axis="y", color=GRID)
        if lg:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, d[col].max() * 1.2)
        ax.annotate(f"{d[col].iloc[-1]:g}", (d.total_nodes.iloc[-1], d[col].iloc[-1]), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel("total number of nodes")
    fig.suptitle("Scenario 1 (IoT) — scaling cost (untrained defender, sim backend)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, REV / "results" / "fig_f_scaling.png")


reflex = re.findall(r"(?:réflexe seul \(Algorithme 1 sans PPO\) vs attaquant initial :|"
                    r"reflex only \(Algorithm 1 without PPO\) vs initial attacker:) DSR ([\d.]+)",
                    (REV / "reproduce.log").read_text())
reflex = dict(zip(SCEN, map(float, reflex))) if len(reflex) == 2 else {}
for s in SCEN:
    fig_a(s); fig_b(s); fig_c(s); fig_d(s, reflex.get(s)); fig_e(s)
fig_f()
for p in written:
    print(p.relative_to(REV.parent))
