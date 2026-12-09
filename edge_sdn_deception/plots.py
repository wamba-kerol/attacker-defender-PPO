#!/usr/bin/env python3
"""
Figures de l'article à partir d'un ou plusieurs runs (episodes.csv).

    python3 plots.py runs/<run>                    # un run
    python3 plots.py runs/scenario1_iot_sim_s*     # plusieurs graines -> moyenne ± IC 95 %
    python3 plots.py --combine-parts --out runs/combined/figures runs/part1 runs/part2 runs/part3

Produit dans <premier run>/figures/ (ou --out) :
  fig_ttc.png            TTC par phase (Fig. 4 / 9)
  fig_rewards.png        récompenses cumulées attaquant / défenseur (Fig. 5 / 10)
  fig_defense_success.png taux de succès défensif (Fig. 6 / 11)
  fig_deception.png      captures honeypot + invalidations MTD ; ressources ; latence (Fig. 7 / 12)
  fig_actions.png        répartition des actions de l'attaquant (Fig. 8 / 13)
  fig_ppo.png            diagnostics PPO des deux agents (entropie, KL, pertes, var. expliquée)
  summary.csv / summary.md  régime établi (200 derniers épisodes) par phase
"""
import argparse
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PHASE_NAME = {1: "Phase 1 — sans défense", 2: "Phase 2 — défense statique", 3: "Phase 3 — défense dynamique (PPO)"}
PHASE_COLOR = {1: "#d62728", 2: "#ff7f0e", 3: "#2ca02c"}   # ordre catégoriel fixe
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "legend.frameon": False, "figure.dpi": 130})


def load(paths, combine_parts=False):
    frames = []
    for p in paths:
        f = Path(p) / "episodes.csv"
        if f.exists():
            d = pd.read_csv(f)
            if "honeypot_captures" not in d:
                required = {"deception_events", "mtd_invalidations"}
                available = required.intersection(d.columns)
                if required.issubset(d.columns):
                    d["honeypot_captures"] = d["deception_events"] - d["mtd_invalidations"]
                    if (d["honeypot_captures"].dropna() < 0).any():
                        raise ValueError(f"{f}: deception_events est inférieur à mtd_invalidations")
                elif available:
                    missing = ", ".join(sorted(required - set(d.columns)))
                    raise ValueError(f"{f}: impossible de reconstituer honeypot_captures; colonnes absentes: {missing}")
            d["run"] = str(p)
            frames.append(d)
    if not frames:
        sys.exit("aucun episodes.csv trouvé")
    if combine_parts:
        scenarios = {str(d["scenario"].iloc[0]) for d in frames}
        seeds = {int(d["seed"].iloc[0]) for d in frames}
        if len(scenarios) != 1 or len(seeds) != 1:
            sys.exit("--combine-parts exige des fragments du même scénario et de la même graine")
        next_episode = {}
        next_global_episode = 1
        combined = []
        for d in frames:
            d = d.sort_values("global_episode", kind="stable").copy()
            for phase in d["phase"].drop_duplicates():
                mask = d["phase"] == phase
                phase = int(phase)
                start = next_episode.get(phase, 1)
                count = int(mask.sum())
                d.loc[mask, "episode"] = np.arange(start, start + count)
                next_episode[phase] = start + count
            d["global_episode"] = np.arange(next_global_episode, next_global_episode + len(d))
            next_global_episode += len(d)
            d["run"] = "combined"
            combined.append(d)
        return pd.concat(combined, ignore_index=True)
    return pd.concat(frames, ignore_index=True)


def smooth_band(d, phase, col, win):
    """Moyenne glissante par run, puis moyenne ± IC95 % entre runs."""
    sub = d[d.phase == phase]
    curves = []
    for _, g in sub.groupby("run"):
        s = g.sort_values("episode").set_index("episode")[col].astype(float)
        curves.append(s.rolling(win, min_periods=1).mean())
    if not curves:
        return None
    m = pd.concat(curves, axis=1)
    mean = m.mean(axis=1)
    n = m.notna().sum(axis=1)
    ci = 1.96 * m.std(axis=1, ddof=1) / np.sqrt(n.clip(lower=1))
    return mean, ci.fillna(0.0), int(m.shape[1])


def line_by_phase(ax, d, col, win, phases=(1, 2, 3), label=True):
    for ph in phases:
        r = smooth_band(d, ph, col, win)
        if r is None:
            continue
        mean, ci, n = r
        c = PHASE_COLOR[ph]
        ax.plot(mean.index, mean.values, color=c, label=PHASE_NAME[ph] if label else None)
        if n > 1:
            ax.fill_between(mean.index, (mean - ci).values, (mean + ci).values, color=c, alpha=0.18, lw=0)
    ax.set_xlabel("épisode (dans la phase)")


def fig_ttc(d, out, win, title):
    fig, ax = plt.subplots(figsize=(7, 4))
    line_by_phase(ax, d, "ttc", win)
    hz = d["sim_time"].max()
    ax.set_ylabel("Time to compromise (s)")
    ax.set_title(f"{title} — TTC (moy. glissante {win} ép.; censuré à l'horizon)", color=INK, fontsize=10)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out / "fig_ttc.png")
    plt.close(fig)


def fig_rewards(d, out, title):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, lab, phases in ((axs[0], "atk_return", "attaquant", (1, 2, 3)),
                                 (axs[1], "def_return", "défenseur", (2, 3))):
        for ph in phases:
            for k, (_, g) in enumerate(d[d.phase == ph].groupby("run")):
                g = g.sort_values("episode")
                ax.plot(g.episode, g[col].cumsum(), color=PHASE_COLOR[ph], alpha=1.0 if k == 0 else 0.35,
                        lw=2 if k == 0 else 1, label=PHASE_NAME[ph] if k == 0 else None)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_ylabel(f"récompense cumulée {lab}")
        ax.set_xlabel("épisode (dans la phase)")
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(f"{title} — récompenses cumulées", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_rewards.png")
    plt.close(fig)


def fig_dsr(d, out, win, title):
    fig, ax = plt.subplots(figsize=(7, 4))
    line_by_phase(ax, d, "defense_success", win, phases=(2, 3))
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("taux de succès défensif")
    ax.set_title(f"{title} — succès défensif (moy. glissante {win} ép.)", color=INK, fontsize=10)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out / "fig_defense_success.png")
    plt.close(fig)


def fig_deception(d, out, win, title):
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, col, lab in ((axs[0], "mtd_invalidations", "invalidations MTD / épisode"),
                         (axs[1], "honeypot_captures", "captures honeypot / épisode"),
                         (axs[2], "resources_mean", "fraction de ressources Edge"),
                         (axs[3], "latency_ms_mean", "latence trafic légitime (ms)")):
        line_by_phase(ax, d, col, win, label=(ax is axs[0]))
        ax.set_ylabel(lab)
    if "latency_ms_mean" in d:
        axs[3].axhline(50, color=INK2, lw=1, ls="--")
        axs[3].text(1, 50, " plafond 50 ms", color=INK2, va="bottom", fontsize=8)
    axs[0].legend(loc="best", fontsize=8)
    fig.suptitle(f"{title} — pression de déception et coût opérationnel", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_deception.png")
    plt.close(fig)


def fig_actions(d, out, title):
    kinds = ["scan", "exploit", "pivot", "wait"]
    lab = {"scan": "scan", "exploit": "exploit", "pivot": "pivot", "wait": "attente"}
    phases = sorted(d.phase.unique())
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(kinds))
    w = 0.8 / max(1, len(phases))
    for k, ph in enumerate(phases):
        sub = d[d.phase == ph]
        tot = sum(sub[f"atk_{a}"].sum() for a in kinds)
        vals = [100 * sub[f"atk_{a}"].sum() / max(1, tot) for a in kinds]
        bars = ax.bar(x + (k - (len(phases) - 1) / 2) * w, vals, w * 0.92, color=PHASE_COLOR[ph], label=PHASE_NAME[ph])
        for b, v in zip(bars, vals):
            if v >= 8:
                ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([lab[a] for a in kinds])
    ax.set_ylabel("% des actions de l'attaquant")
    ax.set_title(f"{title} — répartition des actions de l'attaquant", color=INK, fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_actions.png")
    plt.close(fig)


def fig_ppo(paths, out, title, combine_parts=False):
    keys = [("entropy_loss", "entropie (−perte)", -1), ("approx_kl", "KL approx.", 1),
            ("value_loss", "perte de valeur", 1), ("explained_variance", "variance expliquée", 1)]
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.6))
    colors = {"attacker": "#257de0", "defender": "#00b894"}
    any_ = False
    for agent in ("attacker", "defender"):
        frames = [pd.read_csv(f) for p in paths for f in [Path(p) / f"updates_{agent}.csv"] if f.exists()]
        if not frames:
            continue
        u = pd.concat(frames, ignore_index=True) if combine_parts else frames[0]
        any_ = True
        groups = [(None, u)] if not combine_parts else [
            (int(phase), u[u.phase == phase]) for phase in sorted(u.phase.unique())]
        offset = 0
        for phase, group in groups:
            for ax, (k, lab, sgn) in zip(axs, keys):
                if k in group:
                    color = colors[agent] if phase is None else PHASE_COLOR[phase]
                    label = agent if phase is None else f"P{phase} {agent}"
                    style = "-" if agent == "attacker" else "--"
                    ax.plot(np.arange(offset, offset + len(group)), sgn * group[k],
                            color=color, linestyle=style, label=label, lw=1.5)
                    ax.set_title(lab, fontsize=9, color=INK)
                    ax.set_xlabel("mise à jour PPO")
            offset += len(group)
    if any_:
        axs[0].legend(fontsize=8)
        suffix = " (fragments combinés)" if combine_parts else " (premier run)"
        fig.suptitle(f"{title} — diagnostics PPO{suffix}", color=INK, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "fig_ppo.png")
    plt.close(fig)


METRICS = [("ttc", "TTC (s)"), ("defense_success", "succès défensif"), ("atk_return", "R_atk / ép."),
           ("def_return", "R_def / ép."), ("honeypot_captures", "captures honeypot"),
           ("mtd_invalidations", "invalidations MTD"), ("resources_mean", "ressources"),
           ("latency_ms_mean", "latence (ms)"), ("reconfig_ms_mean", "reconfiguration (ms)"),
           ("atk_scan_frac", "part scan"), ("atk_exploit_frac", "part exploit")]


def summary(d, window):
    from scipy import stats
    rows = []
    for ph in sorted(d.phase.unique()):
        per_run = []
        for run, g in d[d.phase == ph].groupby("run"):
            g = g.sort_values("episode").tail(window)
            per_run.append({k: g[k].mean() for k, _ in METRICS if k in g})
        pr = pd.DataFrame(per_run)
        row = {"phase": ph, "runs": len(pr)}
        for k, lab in METRICS:
            if k not in pr:
                continue
            x = pr[k].dropna()
            m = x.mean()
            half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
            row[lab] = m
            row[lab + " ±IC95"] = half
        rows.append(row)
    return pd.DataFrame(rows)


def generate(paths, out=None, win=50, steady=200, combine_parts=False):
    """Génère les figures et les résumés d'un ou plusieurs runs."""
    paths = [str(p) for p in paths]
    d = load(paths, combine_parts=combine_parts)
    out = Path(out or Path(paths[0]) / "figures")
    out.mkdir(parents=True, exist_ok=True)
    title = str(d["scenario"].iloc[0]).replace("scenario1_iot", "Scénario 1 (IoT)").replace("scenario2_edge", "Scénario 2 (Edge)")
    if d.run.nunique() > 1:
        title += f" — {d.run.nunique()} graines"
    fig_ttc(d, out, win, title)
    fig_rewards(d, out, title)
    fig_dsr(d, out, win, title)
    fig_deception(d, out, win, title)
    fig_actions(d, out, title)
    fig_ppo(paths, out, title, combine_parts=combine_parts)
    s = summary(d, steady)
    s.to_csv(out / "summary.csv", index=False)
    try:
        summary_md = s.round(3).to_markdown(index=False)
    except ImportError:
        summary_md = s.round(3).to_string(index=False)
    with open(out / "summary.md", "w") as f:
        f.write(summary_md)
    print(s.round(3).T.to_string())
    print(f"\nFigures : {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--win", type=int, default=50)
    ap.add_argument("--steady", type=int, default=200)
    ap.add_argument("--combine-parts", action="store_true",
                    help="assembler, dans l'ordre fourni, plusieurs fragments d'un même run")
    a = ap.parse_args()
    paths = [p for r in a.runs for p in sorted(glob.glob(r))] or a.runs
    generate(paths, out=a.out, win=a.win, steady=a.steady, combine_parts=a.combine_parts)


if __name__ == "__main__":
    main()
