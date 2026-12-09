#!/usr/bin/env python3
"""
Tableau de bord temps réel d'un entraînement en cours (à lancer dans un autre terminal).

    python3 monitor.py runs/<run>                 # fenêtre matplotlib rafraîchie toutes les 5 s
    python3 monitor.py runs/<run> --png live.png  # sans écran : régénère une image
    python3 monitor.py runs/<run> --text          # terminal uniquement

Il relit episodes.csv et updates_*.csv (écrits épisode par épisode par l'entraînement),
donc il n'interfère jamais avec Ryu, Mininet ou les agents.
Pour TensorBoard : tensorboard --logdir runs/<run>/tb
"""
import argparse
import time
from pathlib import Path

import pandas as pd

PHASE_COLOR = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
AGENT_COLOR = {"attacker": "#257de0", "defender": "#00b894"}
PANELS = [("ttc", "TTC (s)"), ("defense_success", "succès défensif"), ("atk_return", "R attaquant / ép."),
          ("def_return", "R défenseur / ép."), ("honeypot_captures", "captures honeypot"),
          ("mtd_invalidations", "invalidations MTD"), ("resources_mean", "ressources Edge"),
          ("latency_ms_mean", "latence légitime (ms)"), ("reconfig_ms_mean", "reconfiguration (ms)")]


def read(run):
    e = run / "episodes.csv"
    d = pd.read_csv(e) if e.exists() else None
    ups = {}
    for ag in ("attacker", "defender"):
        f = run / f"updates_{ag}.csv"
        if f.exists():
            ups[ag] = pd.read_csv(f)
    return d, ups


def text_report(d, ups, win):
    last = d.tail(win)
    ph = int(last.phase.iloc[-1])
    print(f"\n[{time.strftime('%H:%M:%S')}] phase {ph}, épisode {int(last.episode.iloc[-1])} "
          f"(total {len(d)}) — moyenne des {len(last)} derniers épisodes")
    for k, lab in PANELS:
        if k in last:
            print(f"   {lab:26s} {last[k].mean():9.3f}")
    for ag, u in ups.items():
        r = u.iloc[-1]
        print(f"   PPO {ag:9s} #{int(r.get('n_updates', len(u)))}  entropie {-r.get('entropy_loss', float('nan')):.3f}  "
              f"KL {r.get('approx_kl', float('nan')):.4f}  var.expl {r.get('explained_variance', float('nan')):.3f}")


def draw(fig, d, ups, win):
    fig.clf()
    axs = fig.subplots(3, 4)
    flat = axs.ravel()
    x = d.global_episode
    for ax, (k, lab) in zip(flat, PANELS):
        if k not in d:
            continue
        for ph, g in d.groupby("phase"):
            ax.plot(g.global_episode, g[k].rolling(win, min_periods=1).mean(), color=PHASE_COLOR.get(ph), lw=1.8,
                    label=f"phase {ph}")
        ax.set_title(lab, fontsize=9)
        ax.grid(alpha=0.3)
    flat[0].legend(fontsize=7)
    for ax, (k, lab, sgn) in zip(flat[9:], [("entropy_loss", "entropie PPO", -1), ("approx_kl", "KL PPO", 1),
                                           ("explained_variance", "variance expliquée", 1)]):
        for ag, u in ups.items():
            if k in u:
                ax.plot(u.global_episode, sgn * u[k], color=AGENT_COLOR[ag], lw=1.2, label=ag)
        ax.set_title(lab, fontsize=9)
        ax.grid(alpha=0.3)
    if ups:
        flat[9].legend(fontsize=7)
    fig.suptitle(f"{d.scenario.iloc[0]} — épisode global {int(x.iloc[-1])} — phase {int(d.phase.iloc[-1])} "
                 f"(moy. glissante {win})", fontsize=10)
    fig.tight_layout()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--every", type=float, default=5.0)
    ap.add_argument("--win", type=int, default=25)
    ap.add_argument("--png", default=None)
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    fig = None
    if not a.text:
        import matplotlib
        if a.png:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(16, 9))
        if not a.png:
            plt.ion()
    while True:
        d, ups = read(run)
        if d is not None and len(d):
            if a.text:
                text_report(d, ups, a.win)
            else:
                draw(fig, d, ups, a.win)
                if a.png:
                    fig.savefig(a.png, dpi=100)
                else:
                    import matplotlib.pyplot as plt
                    plt.pause(0.01)
        if a.once:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
