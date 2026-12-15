#!/usr/bin/env python3
"""
Expériences demandées par les reviewers (Scientific Reports).

  seeds        lance N graines indépendantes (R2-Q5)          python3 experiments.py seeds --scenario iot --n 10 --jobs 2
  stats        IC 95 % + Wilcoxon / t appariés phase 2 vs 3 (R2-Q5)  python3 experiments.py stats "runs/seeds_iot/s*"
  holdout      défenseur entraîné vs attaquants jamais vus (R2-Q7)
               + baselines de la littérature réimplémentées (R1)  python3 experiments.py holdout runs/<run>
               (colonne seen_in_training ; --extra-attackers a.zip,b.zip : PPO d'autres graines)
  league_compare  avec / sans league training, par type d'attaquant (IC 95 %, t apparié)
  ablation     honeypot seul / MTD seul / les deux / réflexe seul (R2-Q6)
  ids          détection imparfaite : faux positifs / faux négatifs (R2-Q8)
  sensitivity  coût c(a), pénalité de brèche, δ, α, seuils (R2-Q3)
  scaling      au-delà de 32 nœuds : espaces, inférence, pas, latence (R2-Q10)
  latency      latence de reconfiguration RÉELLE (Ryu + Mininet requis) (R2-Q9)

Toutes les expériences utilisent par défaut le backend sim (même jeu) ; `--backend ryu`
les rejoue sur le vrai réseau.
"""
import argparse
import glob
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from sdn_edge.backends import make_backend                       # noqa: E402
from sdn_edge.config import load_config                          # noqa: E402
from sdn_edge.game import DeceptionGame                          # noqa: E402
from sdn_edge.policies import (PPOAttacker, PPODefender, make_attacker,  # noqa: E402
                               make_defender, play_episode)

METRICS = ["ttc", "defense_success", "atk_return", "def_return", "honeypot_captures",
           "mtd_invalidations", "resources_mean", "latency_ms_mean", "reconfig_ms_mean"]


def _load_policy(path):
    from sb3_contrib import MaskablePPO
    return MaskablePPO.load(str(path), device="cpu").policy


def _run_cfg(run):
    meta = json.loads((Path(run) / "run_meta.json").read_text())
    return meta["config"]


def evaluate(cfg, attacker, defender, episodes, seed=123):
    g = DeceptionGame(cfg, make_backend(cfg, seed), seed=seed)
    rows = [play_episode(g, attacker, defender) for _ in range(episodes)]
    return pd.DataFrame(rows)


def ci95(x):
    from scipy import stats
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def fmt(d, keys=("ttc", "defense_success", "atk_return", "def_return", "resources_mean")):
    out = {}
    for k in keys:
        out[k] = d[k].mean()
        out[k + "_ci95"] = ci95(d[k])
    return out


# ----------------------------------------------------------------------
def cmd_seeds(a):
    out = Path(a.out or f"runs/seeds_{a.scenario}")
    out.mkdir(parents=True, exist_ok=True)

    def one(s):
        rd = out / f"s{s}"
        if (rd / "models" / "defender_phase3.zip").exists():
            return s, 0
        cmd = [sys.executable, str(ROOT / "train.py"), "--scenario", a.scenario, "--backend", a.backend,
               "--seed", str(s), "--run-dir", str(rd), "-v", "1"] + sum([["--set", x] for x in a.set], [])
        with open(out / f"s{s}.log", "w") as f:
            return s, subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if a.backend == "ryu":
        a.jobs = 1                                # un seul réseau : graines en série
    with ThreadPoolExecutor(a.jobs) as ex:
        for s, rc in ex.map(one, range(a.start, a.start + a.n)):
            print(f"graine {s} : {'OK' if rc == 0 else 'ÉCHEC rc=%d' % rc}", flush=True)


def steady(run, phase, window):
    d = pd.read_csv(Path(run) / "episodes.csv")
    d = d[d.phase == phase].sort_values("episode").tail(window)
    return {k: d[k].mean() for k in METRICS if k in d}


def cmd_stats(a):
    from scipy import stats
    runs = sorted(p for g in a.runs for p in glob.glob(g) if (Path(p) / "episodes.csv").exists())
    rows = []
    for r in runs:
        for ph in (1, 2, 3):
            s = steady(r, ph, a.window)
            if s:
                s.update(run=r, phase=ph)
                rows.append(s)
    d = pd.DataFrame(rows)
    print(f"{len(runs)} runs, régime établi = {a.window} derniers épisodes de chaque phase\n")
    table = []
    for ph, g in d.groupby("phase"):
        row = {"phase": ph, "n": len(g)}
        for k in ("ttc", "defense_success", "atk_return", "def_return", "resources_mean", "latency_ms_mean"):
            row[k] = f"{g[k].mean():.3f} ± {ci95(g[k]):.3f}"
        table.append(row)
    t = pd.DataFrame(table)
    print(t.to_string(index=False))
    p2 = d[d.phase == 2].set_index("run")
    p3 = d[d.phase == 3].set_index("run")
    common = p2.index.intersection(p3.index)
    tests = []
    for k in ("ttc", "defense_success", "atk_return"):
        x, y = p2.loc[common, k].values, p3.loc[common, k].values
        if len(common) >= 2:
            w = stats.wilcoxon(y, x, alternative="two-sided", zero_method="wilcox") if len(common) >= 6 else None
            tt = stats.ttest_rel(y, x)
            diff = y - x
            dz = diff.mean() / (diff.std(ddof=1) or np.nan)
            tests.append(dict(metric=k, n=len(common), mean_p2=x.mean(), mean_p3=y.mean(),
                              wilcoxon_W=(w.statistic if w else np.nan),
                              wilcoxon_p=(w.pvalue if w else np.nan),
                              t=tt.statistic, t_p=tt.pvalue, cohen_dz=dz))
    if tests:
        print("\nTests appariés phase 3 vs phase 2 (par graine) :")
        print(pd.DataFrame(tests).round(5).to_string(index=False))
        if len(common) < 6:
            print("(Wilcoxon nécessite >= 6 graines pour pouvoir atteindre p < 0.05)")
    out = Path(a.out or "results")
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "stats_per_seed.csv", index=False)
    t.to_csv(out / "stats_summary.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "stats_tests.csv", index=False)
    print(f"\n-> {out}/stats_*.csv")


LEAGUE_ATTACKER_KEYS = ("phase1", "phase2", "greedy", "random", "oracle", "stealthy")


def league_info(run, cfg):
    """(ligue activée ?, membres réellement présents dans le pool permanent du run)."""
    lg = (cfg.get("self_play") or {}).get("league") or {}
    if not lg.get("enabled", False):
        return False, set()
    f = Path(run) / "league.json"
    if f.is_file():
        return True, set(json.loads(f.read_text()).get("members", []))
    return True, set(lg.get("members", []))


def _extra_label(path):
    p = Path(path).resolve()
    run = p.parent.parent if p.parent.name == "models" else p.parent
    return f"PPO autre run ({run.parent.name}/{run.name}, {p.stem})"


def holdout_attackers(run, cfg, extra=()):
    """Attaquants du test hors pool, chacun avec sa clé et son statut « vu à l'entraînement ».
    Retourne {libellé: (clé, vu, fabrique)}. Sans ligue, libellés identiques à la version
    d'origine (seul le co-évolué est vu)."""
    m = Path(run) / "models"
    league_on, members = league_info(run, cfg)

    def seen(k):
        return league_on and k in members

    def lab(base, k, unseen_suffix=""):
        if seen(k):
            return f"{base} (vu : ligue)"
        return base + unseen_suffix

    att = {"co-évolué (fin phase 3)": ("coevolved", True, lambda: PPOAttacker(_load_policy(m / "attacker_phase3")))}
    att[lab("PPO gelé fin phase 2", "phase2", " (hors pool)")] = \
        ("phase2", seen("phase2"), lambda: PPOAttacker(_load_policy(m / "attacker_phase2")))
    att[lab("PPO gelé fin phase 1", "phase1", " (hors pool)")] = \
        ("phase1", seen("phase1"), lambda: PPOAttacker(_load_policy(m / "attacker_phase1")))
    for base, k in (("scripté oracle", "oracle"), ("scripté glouton", "greedy"),
                    ("scripté furtif", "stealthy"), ("aléatoire", "random")):
        att[lab(base, k)] = (k, seen(k), (lambda kk=k: make_attacker(kk, 3)))
    own = (m / "attacker_phase3.zip").resolve()
    for path in extra:
        if Path(path).resolve() == own:
            raise ValueError(f"--extra-attackers : {path} est l'attaquant co-évolué de ce run, pas un inconnu")
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        att[_extra_label(path)] = ("other_seed", False, (lambda pp=path: PPOAttacker(_load_policy(pp))))
    return att


def cmd_holdout(a):
    run = Path(a.run)
    cfg = _run_cfg(run)
    cfg["backend"]["kind"] = a.backend
    m = run / "models"
    defenders = {"PPO dynamique (ce travail)": ("ppo", lambda: PPODefender(_load_policy(m / "defender_phase3"), "ppo"))}
    for name, key in (("statique (phase 2)", "static"), ("MTD adaptative à seuils [8]", "rule_adaptive"),
                      ("RHM périodique [12]", "rhm"), ("aucune", "none")):
        defenders[name] = (key, lambda k=key: make_defender(k, cfg, 7))
    # Borne supérieure NON déployable : voit les compromissions réelles (Reviewer 2 Q8 :
    # montre ce que le modèle de détection permet au mieux d'atteindre).
    defenders["borne sup. omnisciente (non déployable)"] = ("omniscient", lambda: make_defender("omniscient", cfg, 7))
    if a.single_agent and Path(a.single_agent).exists():
        defenders["PPO mono-agent, adversaire gelé [28,40]"] = \
            ("single_agent", lambda: PPODefender(_load_policy(a.single_agent), "ppo_static_adv"))
    if getattr(a, "defenders", None):
        keep = set(a.defenders.split(","))
        defenders = {n: v for n, v in defenders.items() if v[0] in keep}
    extra = [x for x in (getattr(a, "extra_attackers", None) or "").split(",") if x]
    attackers = holdout_attackers(run, cfg, extra)
    league_on, members = league_info(run, cfg)
    if league_on:
        print(f"[holdout] run entraîné avec league training, membres vus : {sorted(members)}")
    rows = []
    for dn, (dk, df) in defenders.items():
        for an, (ak, seen, af) in attackers.items():
            d = evaluate(cfg, af(), df(), a.episodes)
            r = dict(defender=dn, attacker=an, defender_key=dk, attacker_key=ak,
                     seen_in_training=bool(seen), league_trained=league_on)
            r.update(fmt(d))
            rows.append(r)
            print(f"{dn:42s} vs {an:34s} DSR {r['defense_success']:.2f}±{r['defense_success_ci95']:.2f}  "
                  f"TTC {r['ttc']:5.1f}  res {r['resources_mean']:.3f}", flush=True)
    out = Path(a.out or run / "eval")
    out.mkdir(parents=True, exist_ok=True)
    df_rows = pd.DataFrame(rows)
    df_rows.to_csv(out / "holdout.csv", index=False)
    print("\nTaux de succès défensif (lignes : défenseurs, colonnes : attaquants)")
    for flag, title in ((True, "Attaquants VUS à l'entraînement (co-évolué"
                         + (" + membres de la ligue" if league_on else "") + ")"),
                        (False, "Attaquants INCONNUS (jamais vus à l'entraînement)")):
        sub = df_rows[df_rows.seen_in_training == flag]
        if len(sub):
            piv = sub.pivot(index="defender", columns="attacker", values="defense_success")
            print(f"\n--- {title} ---\n{piv.round(2).to_string()}")
    print(f"\n-> {out}/holdout.csv")


def cmd_league_compare(a):
    """Compare, pour le défenseur PPO, le succès défensif par type d'attaquant entre des
    runs sans ligue (--ref) et avec ligue (--league), appariés par graine
    (training.seed). Les attaquants « other_seed » sont moyennés par run."""
    from scipy import stats as st

    def load(globs, variant):
        out = []
        for r in sorted(p for g in globs for p in glob.glob(g) if Path(p).is_dir()):
            f = Path(r) / a.eval_dir / "holdout.csv"
            if not f.is_file():
                print(f"[league_compare] pas de {f}, ignoré")
                continue
            d = pd.read_csv(f)
            d = d[d.defender_key == "ppo"].copy()
            d["seed"] = int(_run_cfg(r)["training"]["seed"])
            d["variant"] = variant
            d["run"] = r
            out.append(d)
        return pd.concat(out) if out else pd.DataFrame()

    d = pd.concat([load(a.ref, "sans_ligue"), load(a.league, "avec_ligue")])
    per_seed = (d.groupby(["variant", "seed", "attacker_key"])
                .agg(defense_success=("defense_success", "mean"),
                     seen_in_training=("seen_in_training", "max"))
                .reset_index())
    order = ["coevolved", "phase1", "phase2", "greedy", "random", "oracle", "stealthy", "other_seed"]
    keys = [k for k in order if k in set(per_seed.attacker_key)]
    rows = []
    for k in keys:
        g = per_seed[per_seed.attacker_key == k]
        x = g[g.variant == "sans_ligue"].set_index("seed").defense_success
        y = g[g.variant == "avec_ligue"].set_index("seed").defense_success
        seen_l = bool(g[g.variant == "avec_ligue"].seen_in_training.any())
        common = x.index.intersection(y.index)
        r = dict(attacker_key=k, statut_avec_ligue="vu" if seen_l else "inconnu", n_seeds=len(common),
                 dsr_sans_ligue=x.mean(), ci95_sans_ligue=ci95(x),
                 dsr_avec_ligue=y.mean(), ci95_avec_ligue=ci95(y))
        if len(common) >= 2:
            diff = y.loc[common] - x.loc[common]
            r.update(diff_moy=diff.mean(), ci95_diff=ci95(diff))
            r["t"], r["p_t_apparie"] = (st.ttest_rel(y.loc[common], x.loc[common])
                                        if diff.std(ddof=1) > 0 else (np.nan, np.nan))
        rows.append(r)
    t = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out / "league_per_seed.csv", index=False)
    t.to_csv(out / "league_comparison.csv", index=False)
    print(t.round(3).to_string(index=False))
    print(f"\n-> {out}/league_comparison.csv, {out}/league_per_seed.csv")
    return t


def _phase3_variant(a, name, overrides, seed):
    rd = Path(a.out) / name / f"s{seed}"
    if (rd / "models" / "defender_phase3.zip").exists():
        return rd
    cmd = [sys.executable, str(ROOT / "train.py"), "--scenario", a.scenario, "--phases", "3",
           "--backend", "sim", "--seed", str(seed), "--run-dir", str(rd), "-v", "0",
           "--init-attacker", a.init_attacker] + sum([["--set", o] for o in overrides], [])
    if a.episodes3:
        cmd += ["--set", f"training.episodes_phase3={a.episodes3}"]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL)
    return rd


def _variants(a, variants):
    """Chaque variante est entraînée sur plusieurs graines (--seeds) : moyenne ± IC95 %
    entre graines + test t apparié contre la variante de référence (1re de la liste)."""
    from scipy import stats as st
    Path(a.out).mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in str(a.seeds).split(",")]
    jobs = [(n, o, s) for n, o in variants.items() for s in seeds]
    with ThreadPoolExecutor(a.jobs) as ex:
        rds = list(ex.map(lambda j: (j[0], j[2], _phase3_variant(a, *j)), jobs))
    rows = []
    for name, seed, rd in rds:
        s = steady(rd, 3, a.window)
        s.update(variant=name, seed=seed)
        rows.append(s)
    d = pd.DataFrame(rows)
    d.to_csv(Path(a.out) / "per_seed.csv", index=False)
    ref = list(variants)[0]
    keys = ["ttc", "defense_success", "atk_return", "def_return", "honeypot_captures",
            "mtd_invalidations", "resources_mean"]
    out = []
    for name in variants:
        g = d[d.variant == name].set_index("seed")
        r = {"variant": name, "n_seeds": len(g)}
        for k in keys:
            r[k] = g[k].mean()
            r[k + "_ci95"] = ci95(g[k])
        if name != ref and len(g) >= 2:
            gr = d[d.variant == ref].set_index("seed")
            common = g.index.intersection(gr.index)
            if len(common) >= 2:
                r["p_vs_ref_dsr"] = st.ttest_rel(g.loc[common, "defense_success"],
                                                 gr.loc[common, "defense_success"]).pvalue
        out.append(r)
    t = pd.DataFrame(out).set_index("variant")
    print(t.round(3).to_string())
    t.to_csv(Path(a.out) / "summary.csv")
    return t


def cmd_ablation(a):
    a.out = a.out or f"runs/ablation_{a.scenario}"
    _variants(a, {"honeypot+mtd": ["defense.levers=[honeypot,mtd]"],
                  "honeypot_seul": ["defense.levers=[honeypot]"],
                  "mtd_seul": ["defense.levers=[mtd]"],
                  "sans_reflexe_seuils": ["thresholds.mode=none"],
                  "seuils_en_masque": ["thresholds.mode=mask"]})
    # réflexe seul (aucune politique apprise), évalué contre le même attaquant
    cfg = load_config(a.scenario)
    d = evaluate(cfg, PPOAttacker(_load_policy(a.init_attacker)), make_defender("rule_adaptive", cfg), 300)
    print(f"\nréflexe seul (Algorithme 1 sans PPO) vs attaquant initial : DSR {d.defense_success.mean():.3f}, "
          f"TTC {d.ttc.mean():.1f}")


def cmd_sensitivity(a):
    a.out = a.out or f"runs/sensitivity_{a.scenario}"
    v = {"reference": []}
    for c in (0.05, 0.4, 1.0):
        v[f"cost_{c}"] = [f"rewards.def_action_cost={c}"]
    for b in (-10, -40):
        v[f"breach_{b}"] = [f"rewards.def_breach_penalty={b}"]
    for dl in (0.5, 2.0):
        v[f"delta_{dl}"] = [f"rewards.delta={dl}"]
    for al in (25, 100):
        v[f"alpha_{al}"] = [f"rewards.alpha={al}"]
    v["tau_0.5_1.0"] = ["thresholds.tau_alert=0.5", "thresholds.tau_crit=1.0"]
    v["tau_0.4_0.8"] = ["thresholds.tau_alert=0.4", "thresholds.tau_crit=0.8"]
    _variants(a, v)


def cmd_ids(a):
    run = Path(a.run)
    base = _run_cfg(run)
    dpol = _load_policy(run / "models" / "defender_phase3")
    apol = _load_policy(run / "models" / "attacker_phase3")
    rows = []
    for fp in (0.0, 0.02, 0.05, 0.10, 0.20):
        for fn in (1.0, 0.75, 0.5):
            cfg = json.loads(json.dumps(base))
            cfg["detection"]["false_positive_rate"] = fp
            cfg["detection"]["false_negative_scale"] = fn
            d = evaluate(cfg, PPOAttacker(apol), PPODefender(dpol), a.episodes)
            r = dict(false_positive_rate=fp, detection_scale=fn)
            r.update(fmt(d))
            r["false_positives"] = d.false_positives.mean()
            rows.append(r)
            print(f"FP/pas={fp:.2f}  détection×{fn:.2f}  DSR {r['defense_success']:.2f}  TTC {r['ttc']:.1f}  "
                  f"res {r['resources_mean']:.3f}", flush=True)
    out = Path(a.out or run / "eval")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "ids_robustness.csv", index=False)


def cmd_scaling(a):
    import torch as th
    from sb3_contrib import MaskablePPO
    from sdn_edge.envs import AttackerEnv, DefenderEnv
    rows = []
    for (ns, ne, na, ni) in [(4, 4, 4, 20), (6, 8, 8, 50), (10, 16, 16, 120), (16, 32, 32, 240)]:
        cfg = load_config(a.scenario, [f"network.num_switches={ns}", f"network.num_edge_servers={ne}",
                                       f"network.num_access_points={na}", f"network.num_iot_nodes={ni}"])
        g = DeceptionGame(cfg, make_backend(cfg), seed=0)
        dm = MaskablePPO("MlpPolicy", DefenderEnv(g), n_steps=256, device="cpu")
        t0 = time.perf_counter()
        n = 0
        att = make_attacker("oracle", 0)
        while n < 300:
            g.reset()
            while not g.done and n < 300:
                g.attacker_act(att.act(g))
                a_def, _ = dm.policy.predict(g.def_obs(), action_masks=g.def_mask())
                g.defender_act([int(a_def)])
                g.reflex_step()
                n += 1
                g.end_step()
        dt = (time.perf_counter() - t0) / n * 1000
        t0 = time.perf_counter()
        for _ in range(200):
            dm.policy.predict(g.def_obs(), action_masks=g.def_mask())
        inf = (time.perf_counter() - t0) / 200 * 1000
        rows.append(dict(total_nodes=g.spec.total_nodes, N_targets=g.N, datapaths=g.Ndp,
                         atk_actions=g.n_atk_actions, def_actions=g.n_def_actions,
                         atk_obs=g.atk_obs_dim, def_obs=g.def_obs_dim,
                         defender_inference_ms=round(inf, 3), step_ms=round(dt, 3),
                         flowmods_per_mtd=4 * g.Ndp, rules_installed=2 * g.N * g.Ndp))
        print(rows[-1], flush=True)
    out = Path(a.out or "results")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"scaling_{a.scenario}.csv", index=False)


def cmd_latency(a):
    """Latence de reconfiguration réelle : contrôleur (jusqu'aux BarrierReply) et bout en bout."""
    cfg = load_config(a.scenario, ["backend.kind=ryu"])
    be = make_backend(cfg)
    g = DeceptionGame(cfg, be, seed=0)
    be.check(g)
    rows = []
    rng = np.random.default_rng(0)
    for k in range(a.n):
        node = int(rng.integers(0, g.N))
        old = g.vips[node]
        g.version[node] += 1
        from sdn_edge.topology import vip_for
        g.vips[node] = vip_for(node, int(rng.integers(0, 250)))
        r = be.mtd(g, node, old, g.vips[node])
        rows.append(dict(action="mtd", **r))
        e = int(rng.choice(g.spec.edge_ids()))
        r = be.honeypot(g, e, 20)
        rows.append(dict(action="honeypot", **r))
    d = pd.DataFrame(rows)
    print(d.groupby("action")[["controller_ms", "e2e_ms"]].describe(percentiles=[.5, .95]).round(2).T)
    out = Path(a.out or "results")
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "reconfig_latency_real.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("seeds"); p.add_argument("--scenario", default="iot"); p.add_argument("--n", type=int, default=10)
    p.add_argument("--start", type=int, default=0); p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--backend", default="sim"); p.add_argument("--set", action="append", default=[]); p.add_argument("--out")
    p = sp.add_parser("stats"); p.add_argument("runs", nargs="+"); p.add_argument("--window", type=int, default=200); p.add_argument("--out")
    p = sp.add_parser("holdout"); p.add_argument("run"); p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--backend", default="sim"); p.add_argument("--single-agent", default=None,
                                                               help="defender_phase3.zip d'un run mode=defender_only"); p.add_argument("--out")
    p.add_argument("--extra-attackers", default=None,
                   help="attacker_phase3.zip d'AUTRES graines (séparés par des virgules) : attaquants inconnus")
    p.add_argument("--defenders", default=None,
                   help="sous-ensemble de défenseurs : ppo,static,rule_adaptive,rhm,none,omniscient,single_agent")
    p = sp.add_parser("league_compare"); p.add_argument("--ref", nargs="+", required=True, help="runs sans ligue (glob)")
    p.add_argument("--league", nargs="+", required=True, help="runs avec ligue (glob)")
    p.add_argument("--eval-dir", default="eval", help="sous-dossier contenant holdout.csv"); p.add_argument("--out", required=True)
    for name in ("ablation", "sensitivity"):
        p = sp.add_parser(name); p.add_argument("--scenario", default="iot")
        p.add_argument("--init-attacker", required=True, help="attacker_phase2.zip d'un run de référence")
        p.add_argument("--seeds", default="0,1,2", help="graines séparées par des virgules (>= 3 recommandé)")
        p.add_argument("--jobs", type=int, default=2)
        p.add_argument("--episodes3", type=int, default=None); p.add_argument("--window", type=int, default=200); p.add_argument("--out")
    p = sp.add_parser("ids"); p.add_argument("run"); p.add_argument("--episodes", type=int, default=300); p.add_argument("--out")
    p = sp.add_parser("scaling"); p.add_argument("--scenario", default="iot"); p.add_argument("--out")
    p = sp.add_parser("latency"); p.add_argument("--scenario", default="iot"); p.add_argument("--n", type=int, default=100); p.add_argument("--out")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
