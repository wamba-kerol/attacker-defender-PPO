#!/usr/bin/env python3
"""
run_both_scenarios.py — Orchestrateur principal du projet Edge-SDN.

Lance l'entraînement complet des DEUX scénarios séparément, chacun
avec ses 3 phases, ses métriques et ses graphes dédiés.

Structure de sortie :
  data/results/scenario1/
      phase1_metrics.csv, phase2_metrics.csv, phase3_metrics.csv
      summary_table.csv
      fig_01_ttc_evolution.png ... fig_10_ttc_boxplot.png

  data/results/scenario2/
      (mêmes fichiers pour le scénario Edge)

  data/results/comparison/
      fig_cmp_01_ttc.png ... fig_cmp_04_radar.png

  data/models/scenario1/   — modèles PPO sauvegardés scénario 1
  data/models/scenario2/   — modèles PPO sauvegardés scénario 2

Usage :
    # Entraînement complet (2 scénarios × 3 phases)
    python run_both_scenarios.py

    # Rapide — moins de steps (pour tester)
    python run_both_scenarios.py --quick

    # Un seul scénario
    python run_both_scenarios.py --only iot
    python run_both_scenarios.py --only edge

    # Régénérer uniquement les figures (sans ré-entraîner)
    python run_both_scenarios.py --plot-only

    # Une seule phase d'un scénario
    python run_both_scenarios.py --only iot --phase 3

Lancement Ryu (dans un terminal séparé) :
    source ryu-env/bin/activate
    ryu-manager ryu.app.simple_switch_13
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
import yaml

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
CFG_NET  = str(ROOT / "configs" / "network_params.yaml")
CFG_SCN1 = str(ROOT / "configs" / "scenario1_iot.yaml")
CFG_SCN2 = str(ROOT / "configs" / "scenario2_edge.yaml")
HP_PATH  = str(ROOT / "training" / "hyperparams.yaml")

SCENARIOS = {
    "iot":  ("scenario1", CFG_SCN1),
    "edge": ("scenario2", CFG_SCN2),
}

SCN_LABELS = {
    "scenario1": "Scénario 1 — Attaque IoT",
    "scenario2": "Scénario 2 — Attaque Edge",
}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _banner(msg: str, char: str = "═") -> None:
    line = char * 72
    print(f"\n{line}\n  {msg}\n{line}")


def _elapsed(t0: float) -> str:
    s = int(time.time() - t0)
    return f"{s // 60}m {s % 60}s"


def _csv_paths(results_dir: Path) -> dict:
    return {
        "phase1_no_defense":      str(results_dir / "phase1_metrics.csv"),
        "phase2_static_defense":  str(results_dir / "phase2_metrics.csv"),
        "phase3_dynamic_defense": str(results_dir / "phase3_metrics.csv"),
    }


def _model_prefix(models_dir: Path, phase: str) -> str:
    return str(models_dir / f"phase{phase}_attacker")


# ═══════════════════════════════════════════════════════════════════════════════
#  PIPELINE D'UN SCÉNARIO
# ═══════════════════════════════════════════════════════════════════════════════

def run_scenario(
    scn_key: str,          # "iot" ou "edge"
    scn_name: str,         # "scenario1" ou "scenario2"
    scenario_cfg: str,
    hp: dict,
    steps: dict,
    eval_eps: int,
    max_eps: int,
    seed: int,
    phase_filter: int | None,
    results_dir: Path,
    models_dir: Path,
    logs_dir: Path,
) -> dict:
    """
    Exécute les 3 phases d'entraînement pour un scénario et génère les
    graphes dans results_dir. Retourne le dict des chemins CSV.
    """
    from training.train_attacker_only import run_phase1
    from training.train_defender_only import run_phase2
    from training.train_self_play     import run_phase3

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = _csv_paths(results_dir)

    _banner(f"{SCN_LABELS[scn_name]} — début entraînement")

    # ── Phase 1 : attaquant sans défense ─────────────────────────────────────
    if phase_filter in (None, 1):
        _banner(f"[{scn_name}] PHASE 1 : Attaquant PPO vs AUCUNE défense", "-")
        t0 = time.time()
        run_phase1(
            scenario_cfg=scenario_cfg,
            net_cfg=CFG_NET,
            hp_path=HP_PATH,
            total_timesteps=steps[1],
            out_csv=csv_paths["phase1_no_defense"],
            model_out=_model_prefix(models_dir, "1"),
            max_episodes=max_eps,
            seed=seed,
        )
        print(f"  ✓ Phase 1 terminée en {_elapsed(t0)}\n")

    # ── Phase 2 : attaquant vs défense statique ───────────────────────────────
    if phase_filter in (None, 2):
        _banner(f"[{scn_name}] PHASE 2 : Attaquant PPO vs défense STATIQUE", "-")
        t0 = time.time()
        run_phase2(
            scenario_cfg=scenario_cfg,
            net_cfg=CFG_NET,
            hp_path=HP_PATH,
            total_timesteps=steps[2],
            out_csv=csv_paths["phase2_static_defense"],
            model_out=_model_prefix(models_dir, "2"),
            max_episodes=max_eps,
            seed=seed,
        )
        print(f"  ✓ Phase 2 terminée en {_elapsed(t0)}\n")

    # ── Phase 3 : self-play PPO attaquant ↔ PPO défenseur ────────────────────
    if phase_filter in (None, 3):
        _banner(f"[{scn_name}] PHASE 3 : Self-play PPO attaquant ↔ PPO défenseur", "-")
        t0 = time.time()
        run_phase3(
            scenario_cfg=scenario_cfg,
            net_cfg=CFG_NET,
            hp_path=HP_PATH,
            total_timesteps=steps[3],
            out_csv=csv_paths["phase3_dynamic_defense"],
            model_prefix=str(models_dir / "phase3"),
            eval_episodes=eval_eps,
            max_episodes=max_eps,
            seed=seed,
        )
        print(f"  ✓ Phase 3 terminée en {_elapsed(t0)}\n")

    return csv_paths


def generate_plots_for_scenario(scn_name: str, csv_paths: dict,
                                 results_dir: Path) -> None:
    """Génère les 10 figures du scénario et le résumé CSV."""
    from evaluation.metrics import summarize_all
    from evaluation.plot_results import generate_scenario_plots

    # Résumé tableau
    summary = summarize_all(csv_paths)
    if not summary.empty:
        out_summary = results_dir / "summary_table.csv"
        summary.to_csv(out_summary, index=False)
        print(f"\n[Résumé {scn_name}]\n{summary.to_string(index=False)}")

    # Graphes
    generate_scenario_plots(
        phase_csvs=csv_paths,
        out_dir=str(results_dir),
        scenario_name=scn_name,
        summary=summary if not summary.empty else None,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline complet — Scénario 1 (IoT) et Scénario 2 (Edge).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--only", choices=["iot", "edge"], default=None,
        help="Entraîner un seul scénario (défaut : les deux).",
    )
    parser.add_argument(
        "--phase", type=int, choices=[1, 2, 3], default=None,
        help="Exécuter uniquement la phase N des scénarios sélectionnés.",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Mode rapide (étapes réduites, pour tests).",
    )
    parser.add_argument(
        "--plot-only", action="store_true",
        help="Régénérer uniquement les figures (pas d'entraînement).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--results-root", default="data/results",
        help="Dossier racine pour les résultats.",
    )
    args = parser.parse_args()

    # ── Hyperparamètres ───────────────────────────────────────────────────────
    with open(HP_PATH, "r") as f:
        hp = yaml.safe_load(f)
    episodes_per_phase = int(hp["training"].get("episodes_per_phase", 1000))

    if args.quick:
        steps = {1: 8_000, 2: 8_000, 3: 16_000}
        eval_eps = 60
        max_eps = min(episodes_per_phase, 200)
    else:
        steps = {
            1: hp["training"]["phase1_steps"],
            2: hp["training"]["phase2_steps"],
            3: hp["training"]["phase3_steps"],
        }
        eval_eps = int(hp["training"].get("eval_episodes", 1000))
        max_eps = episodes_per_phase

    results_root = Path(args.results_root)

    # Scénarios à traiter
    scenarios_to_run = (
        [("iot", *SCENARIOS["iot"]), ("edge", *SCENARIOS["edge"])]
        if args.only is None
        else [(args.only, *SCENARIOS[args.only])]
    )

    all_csv = {}   # {"scenario1": {phase: csv}, "scenario2": {...}}

    # ═══════════════════════════════════════════════════════════════════════════
    #  Boucle sur les scénarios
    # ═══════════════════════════════════════════════════════════════════════════
    t_global = time.time()

    for scn_key, scn_name, scenario_cfg in scenarios_to_run:
        results_dir = results_root / scn_name
        models_dir  = Path("data/models") / scn_name
        logs_dir    = Path("data/logs")   / scn_name

        if not args.plot_only:
            csv_paths = run_scenario(
                scn_key=scn_key,
                scn_name=scn_name,
                scenario_cfg=scenario_cfg,
                hp=hp,
                steps=steps,
                eval_eps=eval_eps,
                max_eps=max_eps,
                seed=args.seed,
                phase_filter=args.phase,
                results_dir=results_dir,
                models_dir=models_dir,
                logs_dir=logs_dir,
            )
        else:
            # En mode --plot-only, on récupère les chemins sans entraîner
            csv_paths = _csv_paths(results_dir)

        all_csv[scn_name] = csv_paths

        # Génération des figures du scénario
        generate_plots_for_scenario(scn_name, csv_paths, results_dir)

    # ═══════════════════════════════════════════════════════════════════════════
    #  Comparaison inter-scénarios (si les deux ont été traités)
    # ═══════════════════════════════════════════════════════════════════════════
    if len(all_csv) == 2:
        from evaluation.plot_results import generate_comparison_plots
        comparison_dir = results_root / "comparison"
        _banner("Génération des figures de COMPARAISON inter-scénarios", "─")
        generate_comparison_plots(all_csv, str(comparison_dir))

    _banner(f"PIPELINE TERMINÉ en {_elapsed(t_global)}", "═")
    print(f"\nRésultats disponibles dans : {results_root}/")
    print("  scenario1/  → figures et métriques scénario IoT")
    print("  scenario2/  → figures et métriques scénario Edge")
    if len(all_csv) == 2:
        print("  comparison/ → figures de comparaison inter-scénarios")
    print()


if __name__ == "__main__":
    main()
