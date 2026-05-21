#!/usr/bin/env python3
"""
main.py — Orchestrateur d'UN seul scénario à la fois.

Pour lancer les DEUX scénarios d'un coup, utilisez plutôt :
    python run_both_scenarios.py

Usage :
    python main.py --scenario iot    # Scénario 1 (IoT), résultats → data/results/scenario1/
    python main.py --scenario edge   # Scénario 2 (Edge), résultats → data/results/scenario2/
    python main.py --scenario iot --quick
    python main.py --scenario edge --plot-only
    python main.py --scenario iot --phase 3
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import yaml

from training.train_attacker_only import run_phase1
from training.train_defender_only import run_phase2
from training.train_self_play import run_phase3
from evaluation.metrics import summarize_all
from evaluation.plot_results import generate_scenario_plots

SCN_MAP = {
    "iot":  ("scenario1", "configs/scenario1_iot.yaml",
             "Scénario 1 — Attaque IoT"),
    "edge": ("scenario2", "configs/scenario2_edge.yaml",
             "Scénario 2 — Attaque Edge"),
}


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline d'entraînement pour UN scénario.")
    parser.add_argument("--scenario", choices=["iot", "edge"], default="iot",
                        help="Scénario à traiter (iot | edge)")
    parser.add_argument("--quick", action="store_true",
                        help="Mode rapide (peu de steps, pour test).")
    parser.add_argument("--plot-only", action="store_true",
                        help="Régénérer uniquement les figures.")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], default=None,
                        help="Exécuter uniquement la phase N.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", default=None,
                        help="Répertoire de résultats (défaut: data/results/scenarioN/)")
    args = parser.parse_args()

    scn_name, scenario_cfg, scn_label = SCN_MAP[args.scenario]
    results_dir = Path(args.results_dir or f"data/results/{scn_name}")
    models_dir  = Path(f"data/models/{scn_name}")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    hp_path = "training/hyperparams.yaml"
    with open(hp_path, "r") as f:
        hp = yaml.safe_load(f)
    episodes_per_phase = int(hp["training"].get("episodes_per_phase", 1000))

    if args.quick:
        steps = {1: 8_000, 2: 8_000, 3: 16_000}
        eval_eps = 200
        max_eps = min(episodes_per_phase, 200)
    else:
        steps = {
            1: hp["training"]["phase1_steps"],
            2: hp["training"]["phase2_steps"],
            3: hp["training"]["phase3_steps"],
        }
        eval_eps = int(hp["training"].get("eval_episodes", 1000))
        max_eps = episodes_per_phase

    csv_paths = {
        "phase1_no_defense":      str(results_dir / "phase1_metrics.csv"),
        "phase2_static_defense":  str(results_dir / "phase2_metrics.csv"),
        "phase3_dynamic_defense": str(results_dir / "phase3_metrics.csv"),
    }

    print("=" * 72)
    print(f"  {scn_label}")
    print("=" * 72)

    if not args.plot_only:
        if args.phase in (None, 1):
            t0 = time.time()
            run_phase1(scenario_cfg=scenario_cfg, net_cfg="configs/network_params.yaml",
                       hp_path=hp_path, total_timesteps=steps[1],
                       out_csv=csv_paths["phase1_no_defense"],
                       model_out=str(models_dir / "phase1_attacker"),
                       max_episodes=max_eps, seed=args.seed)
            print(f"[main] Phase 1 — {int(time.time() - t0)}s\n")

        if args.phase in (None, 2):
            t0 = time.time()
            run_phase2(scenario_cfg=scenario_cfg, net_cfg="configs/network_params.yaml",
                       hp_path=hp_path, total_timesteps=steps[2],
                       out_csv=csv_paths["phase2_static_defense"],
                       model_out=str(models_dir / "phase2_attacker"),
                       max_episodes=max_eps, seed=args.seed)
            print(f"[main] Phase 2 — {int(time.time() - t0)}s\n")

        if args.phase in (None, 3):
            t0 = time.time()
            run_phase3(scenario_cfg=scenario_cfg, net_cfg="configs/network_params.yaml",
                       hp_path=hp_path, total_timesteps=steps[3],
                       out_csv=csv_paths["phase3_dynamic_defense"],
                       model_prefix=str(models_dir / "phase3"),
                       eval_episodes=eval_eps, max_episodes=max_eps,
                       seed=args.seed)
            print(f"[main] Phase 3 — {int(time.time() - t0)}s\n")

    # Résumé
    summary = summarize_all(csv_paths)
    if not summary.empty:
        summary.to_csv(results_dir / "summary_table.csv", index=False)
        print(f"\n[Résumé {scn_name}]\n{summary.to_string(index=False)}\n")

    # Graphes
    generate_scenario_plots(
        phase_csvs=csv_paths,
        out_dir=str(results_dir),
        scenario_name=scn_name,
        summary=summary if not summary.empty else None,
    )

    print(f"\n[main] Terminé. Résultats → {results_dir}/")


if __name__ == "__main__":
    main()
