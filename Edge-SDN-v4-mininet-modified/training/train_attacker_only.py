"""
Phase 1 : entraîner l'attaquant PPO seul, sans aucune défense active.
Permet d'établir une baseline de la performance offensive maximale.

Intégration Mininet/Ryu : un MininetBridge est créé et partagé avec
l'environnement. S'il est disponible, la topologie est lancée et les
actions sont synchronisées vers le réseau réel. Sinon, simulation pure.
Les résultats RL sont identiques dans les deux modes.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml

from stable_baselines3.common.vec_env import DummyVecEnv

from envs.edge_network_env import EdgeNetworkEnv, DEFENSE_NONE, ATK_VERBOSE_STEP
from envs.mininet_bridge import MininetBridge
from agents.attacker_agent import build_attacker_ppo
from training.callbacks import EpisodeMetricsCallback
from training.artifacts import reset_training_artifacts
from training.mlflow_utils import mlflow_run, log_params_from_config, is_mlflow_available


def run_phase1(scenario_cfg: str = "configs/scenario1_iot.yaml",
               net_cfg: str = "configs/network_params.yaml",
               hp_path: str = "training/hyperparams.yaml",
               total_timesteps: int = 150_000,
               out_csv: str = "data/results/phase1_metrics.csv",
               model_out: str = "data/models/phase1_attacker",
               max_episodes: int = 1000,
               seed: int = 42):
    print("=" * 70)
    print("PHASE 1 : Attaquant PPO vs PAS de défense active")
    print("=" * 70)

    with open(hp_path, "r") as f:
        hp = yaml.safe_load(f)

    reset_training_artifacts(
        csv_paths=[out_csv],
        log_dirs=["data/logs/phase1"],
    )

    # ── Charger config réseau pour dimensionner le bridge ──────────────
    with open(net_cfg, "r") as f:
        net_cfg_data = yaml.safe_load(f)
    n_iot  = net_cfg_data["network"]["num_iot_nodes"]
    n_edge = net_cfg_data["network"]["num_edge_servers"]

    # ── Créer et démarrer le bridge Mininet/Ryu ────────────────────────
    bridge = MininetBridge(num_iot=n_iot, num_edge=n_edge)
    bridge.start()   # no-op si Mininet/Ryu absents

    with open(scenario_cfg, "r") as f:
        scenario_cfg_data = yaml.safe_load(f)

    try:
        with mlflow_run(
            run_name=f"phase1-{Path(scenario_cfg).stem}",
            experiment_name="edge-sdn-ppo",
            tags={"phase": "phase1", "scenario": Path(scenario_cfg).stem, "mode": "attacker-only"},
        ) as _:
            if is_mlflow_available():
                log_params_from_config(net_cfg_data, scenario_cfg_data, hp, run_name=f"phase1-{Path(scenario_cfg).stem}")

            env = EdgeNetworkEnv(
                controlled="attacker",
                net_cfg_path=net_cfg,
                scenario_cfg_path=scenario_cfg,
                defense_mode=DEFENSE_NONE,
                seed=seed,
                mininet_bridge=bridge,
                atk_verbose=ATK_VERBOSE_STEP,
            )
            vec = DummyVecEnv([lambda: env])
            model = build_attacker_ppo(vec, hp["attacker"],
                                       log_dir="data/logs/phase1",
                                       seed=seed, verbose=0)

            cb = EpisodeMetricsCallback(
                out_csv,
                phase_label="phase1_no_defense",
                max_episodes=max_episodes,
            )
            model.learn(total_timesteps=total_timesteps, callback=cb,
                        progress_bar=False)
            Path(model_out).parent.mkdir(parents=True, exist_ok=True)
            model.save(model_out)
            if is_mlflow_available():
                import mlflow
                artifact_path = f"{model_out}.zip"
                if Path(artifact_path).exists():
                    mlflow.log_artifact(artifact_path)
            print(f"[Phase 1] modèle sauvegardé: {model_out}.zip")
            print(f"[Phase 1] métriques par épisode: {out_csv}")
            print(f"[Phase 1] {bridge}")
    finally:
        bridge.stop()

    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="configs/scenario1_iot.yaml")
    p.add_argument("--net-cfg", default="configs/network_params.yaml")
    p.add_argument("--hp", default="training/hyperparams.yaml")
    p.add_argument("--steps", type=int, default=150_000)
    p.add_argument("--out-csv", default="data/results/phase1_metrics.csv")
    p.add_argument("--out-model", default="data/models/phase1_attacker")
    p.add_argument("--max-episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_phase1(scenario_cfg=args.scenario, net_cfg=args.net_cfg,
               hp_path=args.hp, total_timesteps=args.steps,
               out_csv=args.out_csv, model_out=args.out_model,
               max_episodes=args.max_episodes, seed=args.seed)
