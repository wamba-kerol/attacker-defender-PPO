"""
Phase 2 : entraîner l'attaquant PPO contre une défense ACTIVE mais STATIQUE
(honeypots déployés au reset, pas de MTD adaptatif). Mesure la robustesse
de la déception "passive" face à un attaquant intelligent.

Intégration Mininet/Ryu : le bridge est partagé avec l'environnement.
Les honeypots statiques déployés au reset() sont synchronisés vers le
réseau réel (Flow-Mods). Résultats RL identiques avec ou sans Mininet.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml

from stable_baselines3.common.vec_env import DummyVecEnv

from envs.edge_network_env import EdgeNetworkEnv, DEFENSE_STATIC, ATK_VERBOSE_STEP
from envs.mininet_bridge import MininetBridge
from agents.attacker_agent import build_attacker_ppo
from training.callbacks import EpisodeMetricsCallback
from training.artifacts import reset_training_artifacts
from training.mlflow_utils import mlflow_run, log_params_from_config, is_mlflow_available


def run_phase2(scenario_cfg: str = "configs/scenario1_iot.yaml",
               net_cfg: str = "configs/network_params.yaml",
               hp_path: str = "training/hyperparams.yaml",
               total_timesteps: int = 150_000,
               out_csv: str = "data/results/phase2_metrics.csv",
               model_out: str = "data/models/phase2_attacker",
               max_episodes: int = 1000,
               seed: int = 42):
    print("=" * 70)
    print("PHASE 2 : Attaquant PPO vs défense STATIQUE (honeypots fixes)")
    print("=" * 70)

    with open(hp_path, "r") as f:
        hp = yaml.safe_load(f)

    reset_training_artifacts(
        csv_paths=[out_csv],
        log_dirs=["data/logs/phase2"],
    )

    with open(net_cfg, "r") as f:
        net_cfg_data = yaml.safe_load(f)
    n_iot  = net_cfg_data["network"]["num_iot_nodes"]
    n_edge = net_cfg_data["network"]["num_edge_servers"]

    # ── Bridge Mininet/Ryu (partagé avec l'env) ────────────────────────
    bridge = MininetBridge(num_iot=n_iot, num_edge=n_edge)
    bridge.start()

    with open(scenario_cfg, "r") as f:
        scenario_cfg_data = yaml.safe_load(f)

    try:
        with mlflow_run(
            run_name=f"phase2-{Path(scenario_cfg).stem}",
            experiment_name="edge-sdn-ppo",
            tags={"phase": "phase2", "scenario": Path(scenario_cfg).stem, "mode": "defender-static"},
        ) as _:
            if is_mlflow_available():
                log_params_from_config(net_cfg_data, scenario_cfg_data, hp, run_name=f"phase2-{Path(scenario_cfg).stem}")

            env = EdgeNetworkEnv(
                controlled="attacker",
                net_cfg_path=net_cfg,
                scenario_cfg_path=scenario_cfg,
                defense_mode=DEFENSE_STATIC,
                seed=seed,
                mininet_bridge=bridge,
                atk_verbose=ATK_VERBOSE_STEP,
            )
            vec = DummyVecEnv([lambda: env])
            model = build_attacker_ppo(vec, hp["attacker"],
                                       log_dir="data/logs/phase2",
                                       seed=seed, verbose=0)
            cb = EpisodeMetricsCallback(
                out_csv,
                phase_label="phase2_static_defense",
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
            print(f"[Phase 2] modèle sauvegardé: {model_out}.zip")
            print(f"[Phase 2] {bridge}")
    finally:
        bridge.stop()

    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="configs/scenario1_iot.yaml")
    p.add_argument("--net-cfg", default="configs/network_params.yaml")
    p.add_argument("--hp", default="training/hyperparams.yaml")
    p.add_argument("--steps", type=int, default=150_000)
    p.add_argument("--out-csv", default="data/results/phase2_metrics.csv")
    p.add_argument("--out-model", default="data/models/phase2_attacker")
    p.add_argument("--max-episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_phase2(scenario_cfg=args.scenario, net_cfg=args.net_cfg,
               hp_path=args.hp, total_timesteps=args.steps,
               out_csv=args.out_csv, model_out=args.out_model,
               max_episodes=args.max_episodes, seed=args.seed)
