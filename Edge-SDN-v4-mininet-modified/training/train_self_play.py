"""
Phase 3 : Self-play. Les deux agents (attaquant et défenseur) sont
des PPO qui co-évoluent. Utilise SelfPlayRunner avec pool d'adversaires
pour prévenir le policy cycling (Eq. 13 du rapport).

Intégration Mininet/Ryu : UN bridge partagé est créé ici et connecté
aux deux environnements (attaquant et défenseur). Toutes les actions
defender (honeypots, MTD) sont synchronisées vers Mininet/Ryu.
Les résultats RL sont identiques avec ou sans Mininet (le bridge
ne modifie pas les rewards, uniquement le réseau réel).
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import yaml
import numpy as np

from agents.self_play_runner import SelfPlayRunner
from envs.mininet_bridge import MininetBridge
from training.callbacks import EpisodeMetricsCallback
from training.artifacts import reset_training_artifacts
from training.mlflow_utils import mlflow_run, log_params_from_config, is_mlflow_available


def _eval_self_play(runner: SelfPlayRunner, csv_path: str,
                    n_episodes: int = 1000) -> None:
    """Évalue le couple (attaquant, défenseur) entraînés en self-play."""
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    env = runner.atk_env_raw
    from agents.self_play_runner import _PolicyWrapper
    env.set_opponent_policy(_PolicyWrapper(runner.def_model))

    metric_keys = EpisodeMetricsCallback.METRIC_KEYS
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "episode", "step", "atk_reward", "def_reward"] + metric_keys)

        for ep in range(1, n_episodes + 1):
            obs, _ = env.reset(seed=10_000 + ep)
            done = trunc = False
            cum_atk = 0.0
            cum_def = 0.0
            steps = 0
            info = {}
            while not (done or trunc):
                action, _ = runner.atk_model.predict(obs, deterministic=False)
                obs, r, done, trunc, info = env.step(int(action))
                cum_atk += info.get("atk_reward_step", 0.0)
                cum_def += info.get("def_reward_step", 0.0)
                steps += 1
            metrics = info.get("metrics", {})
            row = ["phase3_dynamic_defense", ep, steps, cum_atk, cum_def]
            for k in metric_keys:
                v = metrics.get(k, 0)
                row.append(int(v) if isinstance(v, (bool, np.bool_)) else v)
            w.writerow(row)
    print(f"[Phase 3] évaluation: {csv_path} ({n_episodes} épisodes)")


def run_phase3(scenario_cfg: str = "configs/scenario1_iot.yaml",
               net_cfg: str = "configs/network_params.yaml",
               hp_path: str = "training/hyperparams.yaml",
               total_timesteps: int = 200_000,
               out_csv: str = "data/results/phase3_metrics.csv",
               model_prefix: str = "phase3",
               eval_episodes: int = 1000,
               max_episodes: int = 1000,
               seed: int = 42):
    print("=" * 70)
    print("PHASE 3 : Self-play PPO attaquant <-> PPO défenseur (déception dynamique)")
    print("=" * 70)

    with open(hp_path, "r") as f:
        hp = yaml.safe_load(f)
    with open(net_cfg, "r") as f:
        net_cfg_data = yaml.safe_load(f)

    n_iot  = net_cfg_data["network"]["num_iot_nodes"]
    n_edge = net_cfg_data["network"]["num_edge_servers"]

    # ── Bridge Mininet/Ryu ─────────────────────────────────────────────
    # Un seul bridge pour les deux envs (attaquant + défenseur partagent
    # le même réseau réel).
    bridge = MininetBridge(num_iot=n_iot, num_edge=n_edge)
    bridge.start()

    train_csv = out_csv.replace(".csv", "_training.csv")
    reset_training_artifacts(
        csv_paths=[out_csv, train_csv],
        log_dirs=["data/logs/self_play"],
    )

    with open(scenario_cfg, "r") as f:
        scenario_cfg_data = yaml.safe_load(f)

    try:
        with mlflow_run(
            run_name=f"phase3-{Path(scenario_cfg).stem}",
            experiment_name="edge-sdn-ppo",
            tags={"phase": "phase3", "scenario": Path(scenario_cfg).stem, "mode": "self-play"},
        ) as _:
            if is_mlflow_available():
                log_params_from_config(net_cfg_data, scenario_cfg_data, hp, run_name=f"phase3-{Path(scenario_cfg).stem}")

            runner = SelfPlayRunner(
                net_cfg_path=net_cfg,
                scenario_cfg_path=scenario_cfg,
                hp_atk=hp["attacker"],
                hp_def=hp["defender"],
                pool_size=hp["self_play"]["adversary_pool_size"],
                swap_interval_steps=hp["self_play"]["pool_update_interval"],
                seed=seed,
            )

            # ── Connecter le bridge aux deux environnements ─────────────────
            runner.set_bridge(bridge)

            # ── Warm-start attaquant depuis phase 2 ────────────────────────
            import os
            _prefix_dir = str(Path(model_prefix).parent)
            _warm_path = os.path.join(_prefix_dir, "phase2_attacker")
            if not (Path(_warm_path).exists() or Path(_warm_path + ".zip").exists()):
                _warm_path = "data/models/phase2_attacker"
            runner.warm_start_attacker(_warm_path)

            # ── Callback métriques défenseur ──────────────────────────────
            cb_def = EpisodeMetricsCallback(train_csv,
                                            phase_label="phase3_dynamic_defense_training",
                                            max_episodes=max_episodes)

            runner.train(total_timesteps=total_timesteps,
                         defender_callback=cb_def)
            runner.save(prefix=model_prefix)
            if is_mlflow_available():
                import mlflow
                model_path = f"{model_prefix}_attacker.zip"
                if Path(model_path).exists():
                    mlflow.log_artifact(model_path)
            _eval_self_play(runner, csv_path=out_csv, n_episodes=eval_episodes)

            print(f"[Phase 3] {bridge}")
    finally:
        bridge.stop()

    return runner


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="configs/scenario1_iot.yaml")
    p.add_argument("--net-cfg", default="configs/network_params.yaml")
    p.add_argument("--hp", default="training/hyperparams.yaml")
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--out-csv", default="data/results/phase3_metrics.csv")
    p.add_argument("--model-prefix", default="phase3")
    p.add_argument("--eval-episodes", type=int, default=1000)
    p.add_argument("--max-episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_phase3(scenario_cfg=args.scenario, net_cfg=args.net_cfg,
               hp_path=args.hp, total_timesteps=args.steps,
               out_csv=args.out_csv, model_prefix=args.model_prefix,
               eval_episodes=args.eval_episodes,
               max_episodes=args.max_episodes, seed=args.seed)
