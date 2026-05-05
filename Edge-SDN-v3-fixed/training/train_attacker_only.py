"""
Phase 1 : entraîner l'attaquant PPO seul, sans aucune défense active.
Permet d'établir une baseline de la performance offensive maximale.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml

from stable_baselines3.common.vec_env import DummyVecEnv

from envs.edge_network_env import EdgeNetworkEnv, DEFENSE_NONE
from agents.attacker_agent import build_attacker_ppo
from training.callbacks import EpisodeMetricsCallback


def run_phase1(scenario_cfg: str = "configs/scenario1_iot.yaml",
               net_cfg: str = "configs/network_params.yaml",
               hp_path: str = "training/hyperparams.yaml",
               total_timesteps: int = 150_000,
               out_csv: str = "data/results/phase1_metrics.csv",
               model_out: str = "data/models/phase1_attacker",
               seed: int = 42):
    print("=" * 70)
    print("PHASE 1 : Attaquant PPO vs PAS de défense active")
    print("=" * 70)

    with open(hp_path, "r") as f:
        hp = yaml.safe_load(f)

    env = EdgeNetworkEnv(controlled="attacker",
                         net_cfg_path=net_cfg,
                         scenario_cfg_path=scenario_cfg,
                         defense_mode=DEFENSE_NONE,
                         seed=seed)
    vec = DummyVecEnv([lambda: env])
    model = build_attacker_ppo(vec, hp["attacker"],
                               log_dir="data/logs/phase1",
                               seed=seed, verbose=0)

    cb = EpisodeMetricsCallback(out_csv, phase_label="phase1_no_defense")
    model.learn(total_timesteps=total_timesteps, callback=cb, progress_bar=False)
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_out)
    print(f"[Phase 1] modèle sauvegardé: {model_out}.zip")
    print(f"[Phase 1] métriques par épisode: {out_csv}")
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="configs/scenario1_iot.yaml")
    p.add_argument("--net-cfg", default="configs/network_params.yaml")
    p.add_argument("--hp", default="training/hyperparams.yaml")
    p.add_argument("--steps", type=int, default=150_000)
    p.add_argument("--out-csv", default="data/results/phase1_metrics.csv")
    p.add_argument("--out-model", default="data/models/phase1_attacker")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_phase1(scenario_cfg=args.scenario, net_cfg=args.net_cfg,
               hp_path=args.hp, total_timesteps=args.steps,
               out_csv=args.out_csv, model_out=args.out_model, seed=args.seed)
