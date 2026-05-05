"""Construction de l'agent attaquant PPO."""
from __future__ import annotations
from typing import Optional
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv


_ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
}


def build_attacker_ppo(env: VecEnv, hp: dict, log_dir: str = "data/logs/attacker",
                       seed: int = 42, verbose: int = 0) -> PPO:
    pk = hp.get("policy_kwargs", {})
    policy_kwargs = dict(
        net_arch=pk.get("net_arch", [128, 128]),
        activation_fn=_ACTIVATIONS.get(pk.get("activation", "tanh"), nn.Tanh),
    )
    return PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=hp.get("learning_rate", 3e-4),
        n_steps=hp.get("n_steps", 2048),
        batch_size=hp.get("batch_size", 256),
        n_epochs=hp.get("n_epochs", 10),
        gamma=hp.get("gamma", 0.99),
        gae_lambda=hp.get("gae_lambda", 0.95),
        clip_range=hp.get("clip_range", 0.20),
        ent_coef=hp.get("ent_coef", 0.02),
        vf_coef=hp.get("vf_coef", 0.5),
        max_grad_norm=hp.get("max_grad_norm", 0.5),
        policy_kwargs=policy_kwargs,
        tensorboard_log=log_dir,
        verbose=verbose,
        seed=seed,
    )
