"""Wrapper pour utiliser un modèle PPO attaquant comme callable."""
from __future__ import annotations
from typing import Optional
import numpy as np
from stable_baselines3 import PPO


class AttackerPolicy:
    """Politique attaquante : dispose d'un modèle PPO entraîné."""

    def __init__(self, model: PPO, deterministic: bool = False):
        self.model = model
        self.deterministic = deterministic

    def __call__(self, obs: np.ndarray) -> int:
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(action)
