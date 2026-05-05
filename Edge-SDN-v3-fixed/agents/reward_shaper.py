"""
Reward shaping additionnel : permet d'ajouter des bonus/malus pour
guider l'exploration en début d'entraînement (curriculum). Optionnel.
"""
from __future__ import annotations


class RewardShaper:
    def __init__(self, decay: float = 0.999):
        self.scale = 1.0
        self.decay = decay

    def step(self) -> None:
        self.scale = max(0.05, self.scale * self.decay)

    def shape_attacker(self, base: float, info: dict) -> float:
        return base + self.scale * 0.0

    def shape_defender(self, base: float, info: dict) -> float:
        return base + self.scale * 0.0
