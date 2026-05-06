"""Configuration centralisée des récompenses (cf. Section 5)."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class RewardTable:
    alpha: float = 50.0           # exfiltration réussie
    beta: float = 5.0             # nouvelle information
    delta: float = 1.0            # pénalité temporelle
    honeypot_cost: float = 0.5
    mtd_cost: float = 1.2
    observe_cost: float = 0.05
    deception_bonus: float = 8.0  # défenseur quand attaquant tombe dans leurre
    capture_bonus: float = 30.0   # défenseur quand attaquant piégé/MTD efficace
    leak_penalty: float = 50.0    # défenseur quand l'attaquant exfiltre

    @classmethod
    def from_dict(cls, d: dict) -> "RewardTable":
        r = d.get("rewards", {})
        c = d.get("defense_costs", {})
        return cls(
            alpha=r.get("alpha", 50.0),
            beta=r.get("beta", 5.0),
            delta=r.get("delta", 1.0),
            honeypot_cost=c.get("honeypot", 0.5),
            mtd_cost=c.get("mtd", 1.2),
            observe_cost=c.get("observe", 0.05),
        )
