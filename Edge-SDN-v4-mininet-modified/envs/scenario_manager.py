"""Gestionnaire des scénarios d'attaque (IoT vs Edge)."""
from __future__ import annotations
import yaml
from pathlib import Path


class ScenarioManager:
    def __init__(self, scenario_path: str | Path):
        with open(scenario_path, "r") as f:
            self.cfg = yaml.safe_load(f)
        self.name = self.cfg["scenario"]["name"]
        self.target_layer = self.cfg["scenario"]["target_layer"]   # "iot" | "edge"
        self.max_steps = self.cfg["scenario"]["max_steps"]

    def __repr__(self) -> str:
        return f"<Scenario {self.name} target={self.target_layer}>"
