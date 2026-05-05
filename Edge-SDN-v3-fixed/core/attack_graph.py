"""
Graphe d'attaque simplifié : représente les chemins logiques que
l'attaquant peut emprunter (AP -> IoT -> Edge). Utilisé surtout pour
les diagrammes / l'analyse a posteriori.
"""
from __future__ import annotations
from typing import Dict, List, Tuple


class AttackGraph:
    def __init__(self, num_iot: int, num_edge: int, num_ap: int):
        self.nodes: Dict[str, dict] = {}
        for i in range(num_ap):
            self.nodes[f"ap_{i}"] = {"type": "ap", "id": i}
        for i in range(num_iot):
            self.nodes[f"iot_{i}"] = {"type": "iot", "id": i}
        for i in range(num_edge):
            self.nodes[f"edge_{i}"] = {"type": "edge", "id": i}
        self.edges: List[Tuple[str, str]] = []
        # AP <-> IoT (chaque IoT par un AP)
        for i in range(num_iot):
            self.edges.append((f"ap_{i % num_ap}", f"iot_{i}"))
        # IoT -> Edge (lien physique)
        for i in range(num_iot):
            self.edges.append((f"iot_{i}", f"edge_{i % num_edge}"))
        # AP <-> Edge (entrée directe scénario 2)
        for i in range(num_ap):
            self.edges.append((f"ap_{i}", f"edge_{i % num_edge}"))

    def neighbors_of(self, node: str) -> List[str]:
        out = []
        for u, v in self.edges:
            if u == node:
                out.append(v)
            elif v == node:
                out.append(u)
        return out
