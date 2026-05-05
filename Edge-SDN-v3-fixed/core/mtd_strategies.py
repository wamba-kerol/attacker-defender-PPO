"""
Moving Target Defense : stratégies de mutation IP/port.
La mutation porte sur un nœud IoT ou un serveur Edge selon la cible
de l'alerte. Le contrôleur SDN garde une table interne pour préserver
la connectivité légitime.
"""
from __future__ import annotations
from typing import Tuple
import numpy as np


class MTDStrategy:
    """Politiques simples de choix du type de mutation (IP vs port)."""

    @staticmethod
    def choose_kind(alert_level: float, rng: np.random.Generator) -> str:
        """
        Heuristique : plus l'alerte est haute, plus on bascule sur la mutation IP
        (plus disruptive pour l'attaquant). Sous le seuil critique, on préfère
        la mutation port (plus légère).
        """
        if alert_level > 0.75:
            return "ip"
        if alert_level > 0.45:
            return rng.choice(["ip", "port"], p=[0.6, 0.4])
        return "port"

    @staticmethod
    def apply_iot(device, kind: str) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        old = (device.ip, device.port)
        device.mutate(kind=kind)
        new = (device.ip, device.port)
        return old, new

    @staticmethod
    def apply_edge(server, kind: str) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        old = (server.ip, server.port)
        server.mutate(kind=kind)
        new = (server.ip, server.port)
        return old, new
