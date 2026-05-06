"""
Politiques défenseur : politique statique (toujours observer ou règle fixe)
et politique adaptative à base de règles (Algorithm 1 du rapport).
"""
from __future__ import annotations
import numpy as np

from envs.edge_network_env import EdgeNetworkEnv


class StaticDefenderPolicy:
    """Politique statique : ne fait que observer (les leurres sont fixés au reset)."""
    def __init__(self, n_actions: int):
        self.n_actions = n_actions

    def __call__(self, obs: np.ndarray) -> int:
        return self.n_actions - 1   # observer


class AdaptiveRuleDefenderPolicy:
    """
    Implémentation simplifiée de l'Algorithm 1 (Adaptive Defense Deployment).
    Utilise les seuils tau_alert / tau_critical sur le niveau d'alerte.
    Cette politique est utile comme baseline ou pour bootstrap du PPO.
    """
    def __init__(self, env: EdgeNetworkEnv,
                 tau_alert: float = 0.4, tau_critical: float = 0.7):
        self.env = env
        self.tau_alert = tau_alert
        self.tau_critical = tau_critical

    def __call__(self, obs: np.ndarray) -> int:
        env = self.env
        # Trouver l'edge avec le plus haut niveau d'alerte
        alerts_e = env.sdn.alert_level
        alerts_i = env.sdn.alert_iot
        max_e = float(np.max(alerts_e))
        max_i = float(np.max(alerts_i))
        idx_e = int(np.argmax(alerts_e))
        idx_i = int(np.argmax(alerts_i))

        # Critique : MTD
        if max_e > self.tau_critical:
            return env.N + env.NE + env.N + idx_e   # mtd_edge
        if max_i > self.tau_critical:
            return env.N + env.NE + idx_i           # mtd_iot
        # Modéré : honeypot
        if max_e > self.tau_alert and not env.deception.honeypots_active_edge[idx_e]:
            return env.N + idx_e                    # honeypot_edge
        if max_i > self.tau_alert and not env.deception.honeypots_active_iot[idx_i]:
            return idx_i                            # honeypot_iot
        # Sinon : observer
        return env.def_action_n - 1
