"""
Wrapper trivial : réutilise EdgeNetworkEnv en mode 'defender' pour
entraîner le défenseur. Conservé séparément pour clarté de l'API.
"""
from __future__ import annotations
from .edge_network_env import EdgeNetworkEnv, DEFENSE_DYNAMIC


def make_defender_env(net_cfg_path: str = "configs/network_params.yaml",
                      scenario_cfg_path: str = "configs/scenario1_iot.yaml",
                      defense_mode: str = DEFENSE_DYNAMIC,
                      seed: int = 0) -> EdgeNetworkEnv:
    return EdgeNetworkEnv(
        controlled="defender",
        net_cfg_path=net_cfg_path,
        scenario_cfg_path=scenario_cfg_path,
        defense_mode=defense_mode,
        seed=seed,
    )
