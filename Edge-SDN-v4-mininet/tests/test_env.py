"""Tests : sanity checks de l'environnement Gymnasium."""
import numpy as np
import pytest

from envs.edge_network_env import (
    EdgeNetworkEnv, DEFENSE_NONE, DEFENSE_STATIC, DEFENSE_DYNAMIC
)


CFG_NET = "configs/network_params.yaml"
CFG_SCN = "configs/scenario1_iot.yaml"


def test_env_attacker_creation():
    env = EdgeNetworkEnv(controlled="attacker",
                         net_cfg_path=CFG_NET, scenario_cfg_path=CFG_SCN,
                         defense_mode=DEFENSE_NONE, seed=0)
    obs, info = env.reset()
    assert obs.shape == env.observation_space.shape
    assert env.action_space.n == env.atk_action_n


def test_env_defender_creation():
    env = EdgeNetworkEnv(controlled="defender",
                         net_cfg_path=CFG_NET, scenario_cfg_path=CFG_SCN,
                         defense_mode=DEFENSE_DYNAMIC, seed=0)
    obs, info = env.reset()
    assert obs.shape == env.observation_space.shape
    assert env.action_space.n == env.def_action_n


def test_step_atk_no_defense():
    env = EdgeNetworkEnv(controlled="attacker",
                         net_cfg_path=CFG_NET, scenario_cfg_path=CFG_SCN,
                         defense_mode=DEFENSE_NONE, seed=42)
    env.reset(seed=42)
    for _ in range(50):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(int(a))
        assert obs.shape == env.observation_space.shape
        assert isinstance(r, float)
        if term or trunc:
            env.reset(seed=42)


def test_step_atk_static_defense():
    env = EdgeNetworkEnv(controlled="attacker",
                         net_cfg_path=CFG_NET, scenario_cfg_path=CFG_SCN,
                         defense_mode=DEFENSE_STATIC, seed=42)
    env.reset(seed=42)
    # honeypots déployés
    n_hp = (env.deception.honeypots_active_iot.sum()
            + env.deception.honeypots_active_edge.sum())
    assert n_hp > 0
    for _ in range(20):
        a = env.action_space.sample()
        env.step(int(a))


def test_metrics_tracked():
    env = EdgeNetworkEnv(controlled="attacker",
                         net_cfg_path=CFG_NET, scenario_cfg_path=CFG_SCN,
                         defense_mode=DEFENSE_DYNAMIC, seed=42)
    env.reset(seed=42)
    info = {}
    for _ in range(30):
        _, _, term, trunc, info = env.step(int(env.action_space.sample()))
        if term or trunc:
            break
    m = info["metrics"]
    for k in ("ttc", "compromised", "honeypot_hits", "deception_rate",
              "attacker_steps", "scan_count", "exploit_count"):
        assert k in m
