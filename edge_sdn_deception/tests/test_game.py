"""Tests unitaires (sans réseau) : python3 -m pytest tests/test_game.py -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sdn_edge.backends import SimBackend  # noqa: E402
from sdn_edge.config import load_config  # noqa: E402
from sdn_edge.envs import AttackerEnv, DefenderEnv  # noqa: E402
from sdn_edge.game import DeceptionGame  # noqa: E402
from sdn_edge.policies import (StaticDefense, make_attacker, make_defender,  # noqa: E402
                               play_episode)


def game(scen="iot", ov=()):
    cfg = load_config(scen, list(ov))
    return DeceptionGame(cfg, SimBackend(cfg), seed=0), cfg


def test_sizes_match_article():
    g, _ = game()
    assert g.spec.total_nodes == 32
    assert g.n_atk_actions == 2 * 24 + 24 * 23 // 2 + 1 == 325      # Eq. (7)
    assert g.n_def_actions == 4 + 24 + 1                              # Eq. (10)


def test_observation_shapes_and_masks():
    g, _ = game()
    assert g.atk_obs().shape == (g.atk_obs_dim,)
    assert g.def_obs().shape == (g.def_obs_dim,)
    m = g.atk_mask()
    assert m[-1] and m[:g.N].all() and not m[g.N:2 * g.N].any()       # rien d'exploitable au départ


def test_mtd_invalidates_attacker_map():
    g, _ = game()
    g.oscan[0] = 1
    g.known[0] = g.version[0]
    g.defender_act([g.encode_def("mtd", 0)], enforce_mask=False)
    g.attacker_act(g.N + 0)                                            # exploit(0) sur adresse périmée
    assert g.stats.mtd_invalidations == 1 and g.oscan[0] == 0


def test_rewards_eq8_eq11():
    g, cfg = game()
    g.attacker_act(g.n_atk_actions - 1)                                # wait
    g.defender_act([g.encode_def("mtd", 3)], enforce_mask=False)
    ra, rd = g.end_step()
    assert ra == -cfg["rewards"]["delta"]
    assert abs(rd - (1.0 - cfg["rewards"]["def_action_cost"])) < 1e-9


def test_static_baseline_half_edges():
    g, cfg = game("edge")
    s = StaticDefense(cfg, 0)
    g.reset()
    s.on_reset(g)
    assert int(g.hp_active_vec().sum()) == g.NE // 2


def test_scenario1_disables_honeypot_mechanics():
    g, cfg = game("iot")
    assert "honeypot" not in g.levers
    assert cfg["static_defense"]["honeypots"] is False
    assert not g.def_mask()[:g.NE].any()

    edge = int(g.spec.edge_ids()[0])
    g.defender_act([g.encode_def("honeypot", edge)], enforce_mask=False)
    assert not g.hp_active_vec().any()
    assert g.stats.def_counts["honeypot"] == 0

    g.attacker_act(edge)
    assert g.stats.honeypot_captures == 0

    static = StaticDefense(cfg, 0)
    g.reset()
    static.on_reset(g)
    assert not g.hp_active_vec().any()


def test_scenario1_constraint_overrides_legacy_run_config():
    cfg = load_config("iot")
    cfg["defense"]["levers"] = ["honeypot", "mtd"]
    cfg["static_defense"]["honeypots"] = "half_edge"
    g = DeceptionGame(cfg, SimBackend(cfg), seed=0)

    assert "honeypot" not in g.levers
    assert cfg["static_defense"]["honeypots"] is False


def test_episodes_terminate():
    for scen in ("iot", "edge"):
        g, cfg = game(scen)
        for dn in ("none", "static", "rule_adaptive"):
            m = play_episode(g, make_attacker("oracle", 0), make_defender(dn, cfg, 0))
            assert 0 < m["ttc"] <= cfg["scenario"]["horizon_s"]


def test_gym_envs():
    from gymnasium.utils.env_checker import check_env
    g, _ = game()
    for env in (AttackerEnv(g), DefenderEnv(g)):
        obs, _ = env.reset()
        assert env.observation_space.contains(obs)
        for _ in range(20):
            a = int(np.flatnonzero(env.action_masks())[0])
            obs, r, term, trunc, info = env.step(a)
            if term:
                env.reset()
