"""
Gymnasium interfaces of the two coupled MDPs (Eq. 3 and 4).

  AttackerEnv : M_atk = (S_atk, A_atk, T^{π_def}, R_atk, γ) — the defender is part of
                the environment (scripted controller or frozen policy drawn from a pool).
  DefenderEnv : M_def = (S_def, A_def, T^{π_atk}, R_def, γ).

Both expose `action_masks()` (sb3-contrib MaskablePPO). They are used to build
the models and for stand-alone use (tests, `check_env`); the self-play loop
(trainer.py) drives the game directly so that both agents act in the SAME
episode, as in Algorithm 1.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .game import DeceptionGame
from .policies import AttackerController, DefenderController, NoDefense, RandomAttacker


class AttackerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, game: DeceptionGame,
                 defender: Optional[Callable[[], DefenderController]] = None):
        self.game = game
        self.defender_factory = defender or NoDefense
        self.defender: DefenderController = self.defender_factory()
        self.observation_space = spaces.Box(0.0, 3.0, shape=(game.atk_obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(game.n_atk_actions)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.game.reset()
        self.defender = self.defender_factory()
        self.defender.on_reset(self.game)
        return self.game.atk_obs(), {}

    def step(self, action):
        g = self.game
        g.attacker_act(int(action))
        g.defender_act(self.defender.act(g), enforce_mask=self.defender.enforce_mask)
        if self.defender.reflex:
            g.reflex_step()
        r_atk, _ = g.end_step()
        info = g.episode_metrics() if g.done else {}
        return g.atk_obs(), float(r_atk), bool(g.done), False, info

    def action_masks(self) -> np.ndarray:
        return self.game.atk_mask()


class DefenderEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, game: DeceptionGame,
                 attacker: Optional[Callable[[], AttackerController]] = None,
                 reflex: bool = True):
        self.game = game
        self.attacker_factory = attacker or (lambda: RandomAttacker(0))
        self.attacker: AttackerController = self.attacker_factory()
        self.reflex = reflex
        self.observation_space = spaces.Box(0.0, 3.0, shape=(game.def_obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(game.n_def_actions)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.game.reset()
        self.attacker = self.attacker_factory()
        self.attacker.on_reset(self.game)
        self.game.attacker_act(self.attacker.act(self.game))
        return self.game.def_obs(), {}

    def step(self, action):
        g = self.game
        g.defender_act([int(action)], enforce_mask=True)
        if self.reflex:
            g.reflex_step()
        _, r_def = g.end_step()
        info = {}
        if g.done:
            info = g.episode_metrics()
        else:
            g.attacker_act(self.attacker.act(g))
        return g.def_obs(), float(r_def), bool(g.done), False, info

    def action_masks(self) -> np.ndarray:
        return self.game.def_mask()
