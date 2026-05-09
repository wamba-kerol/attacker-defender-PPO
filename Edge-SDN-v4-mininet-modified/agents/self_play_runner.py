"""
SelfPlayRunner : orchestre l'entraînement alterné des deux agents PPO
avec un pool d'adversaires (cf. Eq. 13 du rapport). À chaque période,
on snapshote la politique courante et on l'ajoute au pool ; l'adversaire
de chaque épisode est tiré uniformément dans les K dernières snapshots.
"""
from __future__ import annotations
import copy
import os
import random
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.edge_network_env import EdgeNetworkEnv, DEFENSE_DYNAMIC, ATK_VERBOSE_STEP


class _PolicyWrapper:
    """Encapsule un PPO pour l'utiliser comme politique d'opposant."""
    def __init__(self, model: PPO):
        self.model = model

    def __call__(self, obs: np.ndarray) -> int:
        action, _ = self.model.predict(obs, deterministic=False)
        return int(action)


class _RandomPolicy:
    def __init__(self, n_actions: int, seed: int = 0):
        self.n = n_actions
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(0, self.n))


class _ObserverPolicy:
    """Politique défenseur 'static': renvoie toujours observer (dernière action)."""
    def __init__(self, n_actions: int):
        self.last = n_actions - 1

    def __call__(self, obs: np.ndarray) -> int:
        return self.last


class SelfPlayRunner:
    def __init__(self,
                 net_cfg_path: str,
                 scenario_cfg_path: str,
                 hp_atk: dict, hp_def: dict,
                 pool_size: int = 5,
                 swap_interval_steps: int = 4096,
                 seed: int = 42,
                 log_root: str = "data/logs/self_play",
                 model_root: str = "data/models"):
        self.net_cfg_path = net_cfg_path
        self.scenario_cfg_path = scenario_cfg_path
        self.hp_atk = hp_atk
        self.hp_def = hp_def
        self.pool_size = pool_size
        self.swap_interval_steps = swap_interval_steps
        self.seed = seed
        self.log_root = Path(log_root)
        self.model_root = Path(model_root)
        self.log_root.mkdir(parents=True, exist_ok=True)
        self.model_root.mkdir(parents=True, exist_ok=True)

        # Pools de snapshots
        self.atk_pool: deque = deque(maxlen=pool_size)
        self.def_pool: deque = deque(maxlen=pool_size)

        # Bridge Mininet/Ryu (passé depuis train_self_play.py)
        self._bridge = None

        self._build_envs()

    def _build_envs(self, bridge=None) -> None:
        from agents.attacker_agent import build_attacker_ppo
        from agents.defender_agent import build_defender_ppo

        # Le bridge Mininet/Ryu est partagé entre les deux envs (même réseau réel)
        self._bridge = bridge

        # Env attaquant : controlled=attacker, défense dynamique
        def make_atk():
            return EdgeNetworkEnv(controlled="attacker",
                                  net_cfg_path=self.net_cfg_path,
                                  scenario_cfg_path=self.scenario_cfg_path,
                                  defense_mode=DEFENSE_DYNAMIC,
                                  seed=self.seed,
                                  mininet_bridge=bridge,
                                  atk_verbose=ATK_VERBOSE_STEP)
        def make_def():
            return EdgeNetworkEnv(controlled="defender",
                                  net_cfg_path=self.net_cfg_path,
                                  scenario_cfg_path=self.scenario_cfg_path,
                                  defense_mode=DEFENSE_DYNAMIC,
                                  seed=self.seed + 1,
                                  mininet_bridge=bridge,
                                  atk_verbose=ATK_VERBOSE_STEP)

        self.atk_env_raw = make_atk()
        self.def_env_raw = make_def()
        self.atk_env = DummyVecEnv([lambda: self.atk_env_raw])
        self.def_env = DummyVecEnv([lambda: self.def_env_raw])

        self.atk_model = build_attacker_ppo(self.atk_env, self.hp_atk,
                                            log_dir=str(self.log_root / "atk"),
                                            seed=self.seed)
        self.def_model = build_defender_ppo(self.def_env, self.hp_def,
                                            log_dir=str(self.log_root / "def"),
                                            seed=self.seed + 1)

        # Politiques initiales : random
        rand_def = _RandomPolicy(self.atk_env_raw.def_action_n, seed=self.seed)
        rand_atk = _RandomPolicy(self.def_env_raw.atk_action_n, seed=self.seed + 100)
        self.atk_env_raw.set_opponent_policy(rand_def)
        self.def_env_raw.set_opponent_policy(rand_atk)

    def set_bridge(self, bridge) -> None:
        """Connecte le bridge Mininet/Ryu aux deux environnements."""
        self._bridge = bridge
        if hasattr(self.atk_env_raw, 'bridge'):
            self.atk_env_raw.bridge = bridge
        if hasattr(self.def_env_raw, 'bridge'):
            self.def_env_raw.bridge = bridge
        print(f"[SelfPlayRunner] Bridge connecté : {bridge}")

    def warm_start_attacker(self, model_path: str) -> None:
        """
        Charge un modèle attaquant pré-entraîné (depuis phase 1 ou 2) pour
        initialiser self.atk_model. Utile pour partir d'un bon attaquant
        plutôt que d'un agent random — le défenseur fait alors face à un
        adversaire compétent dès le début du self-play.
        """
        from pathlib import Path
        from stable_baselines3 import PPO
        p = Path(model_path)
        if not p.exists():
            p = Path(str(model_path) + ".zip")
        if not p.exists():
            print(f"[SelfPlay] warm-start ignoré (modèle absent: {model_path})")
            return
        # Charger les poids dans le modèle existant
        self.atk_model = PPO.load(str(p), env=self.atk_env)
        print(f"[SelfPlay] attaquant initialisé depuis {p}")

    def _snapshot(self, model: PPO, role: str) -> None:
        """Ajoute la politique courante au pool. On clone via predict-only."""
        wrapper = _PolicyWrapper(model)
        if role == "attacker":
            self.atk_pool.append(wrapper)
        else:
            self.def_pool.append(wrapper)

    def _sample_opponent(self, role: str) -> Callable:
        """Tire une politique du pool de l'adversaire."""
        if role == "attacker":  # entraîne attaquant -> opposant = défenseur
            if not self.def_pool:
                return _ObserverPolicy(self.atk_env_raw.def_action_n)
            return random.choice(list(self.def_pool))
        else:
            if not self.atk_pool:
                return _RandomPolicy(self.def_env_raw.atk_action_n)
            return random.choice(list(self.atk_pool))

    def train(self, total_timesteps: int,
              attacker_callback=None,
              defender_callback=None,
              defender_step_ratio: float = 2.0) -> None:
        """
        Entraîne en alternance. Le défenseur reçoit `defender_step_ratio` fois
        plus de pas que l'attaquant à chaque round, car il part de zéro alors
        que l'attaquant a été warm-started depuis la phase 2.

        Chaque 'round' :
        1) entraîne le défenseur (ratio * swap_interval_steps) contre l'attaquant pool
        2) snapshot défenseur, MAJ env attaquant
        3) entraîne l'attaquant (swap_interval_steps) contre défenseur pool
        4) snapshot attaquant, MAJ env défenseur
        """
        def_steps = int(self.swap_interval_steps * defender_step_ratio)
        atk_steps = int(self.swap_interval_steps)
        steps_per_round = def_steps + atk_steps
        steps_done = 0
        round_id = 0
        while steps_done < total_timesteps:
            round_id += 1

            # 1. Train defender (steps biased toward défenseur)
            self.def_env_raw.set_opponent_policy(self._sample_opponent("defender"))
            self.def_model.learn(total_timesteps=def_steps,
                                 reset_num_timesteps=False,
                                 callback=defender_callback,
                                 progress_bar=False)
            self._snapshot(self.def_model, "defender")
            self.atk_env_raw.set_opponent_policy(self._sample_opponent("attacker"))

            # 2. Train attacker
            self.atk_model.learn(total_timesteps=atk_steps,
                                 reset_num_timesteps=False,
                                 callback=attacker_callback,
                                 progress_bar=False)
            self._snapshot(self.atk_model, "attacker")
            self.def_env_raw.set_opponent_policy(self._sample_opponent("defender"))

            steps_done += steps_per_round
            print(f"[SelfPlay] round {round_id} steps={steps_done}/{total_timesteps} "
                  f"(def:{def_steps} + atk:{atk_steps}) "
                  f"|atk_pool|={len(self.atk_pool)} |def_pool|={len(self.def_pool)}")

    def save(self, prefix: str = "selfplay") -> None:
        self.atk_model.save(self.model_root / f"{prefix}_attacker")
        self.def_model.save(self.model_root / f"{prefix}_defender")
        print(f"[SelfPlay] saved models to {self.model_root}")
