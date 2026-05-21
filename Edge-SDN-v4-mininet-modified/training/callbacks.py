"""
Callbacks Stable-Baselines3 : journalisent à chaque épisode les métriques
clés (TTC, deception rate, rewards, etc.) dans un CSV pour le post-traitement.
"""
from __future__ import annotations
import csv
from pathlib import Path
from typing import Optional
import numpy as np

from stable_baselines3.common.callbacks import BaseCallback


class EpisodeMetricsCallback(BaseCallback):
    """
    Capture les `info["metrics"]` à la fin de chaque épisode et écrit le tout
    dans un CSV. Compatible DummyVecEnv (un seul env).
    """

    METRIC_KEYS = [
        "ttc", "compromised", "exfiltration",
        "honeypot_hits", "mtd_invalidations", "deception_rate",
        "defender_actions", "attacker_steps",
        "scan_count", "exploit_count",
        "honeypot_deployments", "mtd_triggers",
        "max_alert", "latency_ms", "resource_consumed",
    ]

    def __init__(self, csv_path: str, phase_label: str = "phase",
                 max_episodes: Optional[int] = None, verbose: int = 0):
        super().__init__(verbose)
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.phase_label = phase_label
        self.max_episodes = max_episodes
        self._episode_idx = 0
        self._wrote_header = False
        self._last_atk_R = 0.0
        self._last_def_R = 0.0
        self._cum_atk = 0.0
        self._cum_def = 0.0

    def _on_training_start(self) -> None:
        if not self._wrote_header:
            with open(self.csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["phase", "episode", "step",
                            "atk_reward", "def_reward"] + self.METRIC_KEYS)
            self._wrote_header = True

    def _on_step(self) -> bool:
        # On suppose 1 env (DummyVecEnv).
        # SB3 envoie infos / dones via locals
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [False])
        rewards = self.locals.get("rewards", [0.0])

        for i, info in enumerate(infos):
            if "atk_reward_step" in info:
                self._cum_atk += info["atk_reward_step"]
            if "def_reward_step" in info:
                self._cum_def += info["def_reward_step"]

            if dones[i]:
                self._episode_idx += 1
                metrics = info.get("metrics", {})
                row = [self.phase_label, self._episode_idx, self.num_timesteps,
                       float(self._cum_atk), float(self._cum_def)]
                for k in self.METRIC_KEYS:
                    v = metrics.get(k, 0)
                    row.append(int(v) if isinstance(v, (bool, np.bool_)) else v)
                with open(self.csv_path, "a", newline="") as f:
                    csv.writer(f).writerow(row)

                # ── Affichage console résumé attaquant par épisode ──────────
                exfil    = bool(metrics.get("exfiltration", False))
                scans    = metrics.get("scan_count", 0)
                exploits = metrics.get("exploit_count", 0)
                hp_hits  = metrics.get("honeypot_hits", 0)
                mtd_inv  = metrics.get("mtd_invalidations", 0)
                ttc      = metrics.get("ttc", -1.0)
                outcome  = "EXFILTRÉ ✗" if exfil else "défenseur ✓"
                print(
                    f"[{self.phase_label}] ep={self._episode_idx:4d}"
                    f"  t={self.num_timesteps:7d}"
                    f"  {outcome}"
                    f"  R_atk={self._cum_atk:+7.1f}"
                    f"  R_def={self._cum_def:+7.1f}"
                    f"  scans={scans:3d}  exploits={exploits:3d}"
                    f"  hp_hits={hp_hits:2d}  mtd_inv={mtd_inv:2d}"
                    f"  ttc={ttc:.1f}s" if ttc > 0 else
                    f"[{self.phase_label}] ep={self._episode_idx:4d}"
                    f"  t={self.num_timesteps:7d}"
                    f"  {outcome}"
                    f"  R_atk={self._cum_atk:+7.1f}"
                    f"  R_def={self._cum_def:+7.1f}"
                    f"  scans={scans:3d}  exploits={exploits:3d}"
                    f"  hp_hits={hp_hits:2d}  mtd_inv={mtd_inv:2d}"
                )

                self._cum_atk = 0.0
                self._cum_def = 0.0

                if self.max_episodes is not None and self._episode_idx >= self.max_episodes:
                    print(f"[{self.phase_label}] arrêt à {self.max_episodes} épisodes.")
                    return False
        return True
