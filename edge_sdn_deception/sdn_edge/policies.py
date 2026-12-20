"""
Non-learned controllers (defenders and attackers) and PPO policy adapters.

Defenders
    NoDefense            Phase 1: no defense.
    StaticDefense        Phase 2: ⌊NE/2⌋ honeypots at reset + fixed MTD schedule.
    ThresholdMTDDefense  Rule-based "self-adaptive MTD" baseline (ref. [8]).
    RandomHostMutation   Periodic random RHM baseline (ref. [12]).
    PPODefender          learned policy (frozen or current).

Attackers (out-of-pool evaluation, Reviewer 2 Q7)
    GreedyAttacker       script: scan -> exploit -> pivot to the Edge.
    RandomAttacker       uniform valid actions.
    StealthyAttacker     greedy interleaved with waits (low-noise profile).
    PPOAttacker          learned policy.
"""
from __future__ import annotations

from typing import Any, List, Optional

import numpy as np


class DefenderController:
    name = "base"
    learned = False
    enforce_mask = True
    reflex = False

    def on_reset(self, game) -> None:
        pass

    def act(self, game) -> List[int]:
        return []


class NoDefense(DefenderController):
    name = "none"
    enforce_mask = False


class StaticDefense(DefenderController):
    """Reproducible static baseline (§5.1.3): at reset(), ⌊NE/2⌋ honeypots placed
    at random, persistent; fixed-period MTD schedule (§5.2.1), independent of the
    attacker's behaviour."""
    name = "static"
    enforce_mask = False

    def __init__(self, cfg, seed: int = 0):
        self.c = cfg["static_defense"]
        self.rng = np.random.default_rng(seed + 77)
        self.next_mtd = float("inf")

    def on_reset(self, game) -> None:
        if self.c.get("honeypots", "half_edge") and "honeypot" in game.levers:
            k = game.NE // 2
            chosen = self.rng.choice(game.spec.edge_ids(), size=k, replace=False)
            game.defender_act([game.encode_def("honeypot", int(e)) for e in chosen],
                              enforce_mask=False, hp_ttl=game.horizon + 1.0)
        self.period = float(self.c.get("mtd_period_s", 10.0))
        self.next_mtd = self.period if (self.c.get("periodic_mtd", True) and "mtd" in game.levers) else float("inf")

    def _targets(self, game):
        t = self.c.get("mtd_targets", "all_iot")
        if t == "all_edge":
            return game.spec.edge_ids()
        if t == "all":
            return list(range(game.N))
        if t == "auto":
            return game.spec.iot_ids() if game.target == "iot" else game.spec.edge_ids()
        return game.spec.iot_ids()

    def act(self, game) -> List[int]:
        if game.t >= self.next_mtd:
            self.next_mtd += self.period
            return [game.encode_def("mtd", i) for i in self._targets(game)]
        return []


class ThresholdMTDDefense(DefenderController):
    """Fixed-rule adaptive defense (threshold-based self-adaptive MTD, ref. [8]):
    only Algorithm 1's graded response, no learned policy.
    This is also the "reflex only" ablation that isolates PPO's contribution."""
    name = "rule_adaptive"
    enforce_mask = True
    reflex = True

    def act(self, game) -> List[int]:
        return []


class RandomHostMutation(DefenderController):
    """RHM [12]: periodic mutation of randomly drawn nodes, without feedback."""
    name = "rhm"
    enforce_mask = False

    def __init__(self, cfg, seed: int = 0, period_s: float = 3.0, k: int = 4):
        self.rng = np.random.default_rng(seed + 91)
        self.period, self.k = period_s, k

    def on_reset(self, game) -> None:
        self.next = self.period

    def act(self, game) -> List[int]:
        if game.t >= self.next:
            self.next += self.period
            nodes = self.rng.choice(game.N, size=min(self.k, game.N), replace=False)
            return [game.encode_def("mtd", int(i)) for i in nodes]
        return []


class OmniscientDefense(DefenderController):
    """NON-deployable upper bound: observes the actual compromises (game.comp),
    immediately mutates the compromised IoT node, otherwise keeps decoys active.
    Only used to locate the ceiling imposed by the game dynamics."""
    name = "omniscient"
    enforce_mask = False

    def act(self, game) -> List[int]:
        comp = np.flatnonzero(game.comp & ~game.is_edge)
        if len(comp) and "mtd" in game.levers:
            return [game.encode_def("mtd", int(comp[0]))]
        if "honeypot" in game.levers:
            for e in game.spec.edge_ids():
                if not game.hp_active(e):
                    return [game.encode_def("honeypot", int(e))]
        return []


class PPODefender(DefenderController):
    learned = True
    enforce_mask = True
    reflex = True

    def __init__(self, policy, name: str = "ppo", deterministic: bool = False):
        self.policy, self.name, self.deterministic = policy, name, deterministic

    def act(self, game) -> List[int]:
        a, _ = self.policy.predict(game.def_obs(), action_masks=game.def_mask(),
                                   deterministic=self.deterministic)
        return [int(a)]


class AttackerController:
    name = "base"
    learned = False

    def on_reset(self, game) -> None:
        pass

    def act(self, game) -> int:
        raise NotImplementedError


class RandomAttacker(AttackerController):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed + 5)

    def act(self, game) -> int:
        valid = np.flatnonzero(game.atk_mask())
        return int(self.rng.choice(valid))


class GreedyAttacker(AttackerController):
    """Scripted bot: maps, exploits mapped targets not marked as decoys,
    then pivots to the Edge server."""
    name = "greedy"

    def __init__(self, seed: int = 0, wait_prob: float = 0.0):
        self.rng = np.random.default_rng(seed + 11)
        self.wait_prob = wait_prob

    def act(self, game) -> int:
        N = game.N
        m = game.atk_mask()
        if self.wait_prob and self.rng.random() < self.wait_prob:
            return game.n_atk_actions - 1
        piv = [k for k in range(len(game.pairs)) if m[2 * N + k]]
        if piv:
            def score(k):
                i, j = game.pairs[k]
                dst = j if game.believed[i] else i
                return (2 if game.is_edge[dst] else 0) - game.ofp[dst]
            return 2 * N + max(piv, key=score)
        prefer_edge = game.target == "edge"
        cands = [i for i in range(N) if m[N + i] and game.ofp[i] == 0
                 and (game.is_edge[i] == prefer_edge)]
        if cands:
            return N + int(self.rng.choice(cands))
        pool = [i for i in range(N) if game.oscan[i] == 0 and game.is_edge[i] == prefer_edge]
        if not pool:
            pool = [i for i in range(N) if game.oscan[i] == 0]
        if pool:
            return int(self.rng.choice(pool))
        return int(self.rng.integers(0, N))


class OracleAttacker(GreedyAttacker):
    """Greedy that knows the fixed topology (vulnerable nodes): bound on what a PPO
    attacker trained without defense can learn (it memorises the topology)."""
    name = "oracle"

    def act(self, game) -> int:
        N = game.N
        m = game.atk_mask()
        piv = [k for k in range(len(game.pairs)) if m[2 * N + k]]
        if piv:
            def score(k):
                i, j = game.pairs[k]
                dst = j if game.believed[i] else i
                return (2 if game.is_edge[dst] else 0) - 3 * game.ofp[dst]
            return 2 * N + max(piv, key=score)
        good = game.p_exploit * (1 - game.ofp)
        if game.target == "iot":
            good = good * (~game.is_edge)
        cands = [i for i in range(N) if m[N + i] and good[i] > 0.05]
        if cands:
            return N + max(cands, key=lambda i: good[i])
        pool = [i for i in range(N) if game.oscan[i] == 0 and good[i] > 0.05]
        if pool:
            return max(pool, key=lambda i: game.p_exploit[i] + 0.01 * self.rng.random())
        return game.n_atk_actions - 1


class StealthyAttacker(GreedyAttacker):
    name = "stealthy"

    def __init__(self, seed: int = 0):
        super().__init__(seed, wait_prob=0.35)


class PPOAttacker(AttackerController):
    learned = True

    def __init__(self, policy, name: str = "ppo", deterministic: bool = False):
        self.policy, self.name, self.deterministic = policy, name, deterministic

    def act(self, game) -> int:
        a, _ = self.policy.predict(game.atk_obs(), action_masks=game.atk_mask(),
                                   deterministic=self.deterministic)
        return int(a)


def make_defender(name: str, cfg, seed: int = 0) -> DefenderController:
    return {"none": lambda: NoDefense(), "static": lambda: StaticDefense(cfg, seed),
            "rule_adaptive": lambda: ThresholdMTDDefense(),
            "rhm": lambda: RandomHostMutation(cfg, seed),
            "omniscient": lambda: OmniscientDefense()}[name]()


def make_attacker(name: str, seed: int = 0) -> AttackerController:
    return {"random": lambda: RandomAttacker(seed), "greedy": lambda: GreedyAttacker(seed),
            "stealthy": lambda: StealthyAttacker(seed),
            "oracle": lambda: OracleAttacker(seed)}[name]()


def play_episode(game, attacker: AttackerController, defender: DefenderController):
    """Full episode between two controllers (evaluation)."""
    game.reset()
    attacker.on_reset(game)
    defender.on_reset(game)
    ra = rd = 0.0
    while not game.done:
        game.attacker_act(attacker.act(game))
        game.defender_act(defender.act(game), enforce_mask=defender.enforce_mask)
        if defender.reflex:
            game.reflex_step()
        a, d = game.end_step()
        ra += a
        rd += d
    m = game.episode_metrics()
    m.update(atk_return=ra, def_return=rd)
    return m
