"""
Protocole d'entraînement en trois phases (§5.1.3) et auto-jeu adversarial (Algorithme 1).

  Phase 1 : attaquant PPO contre aucune défense
  Phase 2 : le même attaquant contre la défense statique (⌊NE/2⌋ honeypots + MTD périodique)
  Phase 3 : auto-jeu — attaquant et défenseur PPO co-évoluent contre des pools des
            5 dernières versions de l'adversaire (FIFO, tirage uniforme à chaque épisode)
            + option « league training » (self_play.league, désactivée par défaut) : pool
            PERMANENT d'attaquants (snapshots des phases 1-2, attaquants scriptés) contre
            lequel le défenseur s'entraîne avec la probabilité p_league

Les deux agents agissent dans le MÊME épisode du MÊME réseau (un seul Mininet/Ryu) :
la collecte de transitions est donc faite ici, pas par `model.learn()`. Chaque agent
remplit son propre MaskableRolloutBuffer et appelle `model.train()` (la mise à jour
PPO de sb3-contrib, inchangée) quand son buffer est plein.
"""
from __future__ import annotations

import copy
import json
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO
from stable_baselines3.common.logger import KVWriter, Logger
from stable_baselines3.common.utils import obs_as_tensor

from .backends import BackendError, make_backend
from .config import config_hash, enforce_scenario_constraints
from .envs import AttackerEnv, DefenderEnv
from .game import ATK_TYPES, DEF_TYPES, DeceptionGame
from .policies import (DefenderController, NoDefense, PPOAttacker, PPODefender,
                       StaticDefense, make_attacker)
from .recorder import Recorder


# ==========================================================================
#  PPO piloté manuellement
# ==========================================================================
class _Forward(KVWriter):
    def __init__(self, recorder: Recorder, agent: str, phase_ref: Dict[str, int]):
        self.r, self.agent, self.phase_ref = recorder, agent, phase_ref

    def write(self, key_values, key_excluded, step=0):
        vals = {k: v for k, v in key_values.items() if k.startswith("train/")}
        if vals:
            self.r.log_update(self.agent, self.phase_ref["phase"], vals, step)

    def close(self):
        pass


class Learner:
    """Agent PPO qui apprend pendant que l'on pilote le jeu à la main."""

    def __init__(self, name: str, model: MaskablePPO, recorder: Recorder, phase_ref: Dict[str, int]):
        self.name = name
        self.model = model
        self.buf = model.rollout_buffer
        self.buf.reset()
        self._start = True
        self._pending = None
        model.set_logger(Logger(folder=None, output_formats=[_Forward(recorder, name, phase_ref)]))
        model._current_progress_remaining = 1.0          # lr et clipping constants (Table 4)
        self.updates = 0

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        p = self.model.policy
        with th.no_grad():
            o = obs_as_tensor(obs[None].astype(np.float32), self.model.device)
            a, v, lp = p(o, action_masks=mask[None])
        self._pending = (obs.astype(np.float32), a.cpu().numpy(), v, lp, mask.copy())
        return int(a.item())

    def observe(self, reward: float, done: bool, next_obs: np.ndarray) -> bool:
        obs, a, v, lp, mask = self._pending
        self.buf.add(obs[None], a.reshape(1, 1), np.array([reward], dtype=np.float32),
                     np.array([self._start]), v, lp, action_masks=mask[None])
        self._start = done
        self.model.num_timesteps += 1
        if self.buf.full:
            with th.no_grad():
                last_v = self.model.policy.predict_values(
                    obs_as_tensor(next_obs[None].astype(np.float32), self.model.device))
            self.buf.compute_returns_and_advantage(last_values=last_v, dones=np.array([done]))
            self.model.train()
            self.model.logger.dump(self.model.num_timesteps)
            self.buf.reset()
            self.updates += 1
            return True
        return False

    def snapshot(self):
        src = self.model.policy
        pol = src.__class__(**src._get_constructor_parameters()).to(self.model.device)
        pol.load_state_dict(copy.deepcopy(src.state_dict()))
        pol.set_training_mode(False)
        return pol


class Pool:
    """Pool FIFO des `size` dernières versions d'une politique, tirage uniforme."""

    def __init__(self, size: int, rng: random.Random):
        self.size, self.rng, self.items = size, rng, []

    def push(self, policy, tag: str):
        self.items.append((tag, policy))
        if len(self.items) > self.size:
            self.items.pop(0)

    def sample(self):
        return self.rng.choice(self.items)


LEAGUE_PPO_MEMBERS = ("phase1", "phase2")
LEAGUE_SCRIPTED_MEMBERS = ("greedy", "random", "oracle", "stealthy")


class LeaguePool:
    """Pool PERMANENT d'attaquants (league training) : rien n'est jamais éjecté.
    Chaque élément est (tag, AttackerController) ; tirage uniforme."""

    def __init__(self, rng: random.Random):
        self.rng, self.items = rng, []

    def push(self, controller, tag: str):
        self.items.append((tag, controller))

    def sample(self):
        return self.rng.choice(self.items)

    @property
    def tags(self) -> List[str]:
        return [t for t, _ in self.items]


def make_model(env, ppo_cfg: Dict[str, Any], seed: int, device: str) -> MaskablePPO:
    c = ppo_cfg
    return MaskablePPO(
        "MlpPolicy", env, learning_rate=c["learning_rate"], n_steps=c["n_steps"],
        batch_size=c["batch_size"], n_epochs=c["n_epochs"], gamma=c["gamma"],
        gae_lambda=c["gae_lambda"], clip_range=c["clip_range"], ent_coef=c["ent_coef"],
        vf_coef=c["vf_coef"], max_grad_norm=c["max_grad_norm"], seed=seed, device=device,
        policy_kwargs=dict(net_arch=list(c.get("net_arch", [128, 128])), activation_fn=th.nn.Tanh),
        verbose=0)


def environment_report() -> Dict[str, Any]:
    """Versions logicielles et matériel (Reviewer 2, Q4)."""
    import gymnasium, sb3_contrib, stable_baselines3
    rep = dict(python=sys.version.split()[0], platform=platform.platform(),
               processor=platform.processor() or platform.machine(),
               torch=th.__version__, stable_baselines3=stable_baselines3.__version__,
               sb3_contrib=sb3_contrib.__version__, gymnasium=gymnasium.__version__,
               numpy=np.__version__, cuda=th.cuda.is_available())
    try:
        import os
        rep["cpu_count"] = os.cpu_count()
        with open("/proc/meminfo") as f:
            rep["mem_total_kb"] = int(f.readline().split()[1])
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    rep["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    return rep


# ==========================================================================
#  Entraîneur
# ==========================================================================
class Trainer:
    def __init__(self, cfg: Dict[str, Any], run_dir: Path, verbose: int = 1,
                 use_mlflow: bool = False, trace: bool = False,
                 resume_from: Optional[Path] = None):
        enforce_scenario_constraints(cfg)
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.resume_from = Path(resume_from) if resume_from else None
        if self.resume_from:
            if self.run_dir.resolve() == self.resume_from.resolve():
                raise ValueError("le dossier de sortie doit être différent du run source")
            source_meta = self.resume_from / "run_meta.json"
            if not source_meta.is_file():
                raise FileNotFoundError(f"métadonnées du run source introuvables : {source_meta}")
            source_config = json.loads(source_meta.read_text(encoding="utf-8")).get("config", {})
            if (source_config.get("scenario", {}).get("name") != cfg["scenario"]["name"]
                    or source_config.get("backend", {}).get("kind") != cfg["backend"]["kind"]):
                raise ValueError("le scénario et le backend doivent correspondre au run source")
            for name in ("attacker_phase3", "defender_phase3"):
                checkpoint = self.resume_from / "models" / f"{name}.zip"
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"checkpoint nécessaire à la reprise introuvable : {checkpoint}")
        (self.run_dir / "models").mkdir(parents=True, exist_ok=True)
        tr = cfg["training"]
        self.seed = int(tr["seed"])
        random.seed(self.seed)
        np.random.seed(self.seed)
        th.manual_seed(self.seed)
        self.device = tr.get("device", "cpu")
        th.set_num_threads(int(tr.get("torch_threads", 1)))
        self.backend = make_backend(cfg, self.seed)
        self.game = DeceptionGame(cfg, self.backend, seed=self.seed)
        if self.backend.name == "ryu":
            info = self.backend.check(self.game)
            print(f"[backend] Ryu + Mininet OK — {len(info['ryu']['datapaths'])} datapaths connectés, "
                  f"topologie identique ({self.game.spec.total_nodes} nœuds).")
        self.rec = Recorder(self.run_dir, cfg, use_mlflow=use_mlflow, trace=trace, verbose=verbose)
        self.trace = trace
        self.phase_ref = {"phase": 0}
        self.pyrng = random.Random(self.seed)
        meta = dict(config=cfg, config_hash=config_hash(cfg), env=environment_report(),
                    backend=self.backend.name, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                    action_space=dict(attacker=self.game.n_atk_actions, defender=self.game.n_def_actions),
                    obs_dim=dict(attacker=self.game.atk_obs_dim, defender=self.game.def_obs_dim),
                    topology=self.game.spec.to_dict())
        if self.resume_from:
            meta["resumed_from"] = str(self.resume_from.resolve())
        (self.run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
        ppo = cfg["ppo"]
        if self.resume_from:
            atk_model = MaskablePPO.load(
                self.resume_from / "models" / "attacker_phase3.zip",
                env=AttackerEnv(self.game), device=self.device)
            print(f"[trainer] attaquant repris depuis {self.resume_from}")
        else:
            atk_model = make_model(AttackerEnv(self.game), ppo["attacker"], self.seed, self.device)
        if not self.resume_from and tr.get("init_attacker"):
            # reprise : poids d'un attaquant déjà entraîné (ex. fin de phase 2), hyperparamètres de la config
            src = MaskablePPO.load(tr["init_attacker"], device=self.device)
            atk_model.policy.load_state_dict(src.policy.state_dict())
            print(f"[trainer] attaquant initialisé depuis {tr['init_attacker']}")
        self.attacker = Learner("attacker", atk_model, self.rec, self.phase_ref)
        self.defender: Optional[Learner] = None
        # League training (optionnel) : snapshots figés de l'attaquant, remplis en fin de phase
        lg = (cfg.get("self_play") or {}).get("league") or {}
        self.league_cfg: Optional[Dict[str, Any]] = lg if lg.get("enabled", False) else None
        if self.league_cfg is not None:
            unknown = set(self.league_cfg.get("members", [])) - set(LEAGUE_PPO_MEMBERS + LEAGUE_SCRIPTED_MEMBERS)
            if unknown:
                raise ValueError(f"self_play.league.members : membres inconnus {sorted(unknown)}")
        self._league_snaps: Dict[str, Any] = {}
        self.league: Optional[LeaguePool] = None
        self.atk_pool: Optional[Pool] = None
        if self.resume_from:
            def_model = MaskablePPO.load(
                self.resume_from / "models" / "defender_phase3.zip",
                env=DefenderEnv(self.game), device=self.device)
            self.defender = Learner("defender", def_model, self.rec, self.phase_ref)
            print(f"[trainer] défenseur repris depuis {self.resume_from}")

    # ------------------------------------------------------------------
    def _episode(self, phase: int, atk_learner: Optional[Learner], atk_ctrl,
                 def_learner: Optional[Learner], def_ctrl: Optional[DefenderController],
                 learner_tag: str, opponent_tag: str) -> Dict[str, Any]:
        g = self.game
        g.reset()
        if atk_ctrl is not None:
            atk_ctrl.on_reset(g)
        if def_ctrl is not None:
            def_ctrl.on_reset(g)
        reflex = def_learner is not None or (def_ctrl is not None and def_ctrl.reflex)
        ra_tot = rd_tot = 0.0
        while not g.done:
            obs_a, mask_a = g.atk_obs(), g.atk_mask()
            a = atk_learner.act(obs_a, mask_a) if atk_learner else atk_ctrl.act(g)
            g.attacker_act(a)
            if def_learner is not None:
                d = [def_learner.act(g.def_obs(), g.def_mask())]
                g.defender_act(d, enforce_mask=True)
            else:
                d = def_ctrl.act(g)
                g.defender_act(d, enforce_mask=def_ctrl.enforce_mask)
            if reflex:
                g.reflex_step()
            ra, rd = g.end_step()
            ra_tot += ra
            rd_tot += rd
            if atk_learner:
                atk_learner.observe(ra, g.done, g.atk_obs())
            if def_learner:
                def_learner.observe(rd, g.done, g.def_obs())
            if self.trace:
                k, i, j = g.decode_atk(a)
                self.rec.trace(dict(phase=phase, ep=self.rec.global_episode + 1, step=g.steps,
                                    t=round(g.t, 2), atk=[k, i, j],
                                    defn=[g.decode_def(x) for x in d], r_atk=ra, r_def=rd,
                                    alert_max=float(g.alert.max()),
                                    alert_top=int(np.argmax(g.alert)),
                                    hp=g.hp_active_vec().tolist(),
                                    comp=np.flatnonzero(g.comp).tolist(), success=g.success))
        m = g.episode_metrics()
        m.update(atk_return=ra_tot, def_return=rd_tot)
        return self.rec.log_episode(phase, learner_tag, opponent_tag, m)

    # ------------------------------------------------------------------
    def _frozen_attacker_snapshot(self):
        """Snapshot de l'attaquant qui ne consomme PAS le générateur aléatoire de torch
        (construire une politique tire des poids initiaux) : la suite de l'entraînement
        est ainsi strictement identique avec ou sans ligue."""
        with th.random.fork_rng(devices=[]):
            return self.attacker.snapshot()

    def _league_wants(self, member: str) -> bool:
        return self.league_cfg is not None and member in self.league_cfg.get("members", [])

    def _build_league(self) -> LeaguePool:
        lg = self.league_cfg
        members = list(lg.get("members", []))
        # générateur dédié : n'altère pas self.pyrng (tirages du pool FIFO)
        league = LeaguePool(random.Random(self.seed + 1_000_003))
        snaps = dict(self._league_snaps)
        tr = self.cfg["training"]
        if "phase2" in members and "phase2" not in snaps and tr.get("init_attacker") and not self.resume_from:
            # phase 3 lancée seule avec --init-attacker : ce checkpoint tient lieu de phase 2
            snaps["phase2"] = self._frozen_attacker_snapshot()
            if "phase1" in members and "phase1" not in snaps:
                print("[league] phase 3 seule avec --init-attacker : 'phase2' = attaquant initial, "
                      "'phase1' ignoré")
        missing = []
        for name in members:
            if name in LEAGUE_PPO_MEMBERS:
                if name in snaps:
                    league.push(PPOAttacker(snaps[name], f"league_{name}"), name)
                else:
                    missing.append(name)
            else:
                league.push(make_attacker(name, self.seed), name)
        if missing:
            print(f"[league] membres indisponibles dans ce run (ignorés) : {missing}")
        if not league.items:
            raise ValueError("league.enabled=true mais aucun membre de la ligue n'est disponible")
        mode = self.cfg["self_play"].get("mode", "alternate")
        applied = mode in ("mixed", "alternate")
        if not applied:
            print(f"[league] mode={mode} : aucun épisode défenseur contre le pool FIFO, la ligue "
                  f"n'est pas utilisée")
        (self.run_dir / "league.json").write_text(json.dumps(dict(
            enabled=True, members=league.tags, requested=members, missing=missing,
            p_league=float(lg.get("p_league", 0.25)), mode=mode, applied=applied), indent=2))
        print(f"[league] pool permanent : {league.tags}, p_league={float(lg.get('p_league', 0.25))}")
        return league

    def _defender_opponent(self, atk_pool: Pool):
        """Adversaire d'un épisode où seul le défenseur apprend. Sans ligue : strictement
        le tirage d'origine dans le pool FIFO."""
        if self.league is not None and self.league.rng.random() < float(self.league_cfg.get("p_league", 0.25)):
            tag, ctrl = self.league.sample()
            return f"league_{tag}", ctrl
        tag, pol = atk_pool.sample()
        return tag, PPOAttacker(pol, tag)

    # ------------------------------------------------------------------
    def phase1(self, episodes: int):
        self.phase_ref["phase"] = 1
        print(f"\n=== Phase 1 — attaquant PPO vs aucune défense ({episodes} épisodes) ===")
        ctrl = NoDefense()
        for _ in range(episodes):
            self._episode(1, self.attacker, None, None, ctrl, "attacker", "none")
        self.attacker.model.save(self.run_dir / "models" / "attacker_phase1")
        if self._league_wants("phase1"):
            self._league_snaps["phase1"] = self._frozen_attacker_snapshot()

    def phase2(self, episodes: int):
        self.phase_ref["phase"] = 2
        print(f"\n=== Phase 2 — attaquant PPO vs défense statique ({episodes} épisodes) ===")
        ctrl = StaticDefense(self.cfg, self.seed)
        for _ in range(episodes):
            self._episode(2, self.attacker, None, None, ctrl, "attacker", "static")
        self.attacker.model.save(self.run_dir / "models" / "attacker_phase2")
        if self._league_wants("phase2"):
            self._league_snaps["phase2"] = self._frozen_attacker_snapshot()

    def phase3(self, episodes: int):
        self.phase_ref["phase"] = 3
        sp = self.cfg["self_play"]
        mode = sp.get("mode", "alternate")
        print(f"\n=== Phase 3 — auto-jeu adversarial PPO/PPO ({episodes} épisodes, mode={mode}, "
              f"pool={sp['pool_size']}) ===")
        if self.defender is None:
            self.defender = Learner("defender", make_model(DefenderEnv(self.game), self.cfg["ppo"]["defender"],
                                                           self.seed + 1, self.device), self.rec, self.phase_ref)
        size = int(sp["pool_size"])
        atk_pool, def_pool = Pool(size, self.pyrng), Pool(size, self.pyrng)
        self.atk_pool = atk_pool
        self.league = self._build_league() if self.league_cfg is not None else None
        atk_pool.push(self.attacker.snapshot(), "atk_v0")
        def_pool.push(self.defender.snapshot(), "def_v0")
        a_ver = d_ver = 0
        for ep in range(episodes):
            atk_upd, def_upd = self.attacker.updates, self.defender.updates
            if mode == "mixed":
                # chaque épisode : 50 % courant vs courant (les deux apprennent), 25 % attaquant
                # vs défenseur tiré du pool, 25 % défenseur vs attaquant tiré du pool
                u = self.pyrng.random()
                if u < 0.5:
                    self._episode(3, self.attacker, None, self.defender, None, "both", "current")
                elif u < 0.75:
                    tag, pol = def_pool.sample()
                    self._episode(3, self.attacker, None, None, PPODefender(pol, tag), "attacker", tag)
                else:
                    # league training : avec la probabilité p_league, membre de la ligue
                    tag, ctrl = self._defender_opponent(atk_pool)
                    self._episode(3, None, ctrl, self.defender, None, "defender", tag)
            elif mode == "simultaneous":
                self._episode(3, self.attacker, None, self.defender, None, "both", "current")
            elif mode == "defender_only":
                # baseline « adversaire stationnaire » : l'attaquant reste gelé (pas de co-évolution)
                tag, pol = atk_pool.items[0]
                self._episode(3, None, PPOAttacker(pol, tag), self.defender, None, "defender", tag)
            elif ep % 2 == 0:
                tag, pol = def_pool.sample()
                self._episode(3, self.attacker, None, None, PPODefender(pol, tag), "attacker", tag)
            else:
                tag, ctrl = self._defender_opponent(atk_pool)
                self._episode(3, None, ctrl, self.defender, None, "defender", tag)
            # Algorithme 1 l. 17 : les politiques mises à jour entrent dans les pools (FIFO)
            if self.attacker.updates > atk_upd:
                a_ver += 1
                atk_pool.push(self.attacker.snapshot(), f"atk_v{a_ver}")
            if self.defender.updates > def_upd:
                d_ver += 1
                def_pool.push(self.defender.snapshot(), f"def_v{d_ver}")
        self.attacker.model.save(self.run_dir / "models" / "attacker_phase3")
        self.defender.model.save(self.run_dir / "models" / "defender_phase3")

    # ------------------------------------------------------------------
    def run(self, phases: List[int], episodes: int):
        try:
            if 1 in phases:
                self.phase1(episodes)
            if 2 in phases:
                self.phase2(episodes)
            if 3 in phases:
                self.phase3(int(self.cfg["training"].get("episodes_phase3") or episodes))
        except BackendError as e:
            print(f"\n[ERREUR backend] {e}\nLes modèles courants sont sauvegardés dans {self.run_dir/'models'}.")
            self.attacker.model.save(self.run_dir / "models" / "attacker_interrupted")
            if self.defender:
                self.defender.model.save(self.run_dir / "models" / "defender_interrupted")
            raise
        except KeyboardInterrupt:
            print("\n[interruption] sauvegarde des modèles…")
            self.attacker.model.save(self.run_dir / "models" / "attacker_interrupted")
            if self.defender:
                self.defender.model.save(self.run_dir / "models" / "defender_interrupted")
        finally:
            self.rec.close()
            self.backend.close()
