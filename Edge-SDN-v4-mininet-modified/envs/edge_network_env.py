"""
EdgeNetworkEnv : environnement Gymnasium principal du jeu stochastique
attaquant <-> défenseur. Implémente fidèlement la formalisation des
sections 4 et 5 du rapport (MDP individuels avec espaces d'état /
d'action et fonctions de récompense antagonistes).

Trois modes de défense :
- DEFENSE_NONE     : phase 1 (l'attaquant joue seul, pas de défense active)
- DEFENSE_STATIC   : phase 2 (défense statique : honeypots fixes au début)
- DEFENSE_DYNAMIC  : phase 3 (défense dynamique pilotée par PPO)
"""
from __future__ import annotations
import yaml
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Callable

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from envs.components.iot_devices import IoTPool
from envs.components.edge_servers import EdgePool
from envs.components.sdn_controller import SDNController
from envs.network_topology import NetworkTopology
from envs.scenario_manager import ScenarioManager
from envs.mininet_bridge import MininetBridge
from core.deception_engine import DeceptionEngine
from core.reward_table import RewardTable

# Modes de défense
DEFENSE_NONE = "none"
DEFENSE_STATIC = "static"
DEFENSE_DYNAMIC = "dynamic"

# Modes d'actions autorisées pour le défenseur (par scénario)
DEFENDER_ALL            = "all"             # toutes les actions (défaut)
DEFENDER_MTD_IOT_ONLY   = "mtd_iot_only"   # Scénario 1 : MTD IoT uniquement
DEFENDER_HONEYPOT_EDGE_MTD_EDGE = "honeypot_edge_mtd_edge"  # Scénario 2 : honeypot Edge + MTD Edge

# Affichage des actions attaquant (verbose level)
ATK_VERBOSE_NONE  = 0   # pas d'affichage
ATK_VERBOSE_EP    = 1   # résumé par épisode
ATK_VERBOSE_STEP  = 2   # chaque action affichée


class EdgeNetworkEnv(gym.Env):
    """
    Environnement multi-agent simulé sur lequel les politiques attaquant et
    défenseur agissent. L'API Gym standard est utilisée pour entraîner
    chaque agent ; l'autre est représenté par une politique externe (ou
    fixe selon la phase).

    L'agent EXTÉRIEUR (celui qu'on entraîne) est passé via le paramètre
    `controlled` (= "attacker" ou "defender"). L'autre agent suit la
    politique fournie via `set_opponent_policy`.
    """

    metadata = {"render_modes": ["human"]}

    # === Action encodings ===
    # Attaquant : 0..N-1 = scan(i), N..2N-1 = exploit(i), 2N..2N+P-1 = pivot, dernière = wait
    # Le défenseur agit sur les NE serveurs Edge ou les NI noeuds IoT :
    # 0..NI-1 = honeypot_iot(i), NI..NI+NE-1 = honeypot_edge(i),
    # NI+NE..2NI+NE-1 = mtd_iot(i), 2NI+NE..2NI+2NE-1 = mtd_edge(i),
    # dernière = observer
    ATK_SCAN_OFF = 0

    def __init__(self,
                 controlled: str = "attacker",
                 net_cfg_path: str = "configs/network_params.yaml",
                 scenario_cfg_path: str = "configs/scenario1_iot.yaml",
                 defense_mode: str = DEFENSE_DYNAMIC,
                 seed: Optional[int] = None,
                 mininet_bridge: Optional[object] = None,
                 atk_verbose: int = ATK_VERBOSE_STEP):
        super().__init__()
        assert controlled in ("attacker", "defender")
        assert defense_mode in (DEFENSE_NONE, DEFENSE_STATIC, DEFENSE_DYNAMIC)
        self.controlled = controlled
        self.defense_mode = defense_mode
        self.atk_verbose = atk_verbose  # niveau d'affichage des actions attaquant
        # Bonus défenseur dynamique accumulé pendant le step de l'attaquant
        # (cf. _apply_attacker -> propagation honeypot/MTD)
        self._def_bonus = 0.0

        # --- Charger configs ---
        with open(net_cfg_path, "r") as f:
            self.net_cfg = yaml.safe_load(f)
        self.scn = ScenarioManager(scenario_cfg_path)

        net = self.net_cfg["network"]
        self.N = net["num_iot_nodes"]
        self.NE = net["num_edge_servers"]
        self.NSW = net["num_switches"]
        self.NSVC = net["num_services_per_node"]
        self.W = net["history_window"]
        # Durée réelle d'un time-step → TTC exprimé en secondes (§7.2)
        self.step_duration_s: float = float(net.get("step_duration_s", 0.5))

        self.target_layer = self.scn.target_layer
        self.rewards = RewardTable.from_dict(self.scn.cfg)

        # Mode d'actions autorisées pour le défenseur (lu depuis le config scénario)
        _def_cfg = self.scn.cfg.get("defender", {})
        self._defender_allowed = _def_cfg.get("allowed_actions", DEFENDER_ALL)
        assert self._defender_allowed in (
            DEFENDER_ALL, DEFENDER_MTD_IOT_ONLY, DEFENDER_HONEYPOT_EDGE_MTD_EDGE
        ), f"allowed_actions invalide: {self._defender_allowed}"

        # --- RNG ---
        self.rng = np.random.default_rng(seed)
        self._seed = seed

        # --- Bridge Mininet/Ryu ---
        # Partagé entre envs attaquant et défenseur (même bridge, même réseau réel).
        # Si None, l'env fonctionne en simulation pure (comportement v3 inchangé).
        self.bridge: Optional[object] = mininet_bridge

        # --- Composants ---
        self.iot = IoTPool(self.N, self.NSVC,
                           self.net_cfg["vulnerabilities"]["iot"], self.NE, self.rng)
        self.edge = EdgePool(self.NE, self.NSVC,
                             self.net_cfg["vulnerabilities"]["edge"], self.rng)
        self.sdn = SDNController(self.NSW, self.N, self.NE,
                                 self.net_cfg["detection"], self.rng,
                                 latency_cfg=self.net_cfg.get("latency", {}))
        self.topology = NetworkTopology(self.N, self.NE)
        self.deception = DeceptionEngine(
            self.iot, self.edge, self.sdn, self.rng,
            effect_iot=self.scn.cfg.get("defender", {}).get("honeypot_effectiveness", 0.75),
            effect_edge=self.scn.cfg.get("defender", {}).get("honeypot_effectiveness", 0.85),
            mtd_effect_iot=self.scn.cfg.get("defender", {}).get("mtd_effectiveness", 0.90),
            mtd_effect_edge=self.scn.cfg.get("defender", {}).get("mtd_effectiveness", 0.85),
        )

        # --- État dynamique ---
        self.t = 0
        self.max_steps = self.scn.max_steps
        self.episode_reward_atk = 0.0
        self.episode_reward_def = 0.0
        self.compromise_step = -1   # step où l'attaquant a compromis

        # Connaissance attaquant
        self.scan_obs = np.zeros(self.N, dtype=np.float32)         # IoT vu (1 si répond)
        self.scan_edge = np.zeros(self.NE, dtype=np.float32)
        self.svc_obs = np.zeros(self.NSVC, dtype=np.float32)       # services courants
        self.atk_competence = 0.0       # progression vers exfiltration [0, 1]
        self.atk_history = np.zeros(self.W, dtype=np.int32)
        self.def_history = np.zeros(self.W, dtype=np.int32)
        self.last_target_iot = -1
        self.last_target_edge = -1
        self.exfiltrated = False

        # --- Actions sizes ---
        self.atk_pivot_count = max(1, self.N * (self.N - 1) // 2)
        self.atk_action_n = (self.N             # scan iot
                             + self.NE          # scan edge
                             + self.N           # exploit iot
                             + self.NE          # exploit edge
                             + 1                # pivot (simplifié, action générique)
                             + 1)               # wait
        self.def_action_n = (self.N + self.NE   # honeypots iot/edge
                             + self.N + self.NE # mtd iot/edge
                             + 1)               # observe

        # --- Espaces d'action ---
        if controlled == "attacker":
            self.action_space = spaces.Discrete(self.atk_action_n)
        else:
            self.action_space = spaces.Discrete(self.def_action_n)

        # --- Espaces d'observation ---
        atk_dim = self.N + self.NE + self.NSVC + 1 + 1 + self.W
        def_dim = (self.NSW * 4) + self.NE + self.N + self.NE + 1 + self.W
        if controlled == "attacker":
            self.observation_space = spaces.Box(low=-1.0, high=1.0,
                                                shape=(atk_dim,), dtype=np.float32)
        else:
            self.observation_space = spaces.Box(low=-1.0, high=1.0,
                                                shape=(def_dim,), dtype=np.float32)

        # Politiques opposées
        self._opponent_policy: Optional[Callable[[np.ndarray], int]] = None

        # Métriques cumulées sur l'épisode
        self.metrics: Dict[str, Any] = {}
        self._reset_metrics()

        # ── Pré-calcul des ensembles d'actions autorisées pour le défenseur ──
        # Indices dans l'espace d'action défenseur :
        #   [0 .. N-1]              = honeypot_iot
        #   [N .. N+NE-1]           = honeypot_edge
        #   [N+NE .. 2N+NE-1]       = mtd_iot
        #   [2N+NE .. 2N+2NE-1]     = mtd_edge
        #   [2N+2NE]                = observe
        self._def_allowed_set: set = self._build_allowed_set()

    # ====================== API publique : politiques opposantes ======================
    def set_opponent_policy(self, policy_fn: Callable[[np.ndarray], int]) -> None:
        """Politique de l'agent non contrôlé (sb3 model.predict-like)."""
        self._opponent_policy = policy_fn

    # ====================== Restriction des actions défenseur ======================
    def _build_allowed_set(self) -> set:
        """
        Construit l'ensemble des indices d'actions autorisées pour le défenseur
        selon le mode du scénario :
          - DEFENDER_MTD_IOT_ONLY          : scénario 1 → seulement mtd_iot + observe
          - DEFENDER_HONEYPOT_EDGE_MTD_EDGE: scénario 2 → honeypot_edge + mtd_edge + observe
          - DEFENDER_ALL                   : toutes les actions
        """
        N, NE = self.N, self.NE
        observe_idx = self.def_action_n - 1  # dernière action = observe

        if self._defender_allowed == DEFENDER_MTD_IOT_ONLY:
            # mtd_iot : indices [N+NE .. 2N+NE-1]
            mtd_iot_start = N + NE
            allowed = set(range(mtd_iot_start, mtd_iot_start + N))
            allowed.add(observe_idx)
            return allowed

        if self._defender_allowed == DEFENDER_HONEYPOT_EDGE_MTD_EDGE:
            # honeypot_edge : indices [N .. N+NE-1]
            hp_edge_start = N
            # mtd_edge     : indices [2N+NE .. 2N+2NE-1]
            mtd_edge_start = 2 * N + NE
            allowed = set(range(hp_edge_start, hp_edge_start + NE))
            allowed |= set(range(mtd_edge_start, mtd_edge_start + NE))
            allowed.add(observe_idx)
            return allowed

        # DEFENDER_ALL : toutes les actions
        return set(range(self.def_action_n))

    def _mask_defender_action(self, action: int) -> int:
        """
        Si l'action défenseur n'est pas dans l'ensemble autorisé, la remplace
        par 'observe' (dernière action). Garantit que l'agent respecte toujours
        les contraintes du scénario, même si la politique propose autre chose.
        """
        if action in self._def_allowed_set:
            return action
        return self.def_action_n - 1  # observe

    # ====================== Affichage des actions attaquant ======================
    def _print_atk_action(self, kind: str, idx: int, reward: float) -> None:
        """
        Affiche dans le terminal l'action de l'attaquant à chaque step.
        Activé si atk_verbose >= ATK_VERBOSE_STEP.
        """
        if self.atk_verbose < ATK_VERBOSE_STEP:
            return
        # Couleurs ANSI pour lisibilité
        RED    = "\033[91m"
        YELLOW = "\033[93m"
        CYAN   = "\033[96m"
        GREEN  = "\033[92m"
        RESET  = "\033[0m"

        action_colors = {
            "scan_iot":    CYAN,
            "scan_edge":   CYAN,
            "exploit_iot": RED,
            "exploit_edge":RED,
            "pivot":       YELLOW,
            "wait":        GREEN,
        }
        color = action_colors.get(kind, RESET)

        # Libellé lisible
        if kind == "scan_iot":
            label = f"SCAN     IoT[{idx:2d}]"
        elif kind == "scan_edge":
            label = f"SCAN     Edge[{idx:2d}]"
        elif kind == "exploit_iot":
            label = f"EXPLOIT  IoT[{idx:2d}]"
        elif kind == "exploit_edge":
            label = f"EXPLOIT  Edge[{idx:2d}]"
        elif kind == "pivot":
            label = f"PIVOT"
        else:
            label = f"WAIT"

        comp_iot  = sum(d.compromised for d in self.iot.devices)
        comp_edge = sum(s.compromised for s in self.edge.servers)
        print(
            f"  {color}[ATK t={self.t:3d}] {label:<22}"
            f"  r={reward:+.2f}  comp_iot={comp_iot}/{self.N}"
            f"  comp_edge={comp_edge}/{self.NE}"
            f"  skill={self.atk_competence:.2f}{RESET}"
        )

    # ====================== Reset / Step ======================
    def _reset_metrics(self) -> None:
        self.metrics = {
            "ttc": -1.0,            # Time-To-Compromise en secondes (-1.0 = pas encore)
            "compromised": False,
            "honeypot_hits": 0,
            "mtd_invalidations": 0,
            "deception_rate": 0.0,
            "defender_actions": 0,
            "attacker_steps": 0,
            "exfiltration": False,
            "scan_count": 0,
            "exploit_count": 0,
            "honeypot_deployments": 0,
            "mtd_triggers": 0,
            "max_alert": 0.0,
            "latency_ms": 5.0,
            "resource_consumed": 0.0,
        }

    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self._seed = seed
        # Régénérer les pools (vulnérabilités/IPs aléatoires)
        self.iot = IoTPool(self.N, self.NSVC,
                           self.net_cfg["vulnerabilities"]["iot"], self.NE, self.rng)
        self.edge = EdgePool(self.NE, self.NSVC,
                             self.net_cfg["vulnerabilities"]["edge"], self.rng)
        self.sdn.reset()
        self.deception = DeceptionEngine(
            self.iot, self.edge, self.sdn, self.rng,
            effect_iot=self.scn.cfg.get("defender", {}).get("honeypot_effectiveness", 0.75),
            effect_edge=self.scn.cfg.get("defender", {}).get("honeypot_effectiveness", 0.85),
            mtd_effect_iot=self.scn.cfg.get("defender", {}).get("mtd_effectiveness", 0.90),
            mtd_effect_edge=self.scn.cfg.get("defender", {}).get("mtd_effectiveness", 0.85),
        )
        self.t = 0
        self.episode_reward_atk = 0.0
        self.episode_reward_def = 0.0
        self.compromise_step = -1
        self.scan_obs.fill(0.0)
        self.scan_edge.fill(0.0)
        self.svc_obs.fill(0.0)
        self.atk_competence = 0.0
        self.atk_history.fill(0)
        self.def_history.fill(0)
        self.last_target_iot = -1
        self.last_target_edge = -1
        self.exfiltrated = False
        self._reset_metrics()

        # Configuration initiale selon le mode de défense
        if self.defense_mode == DEFENSE_STATIC:
            self._setup_static_defense()

        # Notifier le bridge Mininet/Ryu du début d'épisode
        # → réinitialise les Flow-Mods du réseau réel (non-bloquant)
        if self.bridge is not None and hasattr(self.bridge, 'on_episode_reset'):
            self.bridge.on_episode_reset()

        self._print_episode_banner()
        return self._observe(), {"scenario": self.scn.name}

    def _print_episode_banner(self) -> None:
        """Affiche un banner au début de chaque épisode (si atk_verbose >= ATK_VERBOSE_STEP)."""
        if self.atk_verbose < ATK_VERBOSE_STEP:
            return
        BLUE  = "\033[94m"
        BOLD  = "\033[1m"
        RESET = "\033[0m"
        mode_label = {
            DEFENDER_MTD_IOT_ONLY:            "MTD IoT uniquement",
            DEFENDER_HONEYPOT_EDGE_MTD_EDGE:  "Honeypot Edge + MTD Edge",
            DEFENDER_ALL:                     "Toutes actions",
        }.get(self._defender_allowed, self._defender_allowed)
        print(f"\n{BOLD}{BLUE}{'─'*65}{RESET}")
        print(f"{BOLD}{BLUE}  ▶ Épisode  |  Scénario: {self.scn.name}"
              f"  |  Défenseur: {mode_label}{RESET}")
        print(f"{BOLD}{BLUE}{'─'*65}{RESET}")

    def _setup_static_defense(self) -> None:
        """Défense statique : honeypots placés au hasard au début, jamais MTD."""
        # Déployer ~30% des noeuds en honeypots (heuristique fixe)
        n_hp_iot = max(1, self.N // 4)
        n_hp_edge = max(1, self.NE // 2)
        ids_iot = self.rng.choice(self.N, size=n_hp_iot, replace=False)
        ids_edge = self.rng.choice(self.NE, size=n_hp_edge, replace=False)
        for i in ids_iot:
            ok = self.deception.deploy_honeypot_iot(int(i))
            if ok:
                self.metrics["honeypot_deployments"] += 1
                # Synchronisation réseau réel (non-bloquant)
                if self.bridge is not None and hasattr(self.bridge, 'on_honeypot_iot'):
                    self.bridge.on_honeypot_iot(int(i))
        for j in ids_edge:
            ok = self.deception.deploy_honeypot_edge(int(j))
            if ok:
                self.metrics["honeypot_deployments"] += 1
                # Synchronisation réseau réel (non-bloquant)
                if self.bridge is not None and hasattr(self.bridge, 'on_honeypot_edge'):
                    self.bridge.on_honeypot_edge(int(j))

    # ====================== Décodage des actions ======================
    def _decode_attacker(self, a: int) -> Tuple[str, int]:
        if a < self.N:
            return ("scan_iot", a)
        a2 = a - self.N
        if a2 < self.NE:
            return ("scan_edge", a2)
        a2 -= self.NE
        if a2 < self.N:
            return ("exploit_iot", a2)
        a2 -= self.N
        if a2 < self.NE:
            return ("exploit_edge", a2)
        a2 -= self.NE
        if a2 == 0:
            return ("pivot", 0)
        return ("wait", 0)

    def _decode_defender(self, a: int) -> Tuple[str, int]:
        if a < self.N:
            return ("honeypot_iot", a)
        a2 = a - self.N
        if a2 < self.NE:
            return ("honeypot_edge", a2)
        a2 -= self.NE
        if a2 < self.N:
            return ("mtd_iot", a2)
        a2 -= self.N
        if a2 < self.NE:
            return ("mtd_edge", a2)
        return ("observe", 0)

    # ====================== Step ======================
    def step(self, action: int):
        """
        Avance l'environnement d'une étape.
        - Si controlled = attacker : `action` est l'action de l'attaquant.
          Le défenseur joue selon defense_mode (rule-based si static/none ;
          via opponent_policy si dynamic).
        - Si controlled = defender : symétrique.
        """
        # 1) déterminer les actions des deux agents
        if self.controlled == "attacker":
            atk_action = int(action)
            def_action = self._mask_defender_action(self._defender_policy_action())
        else:
            def_action = self._mask_defender_action(int(action))
            atk_action = self._attacker_policy_action()

        # 2) résoudre les actions (ordre : défenseur agit d'abord -- déploie ses leurres
        #    avant la résolution de l'action attaquante au step courant)
        self._def_bonus = 0.0
        r_def_step, def_kind = self._apply_defender(def_action)
        r_atk_step, atk_kind = self._apply_attacker(atk_action)
        # Propager le bonus défenseur (capture honeypot, invalidation MTD)
        r_def_step += self._def_bonus

        # 3) Mise à jour des historiques
        self.atk_history = np.roll(self.atk_history, 1)
        self.atk_history[0] = atk_action
        self.def_history = np.roll(self.def_history, 1)
        self.def_history[0] = def_action

        # 4) SDN : update flow stats / decay
        self.sdn.update_flow_stats(attacker_active=True, action_kind=atk_kind)
        self.sdn.decay_alerts()

        # 5) Vérifier l'exfiltration (terminal)
        terminated = False
        truncated = False
        if self._check_exfiltration():
            self.exfiltrated = True
            self.metrics["exfiltration"] = True
            self.metrics["compromised"] = True
            # TTC exprimé en secondes (§7.2) : nb_steps × durée_step
            self.metrics["ttc"] = (self.t + 1) * self.step_duration_s
            r_atk_step += self.rewards.alpha
            r_def_step -= self.rewards.alpha
            terminated = True
        elif self.t + 1 >= self.max_steps:
            truncated = True
            # bonus défenseur de tenue
            r_def_step += 5.0

        # Pénalité temporelle attaquant
        r_atk_step -= self.rewards.delta
        # Récompense de tenue défenseur
        if not self.exfiltrated:
            r_def_step += 1.0

        # 6) Cumul
        self.episode_reward_atk += r_atk_step
        self.episode_reward_def += r_def_step
        self.t += 1
        n_hp = int(np.sum(self.deception.honeypots_active_iot) +
                   np.sum(self.deception.honeypots_active_edge))
        self.metrics["latency_ms"] = self.sdn.latency_ms(n_active_honeypots=n_hp)
        self.metrics["resource_consumed"] = self.deception.resource_consumed()
        self.metrics["max_alert"] = max(self.metrics["max_alert"],
                                        float(np.max(self.sdn.alert_level)))
        self.metrics["honeypot_hits"] = self.deception.honeypot_hits
        self.metrics["mtd_invalidations"] = self.deception.mtd_invalidations

        denom = max(1, self.metrics["scan_count"] + self.metrics["exploit_count"])
        self.metrics["deception_rate"] = self.deception.honeypot_hits / denom

        info = {
            "metrics": dict(self.metrics),
            "atk_reward_step": float(r_atk_step),
            "def_reward_step": float(r_def_step),
        }

        # Affichage résumé fin d'épisode
        if (terminated or truncated) and self.atk_verbose >= ATK_VERBOSE_STEP:
            GREEN  = "\033[92m"
            RED    = "\033[91m"
            BOLD   = "\033[1m"
            RESET  = "\033[0m"
            outcome = f"{RED}💀 EXFILTRÉ{RESET}" if self.exfiltrated else f"{GREEN}🛡  DÉFENSEUR TIENT{RESET}"
            print(
                f"\n{BOLD}  ══ FIN ÉPISODE ══{RESET}  {outcome}\n"
                f"  Steps={self.t}  R_atk={self.episode_reward_atk:.1f}"
                f"  R_def={self.episode_reward_def:.1f}"
                f"  scans={self.metrics['scan_count']}"
                f"  exploits={self.metrics['exploit_count']}"
                f"  hp_hits={self.deception.honeypot_hits}"
                f"  mtd_inv={self.deception.mtd_invalidations}"
            )

        # Récompense observée par l'agent contrôlé
        r = r_atk_step if self.controlled == "attacker" else r_def_step
        return self._observe(), float(r), terminated, truncated, info

    # ====================== Application des actions ======================
    def _apply_attacker(self, action: int) -> Tuple[float, str]:
        kind, idx = self._decode_attacker(action)
        r = 0.0
        self.metrics["attacker_steps"] += 1

        if kind == "scan_iot":
            self.metrics["scan_count"] += 1
            d = self.iot[idx]
            edge_id = self.topology.edge_of(idx)
            # Propagation conditionnelle : l'alerte Edge est renforcée si l'alerte
            # IoT a été déclenchée (corrélation Packet-In remontée au contrôleur Ryu).
            iot_alerted = self.sdn.maybe_raise_alert_iot(idx, "scan")
            self.sdn.maybe_raise_alert_edge(edge_id, "scan")
            if iot_alerted:
                # Renforcement de l'alerte Edge si déjà déclenchée par l'IoT
                self.sdn.alert_level[edge_id] = min(
                    1.0, self.sdn.alert_level[edge_id] + 0.10)
            # Honeypot capture
            caught_hp, mtd_inv = self.deception.check_iot_interaction(idx)
            if caught_hp:
                r -= 4.0
                self._def_bonus += 4.0
            elif mtd_inv:
                self.scan_obs[idx] = 0.0
                r -= 2.0
                self._def_bonus += 2.0
            else:
                if self.scan_obs[idx] < 0.5:
                    self.scan_obs[idx] = 1.0
                    r += self.rewards.beta * 0.4
                self.svc_obs = 0.6 * self.svc_obs + 0.4 * d.services.astype(np.float32)
            self._print_atk_action("scan_iot", idx, r)
            return r, "scan"

        if kind == "scan_edge":
            self.metrics["scan_count"] += 1
            srv = self.edge[idx]
            self.sdn.maybe_raise_alert_edge(idx, "scan")
            caught_hp, mtd_inv = self.deception.check_edge_interaction(idx)
            if caught_hp:
                r -= 5.0
                self._def_bonus += 5.0
            elif mtd_inv:
                self.scan_edge[idx] = 0.0
                r -= 2.5
                self._def_bonus += 2.5
            else:
                if self.scan_edge[idx] < 0.5:
                    self.scan_edge[idx] = 1.0
                    r += self.rewards.beta * 0.5
                self.svc_obs = 0.6 * self.svc_obs + 0.4 * srv.services.astype(np.float32)
            self._print_atk_action("scan_edge", idx, r)
            return r, "scan"

        if kind == "exploit_iot":
            self.metrics["exploit_count"] += 1
            self.last_target_iot = idx
            d = self.iot[idx]
            # Alerte forte : l'exploit IoT remonte toujours au switch, et déclenche
            # une alerte Edge conditionnellement à l'alerte IoT (corrélation SDN).
            iot_alerted = self.sdn.maybe_raise_alert_iot(idx, "exploit")
            self.sdn.maybe_raise_alert_edge(self.topology.edge_of(idx), "exploit")
            if iot_alerted:
                # Renforcement de l'alerte Edge si l'IoT a déjà sonné
                eid = self.topology.edge_of(idx)
                self.sdn.alert_level[eid] = min(1.0, self.sdn.alert_level[eid] + 0.15)
            caught_hp, mtd_inv = self.deception.check_iot_interaction(idx)
            if caught_hp:
                r -= 8.0
                self._def_bonus += self.rewards.deception_bonus  # bonus capture (=8)
                self._print_atk_action("exploit_iot", idx, r)
                return r, "exploit"
            if mtd_inv:
                self.scan_obs[idx] = 0.0
                r -= 5.0
                self._def_bonus += 5.0
                self._print_atk_action("exploit_iot", idx, r)
                return r, "exploit"
            # Cible légitime : succès dépend de la connaissance + vulnérabilités
            scanned = self.scan_obs[idx] > 0.5
            n_vulns = float(np.sum(d.vulns))
            success_p = 0.30 * scanned + 0.18 * n_vulns + 0.05
            success_p = min(0.95, success_p)
            if self.rng.random() < success_p:
                d.compromised = True
                r += self.rewards.beta
                # Progrès de compétence : permet l'exfiltration via Edge
                self.atk_competence = min(1.0, self.atk_competence + 0.20)
            else:
                r -= 1.0
            self._print_atk_action("exploit_iot", idx, r)
            return r, "exploit"

        if kind == "exploit_edge":
            self.metrics["exploit_count"] += 1
            self.last_target_edge = idx
            srv = self.edge[idx]
            self.sdn.maybe_raise_alert_edge(idx, "exploit")
            caught_hp, mtd_inv = self.deception.check_edge_interaction(idx)
            if caught_hp:
                r -= 10.0
                self._def_bonus += self.rewards.capture_bonus * 0.5  # bonus très fort (=15)
                self._print_atk_action("exploit_edge", idx, r)
                return r, "exploit"
            if mtd_inv:
                self.scan_edge[idx] = 0.0
                r -= 6.0
                self._def_bonus += 6.0
                self._print_atk_action("exploit_edge", idx, r)
                return r, "exploit"
            scanned = self.scan_edge[idx] > 0.5
            n_vulns = float(np.sum(srv.vulns))
            success_p = 0.25 * scanned + 0.15 * n_vulns + 0.04
            success_p = min(0.92, success_p)
            if self.rng.random() < success_p:
                srv.compromised = True
                r += self.rewards.beta * 1.5
                # Le scénario Edge demande plus de compétence
                if self.target_layer == "edge":
                    self.atk_competence = min(1.0, self.atk_competence + 0.30)
                else:
                    self.atk_competence = min(1.0, self.atk_competence + 0.10)
            else:
                r -= 1.5
            self._print_atk_action("exploit_edge", idx, r)
            return r, "exploit"

        if kind == "pivot":
            self.sdn.maybe_raise_alert_edge(int(self.rng.integers(0, self.NE)), "pivot")
            # léger gain si beaucoup d'IoT déjà scannés
            seen = float(np.sum(self.scan_obs)) / max(1, self.N)
            if seen > 0.5:
                r += self.rewards.beta * 0.3
                self.atk_competence = min(1.0, self.atk_competence + 0.05)
            else:
                r -= 0.5
            self._print_atk_action("pivot", 0, r)
            return r, "pivot"

        # wait
        r -= 0.2
        self._print_atk_action("wait", 0, r)
        return r, "wait"

    def _apply_defender(self, action: int) -> Tuple[float, str]:
        """
        Récompense défenseur issue de l'action seule.
        Formule (§5.2, Eq. 6) : Rdef = 1[attaque non réussie] − c(at)
        Le terme +1/step est ajouté dans step() ; ici on ne retourne que −c(at).
        Les bonus liés à la capture d'un attaquant (honeypot/MTD) sont portés
        par _def_bonus, accumulé depuis _apply_attacker.
        """
        kind, idx = self._decode_defender(action)
        r = 0.0
        if self.defense_mode == DEFENSE_NONE:
            return 0.0, "noop"

        if self.defense_mode == DEFENSE_STATIC:
            return -self.rewards.observe_cost, "observe"

        # Phase dynamique
        self.metrics["defender_actions"] += 1
        if kind == "honeypot_iot":
            ok = self.deception.deploy_honeypot_iot(idx)
            if ok:
                self.metrics["honeypot_deployments"] += 1
                r -= self.rewards.honeypot_cost
                self.sdn.notify_honeypot_deployed()
                # Synchronisation réseau réel (non-bloquant)
                if self.bridge is not None and hasattr(self.bridge, 'on_honeypot_iot'):
                    self.bridge.on_honeypot_iot(idx)
            else:
                r -= 0.1
            return r, "deploy"

        if kind == "honeypot_edge":
            ok = self.deception.deploy_honeypot_edge(idx)
            if ok:
                self.metrics["honeypot_deployments"] += 1
                r -= self.rewards.honeypot_cost
                self.sdn.notify_honeypot_deployed()
                # Synchronisation réseau réel (non-bloquant, no-op si bridge absent)
                if self.bridge is not None and hasattr(self.bridge, 'on_honeypot_edge'):
                    self.bridge.on_honeypot_edge(idx)
            else:
                r -= 0.1
            return r, "deploy"

        if kind == "mtd_iot":
            ok = self.deception.trigger_mtd_iot(idx)
            if ok:
                self.metrics["mtd_triggers"] += 1
                r -= self.rewards.mtd_cost
                # Synchronisation réseau réel — IP/port après mutation MTD
                if self.bridge is not None and hasattr(self.bridge, 'on_mtd_iot'):
                    d = self.iot[idx]
                    new_ip = f"10.30.{idx // 8}.{(idx % 8) + 1}"
                    new_port = int(d.services[0]) if len(d.services) > 0 else 8080
                    self.bridge.on_mtd_iot(idx, new_ip, new_port)
            return r, "mtd"

        if kind == "mtd_edge":
            ok = self.deception.trigger_mtd_edge(idx)
            if ok:
                self.metrics["mtd_triggers"] += 1
                r -= self.rewards.mtd_cost
                # Synchronisation réseau réel — IP/port après mutation MTD
                if self.bridge is not None and hasattr(self.bridge, 'on_mtd_edge'):
                    srv = self.edge[idx]
                    new_ip = f"10.10.{idx}.1"
                    new_port = int(srv.services[0]) if len(srv.services) > 0 else 443
                    self.bridge.on_mtd_edge(idx, new_ip, new_port)
            return r, "mtd"

        # observe : coût minimal de surveillance
        r -= self.rewards.observe_cost
        return r, "observe"

    # ====================== Politique du contre-agent ======================
    def _defender_policy_action(self) -> int:
        """Action du défenseur quand on entraîne l'attaquant."""
        if self.defense_mode == DEFENSE_NONE:
            return self.def_action_n - 1  # observer
        if self.defense_mode == DEFENSE_STATIC:
            return self.def_action_n - 1  # rien (honeypots placés au reset)
        # Dynamique : on appelle la politique d'opposant
        if self._opponent_policy is None:
            return self.def_action_n - 1
        obs = self._observe_defender()
        return int(self._opponent_policy(obs))

    def _attacker_policy_action(self) -> int:
        if self._opponent_policy is None:
            return self.atk_action_n - 1   # wait
        obs = self._observe_attacker()
        return int(self._opponent_policy(obs))

    # ====================== Conditions terminales ======================
    def _check_exfiltration(self) -> bool:
        thr_ed = self.scn.cfg.get("attacker", {}).get("exfiltration_threshold", 0.65)
        if self.target_layer == "iot":
            # exfiltration en compromettant des IoT ET au moins 1 Edge
            # (cf. scénario : il faut traverser le réseau IoT jusqu'à Edge)
            n_iot = sum(1 for d in self.iot.devices if d.compromised)
            n_edge = sum(1 for s in self.edge.servers if s.compromised)
            need_iot = max(3, self.N // 3)
            if n_iot >= need_iot and n_edge >= 1 and self.atk_competence >= thr_ed:
                return True
        else:
            # scénario Edge : besoin d'au moins 1 Edge compromis ET seuil de compétence
            n_edge = sum(1 for s in self.edge.servers if s.compromised)
            if n_edge >= 1 and self.atk_competence >= thr_ed:
                return True
        return False

    # ====================== Observation ======================
    def _observe(self) -> np.ndarray:
        if self.controlled == "attacker":
            return self._observe_attacker()
        return self._observe_defender()

    def _observe_attacker(self) -> np.ndarray:
        """État attaquant : scan IoT, scan Edge, services courants, n_cibles, t, history (Eq.1)."""
        ncibles = float((self.N - np.sum(self.scan_obs)) / max(1, self.N))
        tn = float(self.t / self.max_steps)
        hist = (self.atk_history.astype(np.float32) / max(1, self.atk_action_n))
        obs = np.concatenate([
            self.scan_obs,                  # N
            self.scan_edge,                 # NE
            self.svc_obs,                   # NSVC
            np.array([ncibles], np.float32),
            np.array([tn], np.float32),
            hist,                            # W
        ]).astype(np.float32)
        # clip
        return np.clip(obs, -1.0, 1.0)

    def _observe_defender(self) -> np.ndarray:
        """État défenseur : flow stats, honeypot mask, mtd mask, alerts, ressources, history (Eq.2)."""
        flow = self.sdn.get_flow_features()                      # NSW*4
        hp_e = self.deception.honeypot_mask_edge()               # NE
        mtd_i = self.deception.mtd_mask_iot()                     # N
        alerts = self.sdn.get_alert_vector()                     # NE
        cres = float(self.deception.resource_consumed())
        hist = (self.def_history.astype(np.float32) / max(1, self.def_action_n))
        obs = np.concatenate([
            flow, hp_e, mtd_i, alerts,
            np.array([cres], np.float32),
            hist,
        ]).astype(np.float32)
        return np.clip(obs, -1.0, 1.0)

    # ====================== Render ======================
    def render(self) -> None:
        print(f"[t={self.t}] R_atk={self.episode_reward_atk:.2f} "
              f"R_def={self.episode_reward_def:.2f} "
              f"comp_iot={sum(d.compromised for d in self.iot.devices)} "
              f"comp_edge={sum(s.compromised for s in self.edge.servers)} "
              f"alerts={self.sdn.alert_level}")
