"""
Jeu stochastique à deux agents G = (S, A_atk, A_def, T, R_atk, R_def, γ)  (Eq. 2).

Ce module contient UNIQUEMENT la dynamique du jeu (transitions, récompenses,
observations, masques). Les effets réseau (Flow-Mod, réécriture d'adresses,
redirection vers les leurres, mesure de latence, statistiques OpenFlow) sont
délégués à un *backend* :
    * SimBackend        : modèle analytique (rapide, pour les 10 graines, ablations…)
    * RyuMininetBackend : vrai réseau Mininet piloté par l'application Ryu.

Ordre d'un pas (Algorithme 1, lignes 6-14) :
    1. l'attaquant agit          -> game.attacker_act(a_atk)
    2. le contrôleur collecte les statistiques et met à jour a_alert
    3. le défenseur agit         -> game.defender_act([a_def])
    4. récompenses Eq. (8) et (11) -> game.end_step()
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import enforce_scenario_constraints
from .topology import TopologySpec, vip_for

ATK_TYPES = ("scan", "exploit", "pivot", "wait")
DEF_TYPES = ("honeypot", "mtd", "observe")


@dataclass
class EpisodeStats:
    atk_counts: Dict[str, int] = field(default_factory=lambda: {k: 0 for k in ATK_TYPES})
    def_counts: Dict[str, int] = field(default_factory=lambda: {k: 0 for k in DEF_TYPES})
    honeypot_captures: int = 0
    mtd_invalidations: int = 0
    sessions_dropped: int = 0
    footholds: int = 0
    detections: int = 0
    false_positives: int = 0
    reflex_actions: int = 0
    new_info: int = 0
    latency_ms: List[float] = field(default_factory=list)
    reconfig_ms: List[float] = field(default_factory=list)
    reconfig_e2e_ms: List[float] = field(default_factory=list)
    reset_ms: List[float] = field(default_factory=list)
    resources: List[float] = field(default_factory=list)
    max_alert: float = 0.0
    legit_loss: List[float] = field(default_factory=list)
    legit_rtt_ms: List[float] = field(default_factory=list)
    probe_consistent: int = 0
    probe_total: int = 0
    real_stale_hits: int = 0
    real_honeypot_hits: int = 0


class DeceptionGame:
    """État complet du jeu et des deux agents."""

    def __init__(self, cfg: Dict[str, Any], backend, seed: int = 0):
        enforce_scenario_constraints(cfg)
        self.cfg = cfg
        self.backend = backend
        net = cfg["network"]
        self.spec = TopologySpec.from_config(net)
        self.N = self.spec.n_nodes
        self.NI = self.spec.num_iot
        self.NE = self.spec.num_edge
        self.Ndp = self.spec.n_datapaths
        self.Nsvc = int(net.get("num_services", 4))
        self.w = int(net.get("history_window", 5))
        self.target = cfg["scenario"]["target"]          # "iot" | "edge"
        self.horizon = float(cfg["scenario"]["horizon_s"])
        self.dur = cfg["action_duration_s"]
        self.det = cfg["detection"]
        self.thr = cfg["thresholds"]
        self.rw = cfg["rewards"]
        self.atk_cfg = cfg["attack"]
        self.dfn = cfg["defense"]
        self.levers = set(self.dfn.get("levers", ["honeypot", "mtd"]))
        self.beta_events = set(self.rw.get("beta_events", ["foothold"]))
        self.thr_mode = self.thr.get("mode", "reflex")
        self.rng = np.random.default_rng(seed)

        # --- espaces d'actions -------------------------------------------------
        N = self.N
        self.pairs: List[Tuple[int, int]] = [(i, j) for i in range(N) for j in range(i + 1, N)]
        self.n_atk_actions = 2 * N + len(self.pairs) + 1             # Eq. (7)
        assert self.n_atk_actions == 2 * N + N * (N - 1) // 2 + 1
        self.n_def_actions = self.NE + N + 1                          # Eq. (10)

        # --- topologie fixe (identique à chaque reset) -----------------------
        lay = np.random.default_rng(int(net.get("layout_seed", 7)))
        self.kind = np.array([n["kind"] for n in self.spec.nodes])
        self.is_edge = self.kind == "edge"
        self.home_edge = np.array([n["home_edge"] for n in self.spec.nodes])
        self.vulnerable = np.zeros(N, dtype=bool)
        nvul = int(round(self.atk_cfg["vulnerable_fraction_iot"] * self.NI))
        self.vulnerable[lay.choice(self.NI, size=nvul, replace=False)] = True
        self.vulnerable[self.NI:] = True        # chaque Edge expose une surface (probabilité faible ou non)
        self.p_exploit = np.where(self.is_edge, self.atk_cfg["p_exploit_edge"],
                                  np.where(self.vulnerable, self.atk_cfg["p_exploit_iot"], 0.0))
        # services ouverts (jamais tous ouverts sur un vrai nœud : ce motif = empreinte du leurre)
        self.services = np.zeros((N, self.Nsvc), dtype=np.float32)
        for i in range(N):
            k = int(lay.integers(1, self.Nsvc))
            self.services[i, lay.choice(self.Nsvc, size=k, replace=False)] = 1.0
        self.segment_alert_idx = {e: [e] + self.spec.segment_of_edge(e) for e in self.spec.edge_ids()}
        self.path_dp = [self.spec.path_datapaths(i) for i in range(N)]
        self.base_rtt = np.array([self.spec.path_rtt_ms(i) for i in self.spec.iot_ids()])

        self.atk_obs_dim = 3 * N + self.Nsvc + 2 + self.w * (len(ATK_TYPES) + N)
        self.def_obs_dim = 4 * self.Ndp + self.NE + N + N + 1 + 1 + self.w * (len(DEF_TYPES) + N)
        self.episode = 0
        self.reset()

    # ======================================================================
    #  Décodage des actions
    # ======================================================================
    def decode_atk(self, a: int) -> Tuple[str, int, int]:
        N = self.N
        a = int(a)
        if a < N:
            return "scan", a, -1
        if a < 2 * N:
            return "exploit", a - N, -1
        if a < 2 * N + len(self.pairs):
            i, j = self.pairs[a - 2 * N]
            return "pivot", i, j
        return "wait", -1, -1

    def decode_def(self, a: int) -> Tuple[str, int]:
        a = int(a)
        if a < self.NE:
            return "honeypot", self.NI + a
        if a < self.NE + self.N:
            return "mtd", a - self.NE
        return "observe", -1

    def encode_def(self, kind: str, node: int = -1) -> int:
        if kind == "honeypot":
            return node - self.NI
        if kind == "mtd":
            return self.NE + node
        return self.NE + self.N

    # ======================================================================
    #  Reset (Algorithme 1, ligne 4 : topologie ré-émulée, T_MTD vidée)
    # ======================================================================
    def reset(self) -> None:
        N = self.N
        self.t = 0.0
        self.steps = 0
        self.done = False
        self.success = False
        self.ttc = self.horizon
        self.version = np.zeros(N, dtype=np.int64)
        self.vip_token = self.rng.integers(0, 250, size=N)
        self.vips = [vip_for(i, int(self.vip_token[i])) for i in range(N)]
        # connaissance de l'attaquant
        self.known = -np.ones(N, dtype=np.int64)       # version d'adresse cartographiée
        self.known_vip: List[Optional[str]] = [None] * N
        self.oscan = np.zeros(N, dtype=np.float32)
        self.ofp = np.zeros(N, dtype=np.float32)       # empreinte de leurre observée
        self.believed = np.zeros(N, dtype=bool)        # sessions que l'attaquant croit actives
        self.comp = np.zeros(N, dtype=bool)            # compromissions réelles
        self.attempted = np.zeros(N, dtype=bool)
        self.last_target = -1
        self.flagged_attacker = False
        self.atk_hist: deque = deque([(-1, -1)] * self.w, maxlen=self.w)
        # défenseur
        self.alert = np.zeros(N, dtype=np.float32)
        self._prev_alert = np.zeros(N, dtype=np.float32)
        self.hp_until = np.full(self.NE, -1.0)
        self.mtd_until = np.full(N, -1.0)
        self.def_hist: deque = deque([(-1, -1)] * self.w, maxlen=self.w)
        self.activity = np.zeros((self.Ndp, 3), dtype=np.float32)
        self.flow = np.zeros((self.Ndp, 4), dtype=np.float32)
        self.stats = EpisodeStats()
        self._step_atk_reward = 0.0
        self._step_def_cost = 0.0
        self._step_new_info = False
        self._step_success = False
        self._reconfig_this_step: List[float] = []
        info = self.backend.reset(self) or {}
        self._absorb_backend_info(info)
        self.flow = self.backend.flow_features(self)
        self.episode += 1

    # ======================================================================
    #  Utilitaires
    # ======================================================================
    def hp_active(self, node: int) -> bool:
        return bool(self.is_edge[node] and self.hp_until[node - self.NI] > self.t)

    def mtd_active_vec(self) -> np.ndarray:
        return (self.mtd_until > self.t).astype(np.float32)

    def hp_active_vec(self) -> np.ndarray:
        return (self.hp_until > self.t).astype(np.float32)

    def resources(self) -> float:
        r = self.dfn["resource_honeypot"] * self.hp_active_vec().sum() + \
            self.dfn["resource_mtd"] * self.mtd_active_vec().sum()
        return float(min(1.0, r))

    def _detect(self, p: float, *nodes: int) -> None:
        p = min(1.0, p * float(self.det.get("false_negative_scale", 1.0)))
        if self.rng.random() < p:
            self.stats.detections += 1
            for n in nodes:
                self.alert[n] = min(1.0, self.alert[n] + self.det["alert_increment"])

    def _info(self, event: str) -> None:
        if event in self.beta_events:
            self._step_new_info = True

    def _redirected(self, node: int, src: int = -1) -> bool:
        """Le contrôleur redirige vers le leurre les flux *suspects* : une source déjà
        signalée (attaquant capturé une fois, ou nœud source au-dessus de τalert)
        est redirigée systématiquement ; une source inconnue avec probabilité p_capture."""
        if not self.hp_active(node):
            return False
        flagged = self.flagged_attacker if src < 0 else bool(self.alert[src] >= self.thr["tau_alert"])
        if flagged and self.dfn.get("sticky_redirect", True):
            return True
        return self.rng.random() < self.dfn["p_capture"]

    def _capture(self, node: int, *also: int) -> None:
        self.stats.honeypot_captures += 1
        if not also:
            self.flagged_attacker = True
        self.alert[node] = 1.0                       # leurre : alerte dès qu'il est touché
        for n in also:
            self.alert[n] = min(1.0, self.alert[n] + self.det["alert_increment"])
        if self.rng.random() < self.dfn["p_fingerprint"]:
            self.ofp[node] = 1.0

    def _stale(self, node: int) -> None:
        """L'attaquant vise une adresse retirée : invalidation MTD."""
        self.stats.mtd_invalidations += 1
        self.oscan[node] = 0.0
        self.known[node] = -1
        self.ofp[node] = 0.0
        self.alert[node] = min(1.0, self.alert[node] + self.det.get("stale_hit_alert", 0.0))

    def _add_activity(self, node: int, kind: str, extra_dp: Sequence[int] = ()) -> None:
        mag = {"scan": 0.3, "exploit": 1.0, "pivot": 0.8}.get(kind, 0.0)
        col = {"scan": 0, "exploit": 1, "pivot": 2}.get(kind, 0)
        for d in list(self.path_dp[node]) + list(extra_dp):
            self.activity[d, col] += mag

    def _probe(self, node: int, expected: bool, addr: Optional[str] = None) -> None:
        vip = addr or self.known_vip[node] or self.vips[node]
        res = self.backend.probe(self, node, vip, expected)
        if res is not None:
            self.stats.probe_total += 1
            self.stats.probe_consistent += int(bool(res) == bool(expected))

    # ======================================================================
    #  Attaquant (Eq. 6 et 8)
    # ======================================================================
    def attacker_act(self, a: int) -> None:
        kind, i, j = self.decode_atk(a)
        self.stats.atk_counts[kind] += 1
        self.activity[:] = 0.0
        self._step_new_info = False
        self._step_success = False
        A = self.atk_cfg
        dt = float(self.dur[kind])

        if kind == "scan":
            self.last_target = i
            if self._redirected(i):                       # le leurre répond au scan
                if self.oscan[i] == 0:
                    self._info("discovery" if self.version[i] == 0 else "rediscovery")
                self.oscan[i] = 1.0
                self.known[i] = self.version[i]
                self.known_vip[i] = self.vips[i]
                self._capture(i)
            elif self.known[i] == self.version[i]:
                pass                                       # déjà cartographié, rien de neuf
            else:
                p_find = A["p_scan_found"] if self.version[i] == 0 else A["p_rediscover"]
                if self.rng.random() < p_find:
                    self.oscan[i] = 1.0
                    self.known[i] = self.version[i]
                    self.known_vip[i] = self.vips[i]
                    self.ofp[i] = 0.0
                    self._info("discovery" if self.version[i] == 0 else "rediscovery")
                else:
                    self.oscan[i] = 0.0
            self._detect(self.det["p_scan"], i)
            self._add_activity(i, "scan")
            if self.oscan[i]:
                self._probe(i, expected=True, addr=self.vips[i])
            else:
                # balayage infructueux : l'attaquant sonde une adresse du bloc qui n'est pas la bonne
                tok = int(self.vip_token[i])
                self._probe(i, expected=False, addr=vip_for(i, (tok + 1 + int(self.rng.integers(0, 248))) % 250))

        elif kind == "exploit":
            self.last_target = i
            self.attempted[i] = True
            if self.known[i] != self.version[i]:
                self._stale(i)
                self._probe(i, expected=False)
            elif self._redirected(i):
                self._capture(i)
                self._detect(self.det["p_exploit_edge"], i)
            else:
                if self.rng.random() < self.p_exploit[i]:
                    self.comp[i] = True
                    self.believed[i] = True
                    self.stats.footholds += 1
                    self._info("foothold")
                    if self.is_edge[i]:
                        self._step_success = True
                p = self.det["p_exploit_edge"] if self.is_edge[i] else self.det["p_exploit_iot"]
                self._detect(p, i)
                self._probe(i, expected=True)
            self._add_activity(i, "exploit")

        elif kind == "pivot":
            src, dst = (i, j) if self.believed[i] else (j, i)
            self.last_target = dst
            self.attempted[dst] = True
            if not self.comp[src]:
                # session C2 perdue (mutation du nœud compromis) : l'attaquant le découvre
                self.believed[src] = False
                self._stale(src)
            elif self.is_edge[dst] and self._redirected(dst, src):
                self._capture(dst, src)
            else:
                if self.is_edge[dst]:
                    if self.target == "iot" and dst == self.home_edge[src] and not self.is_edge[src]:
                        p = A["p_exfil"]
                    else:
                        p = A["p_pivot_edge"]
                    if self.rng.random() < p:
                        self._step_success = True
                        self.comp[dst] = True
                        self.believed[dst] = True
                else:
                    p = A["p_pivot_lateral"] * (1.0 if self.vulnerable[dst] else 0.3)
                    if self.rng.random() < p:
                        self.comp[dst] = True
                        self.believed[dst] = True
                        self.oscan[dst] = 1.0
                        self.known[dst] = self.version[dst]
                        self.known_vip[dst] = self.vips[dst]
                        self.stats.footholds += 1
                        self._info("foothold")
                self._detect(self.det["p_pivot"], src, dst)
            self._add_activity(dst, "pivot", extra_dp=self.path_dp[src])

        # wait : aucune action réseau
        self.atk_hist.append((ATK_TYPES.index(kind), self.last_target if kind != "wait" else -1))
        self.t += dt
        self.steps += 1

        # alertes parasites (IDS imparfait, Q8)
        fp = float(self.det.get("false_positive_rate", 0.0))
        if fp > 0 and self.rng.random() < fp:
            n = int(self.rng.integers(0, self.N))
            self.alert[n] = min(1.0, self.alert[n] + self.det["alert_increment"])
            self.stats.false_positives += 1

        # Algorithme 1 ligne 7 : le contrôleur collecte les statistiques de flux
        self.flow = self.backend.flow_features(self)
        self.stats.max_alert = max(self.stats.max_alert, float(self.alert.max()))

    # ======================================================================
    #  Défenseur (Eq. 10 et 11)
    # ======================================================================
    def def_mask(self) -> np.ndarray:
        m = np.zeros(self.n_def_actions, dtype=bool)
        m[-1] = True                                       # observe
        gate = self.thr_mode == "mask"
        ta, tc = self.thr["tau_alert"], self.thr["tau_crit"]
        if "honeypot" in self.levers:
            for e in self.spec.edge_ids():
                lvl = self.alert[self.segment_alert_idx[e]].max()
                m[e - self.NI] = (not gate) or lvl >= ta
        if "mtd" in self.levers:
            if gate:
                m[self.NE:self.NE + self.N] = self.alert >= tc
            else:
                m[self.NE:self.NE + self.N] = True
        return m

    def defender_act(self, actions: Sequence[int], enforce_mask: bool = True,
                     hp_ttl: Optional[float] = None) -> None:
        """Applique une liste d'actions défensives (le PPO en émet une ; la baseline
        statique peut en émettre plusieurs au même instant)."""
        mask = self.def_mask() if enforce_mask else None
        for a in actions:
            kind, node = self.decode_def(a)
            if mask is not None and not mask[int(a)]:
                kind, node = "observe", -1
            if kind in ("honeypot", "mtd") and kind not in self.levers:
                kind, node = "observe", -1
            self.stats.def_counts[kind] += 1
            if kind == "honeypot":
                e = node - self.NI
                ttl = float(hp_ttl if hp_ttl is not None else self.dfn["honeypot_ttl_s"])
                self.hp_until[e] = self.t + ttl
                lat = self.backend.honeypot(self, node, ttl)
                self._absorb_latency(lat)
                self._step_def_cost += self.rw["def_action_cost"]
            elif kind == "mtd":
                old = self.vips[node]
                self.version[node] += 1
                tok = int(self.vip_token[node])
                new_tok = int(self.rng.integers(0, 249))
                tok = new_tok if new_tok < tok else new_tok + 1       # adresse fraîche ≠ actuelle
                self.vip_token[node] = tok
                self.vips[node] = vip_for(node, tok)
                if self.comp[node] and self.rng.random() < self.atk_cfg["p_session_drop"]:
                    self.comp[node] = False
                    self.stats.sessions_dropped += 1
                self.mtd_until[node] = self.t + float(self.dfn["mtd_active_s"])
                lat = self.backend.mtd(self, node, old, self.vips[node])
                self._absorb_latency(lat)
                self._step_def_cost += self.rw["def_action_cost"]
            self.def_hist.append((DEF_TYPES.index(kind), node))

    def reflex_step(self) -> None:
        """Réponse graduée de l'Algorithme 1 (l. 9-13), déclenchée au franchissement
        montant d'un seuil : a_alert(i) >= τcrit -> mtd(i) ; sinon >= τalert -> honeypot
        sur le serveur Edge du segment de i. Les actions réflexes sont facturées c(a_t)."""
        if self.thr_mode != "reflex":
            self._prev_alert = self.alert.copy()
            return
        ta, tc = self.thr["tau_alert"], self.thr["tau_crit"]
        prev = self._prev_alert
        acts = []
        for i in range(self.N):
            if "mtd" in self.levers and self.alert[i] >= tc > prev[i]:
                if self.mtd_until[i] <= self.t:
                    acts.append(self.encode_def("mtd", i))
            elif "honeypot" in self.levers and self.alert[i] >= ta > prev[i]:
                e = int(self.home_edge[i])
                if not self.hp_active(e):
                    acts.append(self.encode_def("honeypot", e))
        if acts:
            self.stats.reflex_actions += len(acts)
            self.defender_act(sorted(set(acts)), enforce_mask=False)
        self._prev_alert = self.alert.copy()

    def _absorb_latency(self, lat: Optional[Dict[str, float]]) -> None:
        if not lat:
            return
        if "controller_ms" in lat:
            self.stats.reconfig_ms.append(float(lat["controller_ms"]))
        if "e2e_ms" in lat:
            self.stats.reconfig_e2e_ms.append(float(lat["e2e_ms"]))

    def _absorb_backend_info(self, info: Dict[str, Any]) -> None:
        lat = info.get("latency") or {}
        if "controller_ms" in lat:
            self.stats.reset_ms.append(float(lat["controller_ms"]))

    # ======================================================================
    #  Fin de pas : récompenses (8) et (11), terminaison
    # ======================================================================
    def end_step(self) -> Tuple[float, float]:
        rw = self.rw
        r_atk = -rw["delta"]
        if self._step_new_info:
            r_atk += rw["beta"]
            self.stats.new_info += 1
        if self._step_success:
            r_atk += rw["alpha"]
            self.success = True
            self.done = True
            self.ttc = self.t
            r_def = rw["def_breach_penalty"]
        else:
            r_def = rw["def_step_gain"]
        r_def -= self._step_def_cost
        self._step_def_cost = 0.0
        # décroissance des alertes
        dt = float(self.dur[ATK_TYPES[self.atk_hist[-1][0]]])
        self.alert = np.maximum(0.0, self.alert - self.det["alert_decay_per_s"] * dt).astype(np.float32)
        # overhead : ressources + latence (mesurées ou modélisées par le backend)
        self.stats.resources.append(self.resources())
        lat = self.backend.dataplane_latency(self)
        if lat is not None:
            self.stats.latency_ms.append(float(lat))
        legit = self.backend.legit_check(self)
        if legit:
            self.stats.legit_loss.append(float(legit.get("loss", 0.0)))
            if legit.get("rtt_ms") is not None:
                self.stats.legit_rtt_ms.append(float(legit["rtt_ms"]))
        if self.t >= self.horizon and not self.done:
            self.done = True
            self.ttc = self.horizon
        return r_atk, r_def

    # ======================================================================
    #  Observations (Eq. 5 et 9) et masques
    # ======================================================================
    def _hist_vec(self, hist: deque, ntypes: int) -> np.ndarray:
        out = np.zeros((self.w, ntypes + self.N), dtype=np.float32)
        for k, (ty, tgt) in enumerate(hist):
            if ty >= 0:
                out[k, ty] = 1.0
            if tgt >= 0:
                out[k, ntypes + tgt] = 1.0
        return out.ravel()

    def atk_obs(self) -> np.ndarray:
        oresp = np.zeros(self.Nsvc, dtype=np.float32)
        lt = self.last_target
        if lt >= 0 and self.oscan[lt] > 0:
            oresp = np.ones(self.Nsvc, dtype=np.float32) if self.ofp[lt] > 0 else self.services[lt]
        ntgt = np.array([1.0 - self.attempted.mean()], dtype=np.float32)
        tep = np.array([min(1.0, self.t / self.horizon)], dtype=np.float32)
        return np.concatenate([self.oscan, self.ofp, self.believed.astype(np.float32),
                               oresp, ntgt, tep, self._hist_vec(self.atk_hist, len(ATK_TYPES))])

    def def_obs(self) -> np.ndarray:
        tep = np.array([min(1.0, self.t / self.horizon)], dtype=np.float32)
        hp_left = np.clip((self.hp_until - self.t) / float(self.dfn["honeypot_ttl_s"]), 0.0, 1.0)
        mtd_left = np.clip((self.mtd_until - self.t) / float(self.dfn["mtd_active_s"]), 0.0, 1.0)
        return np.concatenate([np.clip(self.flow.ravel(), 0.0, 3.0).astype(np.float32),
                               hp_left.astype(np.float32), mtd_left.astype(np.float32), self.alert.astype(np.float32),
                               np.array([self.resources()], dtype=np.float32), tep,
                               self._hist_vec(self.def_hist, len(DEF_TYPES))])

    def atk_mask(self) -> np.ndarray:
        N = self.N
        m = np.zeros(self.n_atk_actions, dtype=bool)
        m[:N] = True                                            # scan
        m[N:2 * N] = (self.oscan > 0) & ~self.believed          # exploit d'une cible cartographiée
        b = self.believed
        for k, (i, j) in enumerate(self.pairs):
            if b[i] == b[j]:
                continue
            src, dst = (i, j) if b[i] else (j, i)
            if self.is_edge[dst]:
                ok = (self.target == "edge") or dst == self.home_edge[src]
            else:
                ok = self.oscan[dst] > 0 and not self.is_edge[src]
            m[2 * N + k] = ok
        m[-1] = True                                            # wait
        return m

    # ======================================================================
    def episode_metrics(self) -> Dict[str, float]:
        s = self.stats
        n_atk = max(1, sum(s.atk_counts.values()))
        def mean(x):
            return float(np.mean(x)) if len(x) else float("nan")
        def mx(x):
            return float(np.max(x)) if len(x) else float("nan")
        out = dict(steps=self.steps, ttc=float(self.ttc), success=int(self.success),
                   defense_success=int(not self.success), sim_time=float(self.t),
                   honeypot_captures=s.honeypot_captures, mtd_invalidations=s.mtd_invalidations,
                   deception_events=s.honeypot_captures + s.mtd_invalidations,
                   deception_rate=(s.honeypot_captures + s.mtd_invalidations) / n_atk,
                   sessions_dropped=s.sessions_dropped, footholds=s.footholds,
                   detections=s.detections, false_positives=s.false_positives,
                   reflex_actions=s.reflex_actions,
                   new_info=s.new_info, max_alert=s.max_alert,
                   resources_mean=mean(s.resources), resources_max=mx(s.resources),
                   latency_ms_mean=mean(s.latency_ms), latency_ms_max=mx(s.latency_ms),
                   reconfig_ms_mean=mean(s.reconfig_ms), reconfig_ms_max=mx(s.reconfig_ms),
                   reconfig_e2e_ms_mean=mean(s.reconfig_e2e_ms), reset_ms=mean(s.reset_ms),
                   legit_loss=mean(s.legit_loss), legit_rtt_ms=mean(s.legit_rtt_ms),
                   probe_consistency=(s.probe_consistent / s.probe_total) if s.probe_total else float("nan"),
                   real_stale_hits=s.real_stale_hits, real_honeypot_hits=s.real_honeypot_hits)
        for k in ATK_TYPES:
            out[f"atk_{k}"] = s.atk_counts[k]
            out[f"atk_{k}_frac"] = s.atk_counts[k] / n_atk
        for k in DEF_TYPES:
            out[f"def_{k}"] = s.def_counts[k]
        return out
