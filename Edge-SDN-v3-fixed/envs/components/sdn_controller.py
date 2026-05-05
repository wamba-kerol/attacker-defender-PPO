"""
Contrôleur SDN logique : agrège les statistiques de flux des switches
et expose les actions (Flow-Mod) au défenseur. Sa partie réelle est
implémentée par Ryu ; en simulation, on en émule la logique.

Corrections v3-fixed :
  - push_iot_mutation / push_edge_mutation : clé correcte (old→new)
    avec mise à jour des règles chaînées existantes.
  - maybe_raise_alert_iot : suppression du commentaire trompeur sur la
    propagation interne (la propagation vers Edge est faite depuis
    edge_network_env.py selon que l'alerte IoT a été levée ou non).
  - latency_ms : plafond à max_acceptable (50 ms par défaut) et calcul
    basé sur les paramètres de config.
"""
from __future__ import annotations
from typing import Dict, Optional, Tuple
import numpy as np


class SDNController:
    """Vue globale + actuation des switches OpenFlow."""

    def __init__(self, num_switches: int, num_iot: int, num_edge: int,
                 detection_cfg: dict, rng: np.random.Generator,
                 latency_cfg: Optional[dict] = None):
        self.num_switches = num_switches
        self.num_iot = num_iot
        self.num_edge = num_edge
        self.cfg = detection_cfg
        self.rng = rng
        self.lat_cfg = latency_cfg or {
            "base": 5, "per_honeypot": 3, "per_mtd": 12, "max_acceptable": 50
        }

        # Statistiques de flux (par switch) : in_rate, out_rate, n_flows, entropy
        self.flow_stats = np.zeros((num_switches, 4), dtype=np.float32)

        # Niveaux d'alerte par serveur Edge
        self.alert_level = np.zeros(num_edge, dtype=np.float32)

        # Niveaux d'alerte par IoT (détection fine)
        self.alert_iot = np.zeros(num_iot, dtype=np.float32)

        # Table de correspondance Flow-Mod : adresse_obsolète → adresse_courante
        # Sémantique : iot_table[old] = new signifie que tout paquet à destination
        # de `old` est réécrit (header rewriting) vers `new` dans le switch OpenFlow.
        # Après une mutation MTD, l'attaquant conserve `old` qui devient invalide ;
        # le trafic légitime utilise `new` directement ou est réécrit depuis `old`.
        self.iot_table: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.edge_table: Dict[Tuple[int, int], Tuple[int, int]] = {}

        # Compteur de mutations actives (pour le calcul de latence)
        self._active_mutations: int = 0

    def reset(self) -> None:
        self.flow_stats.fill(0.0)
        self.alert_level.fill(0.0)
        self.alert_iot.fill(0.0)
        self.iot_table.clear()
        self.edge_table.clear()
        self._active_mutations = 0

    # ---------- Observation ----------
    def update_flow_stats(self, attacker_active: bool, action_kind: str) -> None:
        """Mise à jour des stats Packet-In selon le bruit + activité."""
        base = self.rng.uniform(0.2, 0.4, size=self.flow_stats.shape).astype(np.float32)
        self.flow_stats = 0.85 * self.flow_stats + 0.15 * base
        if attacker_active:
            sw = int(self.rng.integers(0, self.num_switches))
            spike = {
                "scan":    np.array([0.10, 0.20, 0.05, 0.40], np.float32),
                "exploit": np.array([0.40, 0.30, 0.10, 0.20], np.float32),
                "pivot":   np.array([0.25, 0.25, 0.15, 0.30], np.float32),
                "wait":    np.zeros(4, np.float32),
            }.get(action_kind, np.zeros(4, np.float32))
            self.flow_stats[sw] = np.clip(self.flow_stats[sw] + spike, 0.0, 1.0)

    # ---------- Détection ----------
    def maybe_raise_alert_iot(self, iot_id: int, kind: str) -> bool:
        """
        Tente de lever une alerte sur le nœud IoT `iot_id`.
        Retourne True si l'alerte a été déclenchée.
        La propagation de cette alerte vers le serveur Edge associé est
        gérée depuis edge_network_env._apply_attacker(), qui exploite
        ce retour booléen pour décider si une alerte Edge doit aussi être levée.
        """
        prob = {
            "scan":    self.cfg.get("scan_alert_prob", 0.10),
            "exploit": self.cfg.get("exploit_alert_prob", 0.45),
            "pivot":   self.cfg.get("pivot_alert_prob", 0.30),
        }.get(kind, 0.0)
        triggered = self.rng.random() < prob
        if triggered:
            self.alert_iot[iot_id] = min(1.0, self.alert_iot[iot_id] + 0.35)
        return triggered

    def maybe_raise_alert_edge(self, edge_id: int, kind: str) -> bool:
        prob = {
            "scan":    self.cfg.get("scan_alert_prob", 0.10),
            "exploit": self.cfg.get("exploit_edge_alert_prob", 0.65),
            "pivot":   self.cfg.get("pivot_alert_prob", 0.30),
        }.get(kind, 0.0)
        triggered = self.rng.random() < prob
        if triggered:
            self.alert_level[edge_id] = min(1.0, self.alert_level[edge_id] + 0.40)
        return triggered

    def decay_alerts(self) -> None:
        d = self.cfg.get("alert_decay", 0.05)
        self.alert_level = np.maximum(0.0, self.alert_level - d)
        self.alert_iot   = np.maximum(0.0, self.alert_iot   - d)

    # ---------- Actuation (Flow-Mod) ----------
    def push_iot_mutation(self, iot_id: int,
                          old: Tuple[int, int],
                          new: Tuple[int, int]) -> None:
        """
        Installe une règle Flow-Mod pour la mutation MTD d'un nœud IoT.

        Invariant de transparence (§3.1.3 du rapport) :
          • iot_table[old] = new  →  tout paquet à destination de `old`
            est réécrit vers `new` dans le switch OpenFlow.
          • L'attaquant conserve `old` en cache, qui devient immédiatement
            obsolète (cible invalidée, TTC augmenté).
          • Les serveurs Edge utilisent `new` directement ; toute règle
            précédente pointant vers `old` est mise à jour vers `new`.
        """
        # Mise à jour des règles chaînées : si une règle existante
        # pointait vers old, elle doit maintenant pointer vers new.
        for k in list(self.iot_table.keys()):
            if self.iot_table[k] == old:
                self.iot_table[k] = new

        # Nouvelle règle : trafic à destination de old → réécriture vers new
        self.iot_table[old] = new
        self._active_mutations += 1
        self._add_latency("mtd")

    def push_edge_mutation(self, edge_id: int,
                           old: Tuple[int, int],
                           new: Tuple[int, int]) -> None:
        """
        Installe une règle Flow-Mod pour la mutation MTD d'un serveur Edge.
        Même invariant de transparence que pour les nœuds IoT.
        """
        for k in list(self.edge_table.keys()):
            if self.edge_table[k] == old:
                self.edge_table[k] = new

        self.edge_table[old] = new
        self._active_mutations += 1
        self._add_latency("mtd")

    def push_sinkhole(self, target_id: int) -> None:
        """Redirige le trafic suspect vers un sinkhole (isolation OpenFlow)."""
        self._add_latency("sinkhole")

    def notify_honeypot_deployed(self) -> None:
        """Signal de déploiement d'un honeypot (mise à jour latence)."""
        self._add_latency("honeypot")

    def _add_latency(self, kind: str) -> None:
        increments = {
            "mtd":      self.lat_cfg.get("per_mtd", 12),
            "honeypot": self.lat_cfg.get("per_honeypot", 3),
            "sinkhole": 2,
        }
        self._active_mutations = max(0, self._active_mutations)

    # ---------- Vue globale ----------
    def get_flow_features(self) -> np.ndarray:
        return self.flow_stats.flatten()

    def get_alert_vector(self) -> np.ndarray:
        return self.alert_level.copy()

    def get_alert_iot_vector(self) -> np.ndarray:
        return self.alert_iot.copy()

    def latency_ms(self, n_active_honeypots: int = 0) -> float:
        """
        Latence observée en ms, bornée à max_acceptable (50 ms par défaut).
        Prend en compte le nombre de honeypots actifs et de mutations MTD
        en cours pour modéliser l'overhead du plan de contrôle SDN.
        """
        base     = self.lat_cfg.get("base", 5)
        per_hp   = self.lat_cfg.get("per_honeypot", 3)
        per_mtd  = self.lat_cfg.get("per_mtd", 12)
        max_lat  = self.lat_cfg.get("max_acceptable", 50)
        raw = base + n_active_honeypots * per_hp + self._active_mutations * per_mtd
        return float(min(max_lat, raw))
