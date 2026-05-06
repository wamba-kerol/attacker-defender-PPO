"""
Moteur de déception : déploie / retire les honeypots, intercepte
l'attaquant lorsqu'il cible une cible piégée et coordonne la mise
en oeuvre des mutations MTD via le contrôleur SDN.
"""
from __future__ import annotations
from typing import List, Optional, Tuple
import numpy as np

from envs.components.iot_devices import IoTPool
from envs.components.edge_servers import EdgePool
from envs.components.sdn_controller import SDNController
from core.mtd_strategies import MTDStrategy


class DeceptionEngine:
    def __init__(self, iot_pool: IoTPool, edge_pool: EdgePool,
                 sdn: SDNController, rng: np.random.Generator,
                 effect_iot: float = 0.75, effect_edge: float = 0.85,
                 mtd_effect_iot: float = 0.90, mtd_effect_edge: float = 0.85):
        self.iot = iot_pool
        self.edge = edge_pool
        self.sdn = sdn
        self.rng = rng

        # Probabilités de capture / invalidation
        self.eff_hp_iot = effect_iot
        self.eff_hp_edge = effect_edge
        self.eff_mtd_iot = mtd_effect_iot
        self.eff_mtd_edge = mtd_effect_edge

        # Compteurs métriques
        self.honeypot_hits = 0
        self.mtd_invalidations = 0
        self.honeypots_active_iot = np.zeros(len(iot_pool), dtype=np.int8)
        self.honeypots_active_edge = np.zeros(len(edge_pool), dtype=np.int8)
        self.mtd_active_iot = np.zeros(len(iot_pool), dtype=np.int8)
        self.mtd_active_edge = np.zeros(len(edge_pool), dtype=np.int8)

    def reset(self) -> None:
        self.honeypot_hits = 0
        self.mtd_invalidations = 0
        self.honeypots_active_iot.fill(0)
        self.honeypots_active_edge.fill(0)
        self.mtd_active_iot.fill(0)
        self.mtd_active_edge.fill(0)

    # -------- Honeypots --------
    def deploy_honeypot_iot(self, idx: int) -> bool:
        if 0 <= idx < len(self.iot) and not self.honeypots_active_iot[idx]:
            self.honeypots_active_iot[idx] = 1
            self.iot[idx].is_honeypot = True
            return True
        return False

    def deploy_honeypot_edge(self, idx: int) -> bool:
        if 0 <= idx < len(self.edge) and not self.honeypots_active_edge[idx]:
            srv = self.edge[idx]
            if srv.free_capacity >= 0.10:
                self.honeypots_active_edge[idx] = 1
                srv.is_honeypot = True
                srv.consumed += 0.10
                return True
        return False

    # -------- MTD --------
    def trigger_mtd_iot(self, idx: int) -> bool:
        if 0 <= idx < len(self.iot):
            d = self.iot[idx]
            kind = MTDStrategy.choose_kind(self.sdn.alert_iot[idx], self.rng)
            old, new = MTDStrategy.apply_iot(d, kind)
            self.sdn.push_iot_mutation(idx, old, new)
            self.mtd_active_iot[idx] = 1
            self.mtd_invalidations += 1
            return True
        return False

    def trigger_mtd_edge(self, idx: int) -> bool:
        if 0 <= idx < len(self.edge):
            srv = self.edge[idx]
            kind = MTDStrategy.choose_kind(self.sdn.alert_level[idx], self.rng)
            old, new = MTDStrategy.apply_edge(srv, kind)
            self.sdn.push_edge_mutation(idx, old, new)
            self.mtd_active_edge[idx] = 1
            self.mtd_invalidations += 1
            return True
        return False

    # -------- Interception attaque --------
    def check_iot_interaction(self, iot_id: int) -> Tuple[bool, bool]:
        """Retourne (caught_by_honeypot, mtd_invalidated)."""
        if not (0 <= iot_id < len(self.iot)):
            return False, False
        d = self.iot[iot_id]
        # Honeypot
        if self.honeypots_active_iot[iot_id]:
            if self.rng.random() < self.eff_hp_iot:
                self.honeypot_hits += 1
                return True, False
        # MTD : si actif, l'IP cartographiée par l'attaquant est obsolète
        if self.mtd_active_iot[iot_id]:
            if self.rng.random() < self.eff_mtd_iot:
                self.mtd_active_iot[iot_id] = 0  # consume effect
                return False, True
        return False, False

    def check_edge_interaction(self, edge_id: int) -> Tuple[bool, bool]:
        if not (0 <= edge_id < len(self.edge)):
            return False, False
        if self.honeypots_active_edge[edge_id]:
            if self.rng.random() < self.eff_hp_edge:
                self.honeypot_hits += 1
                return True, False
        if self.mtd_active_edge[edge_id]:
            if self.rng.random() < self.eff_mtd_edge:
                self.mtd_active_edge[edge_id] = 0
                return False, True
        return False, False

    # -------- Vues observation --------
    def honeypot_mask_edge(self) -> np.ndarray:
        return self.honeypots_active_edge.astype(np.float32)

    def mtd_mask_iot(self) -> np.ndarray:
        return self.mtd_active_iot.astype(np.float32)

    def resource_consumed(self) -> float:
        return float(np.mean([s.consumed for s in self.edge.servers]))
