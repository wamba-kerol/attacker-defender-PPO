"""
IoT devices : modèle simplifié représentant les nœuds contraints.
Chaque device porte un ensemble de vulnérabilités et un état réseau (IP/port)
qui peut être muté par le contrôleur SDN (MTD).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np


@dataclass
class IoTDevice:
    node_id: int
    ip: int                  # adresse IP encodée (entier dans 10.0.0.0/8)
    port: int                # port d'écoute principal
    services: np.ndarray     # vecteur binaire des services exposés
    vulns: np.ndarray        # vecteur binaire des vulnérabilités présentes
    edge_id: int             # serveur Edge auquel il est rattaché
    # États dynamiques
    compromised: bool = False
    is_honeypot: bool = False
    mutation_count: int = 0
    last_seen: int = 0       # tick où l'attaquant a vu cette IP/port
    real_ip: int = 0         # garde l'IP réelle (table SDN)
    real_port: int = 0

    def mutate(self, kind: str = "ip") -> None:
        """Mutation MTD : change l'IP ou le port. Le SDN garde la correspondance."""
        if kind == "ip":
            self.ip = (self.ip + np.random.randint(1, 250)) % (1 << 24)
        elif kind == "port":
            self.port = 1024 + np.random.randint(0, 64500)
        self.mutation_count += 1


class IoTPool:
    """Collection de noeuds IoT du réseau."""

    def __init__(self, num_nodes: int, num_services: int,
                 vuln_probs: Dict[str, float], num_edge: int, rng: np.random.Generator):
        self.rng = rng
        self.num_services = num_services
        self.devices: List[IoTDevice] = []
        for i in range(num_nodes):
            services = (rng.random(num_services) < 0.6).astype(np.int8)
            services[0] = 1  # au moins un service actif
            vulns = np.array([
                rng.random() < vuln_probs.get("weak_auth", 0.5),
                rng.random() < vuln_probs.get("open_port", 0.4),
                rng.random() < vuln_probs.get("fw_outdated", 0.3),
            ], dtype=np.int8)
            ip = int(rng.integers(1, (1 << 24)))
            port = int(rng.integers(1024, 65000))
            edge_id = int(i % num_edge)
            d = IoTDevice(
                node_id=i, ip=ip, port=port, services=services,
                vulns=vulns, edge_id=edge_id, real_ip=ip, real_port=port
            )
            self.devices.append(d)

    def __len__(self) -> int:
        return len(self.devices)

    def __getitem__(self, i: int) -> IoTDevice:
        return self.devices[i]

    def reset(self) -> None:
        for d in self.devices:
            d.compromised = False
            d.is_honeypot = False
            d.mutation_count = 0
            d.last_seen = 0
            d.ip = d.real_ip
            d.port = d.real_port
