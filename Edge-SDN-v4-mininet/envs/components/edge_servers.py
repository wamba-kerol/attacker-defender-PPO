"""
Edge servers : nœuds applicatifs concentrant les traitements de proximité
et stockant les données IoT agrégées. Cibles à haute valeur du scénario 2.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict
import numpy as np


@dataclass
class EdgeServer:
    server_id: int
    ip: int
    port: int
    services: np.ndarray
    vulns: np.ndarray
    capacity: float = 1.0          # ressource disponible [0,1]
    consumed: float = 0.0          # part consommée par leurres etc.
    db_size: float = 1.0           # volume de données IoT stockées
    is_honeypot: bool = False      # faux serveur Edge (déception)
    compromised: bool = False
    mutation_count: int = 0
    real_ip: int = 0
    real_port: int = 0

    @property
    def free_capacity(self) -> float:
        return max(0.0, self.capacity - self.consumed)

    def mutate(self, kind: str = "ip") -> None:
        if kind == "ip":
            self.ip = (self.ip + np.random.randint(1, 250)) % (1 << 24)
        elif kind == "port":
            self.port = 1024 + np.random.randint(0, 64500)
        self.mutation_count += 1


class EdgePool:
    """Collection des serveurs Edge."""

    def __init__(self, num_servers: int, num_services: int,
                 vuln_probs: Dict[str, float], rng: np.random.Generator):
        self.rng = rng
        self.servers: List[EdgeServer] = []
        for i in range(num_servers):
            services = (rng.random(num_services) < 0.8).astype(np.int8)
            services[0] = 1
            vulns = np.array([
                rng.random() < vuln_probs.get("weak_auth", 0.2),
                rng.random() < vuln_probs.get("open_port", 0.25),
                rng.random() < vuln_probs.get("fw_outdated", 0.15),
                rng.random() < vuln_probs.get("db_misconfig", 0.30),
            ], dtype=np.int8)
            ip = int(rng.integers(1, (1 << 24)))
            port = int(rng.integers(1024, 65000))
            s = EdgeServer(
                server_id=i, ip=ip, port=port, services=services, vulns=vulns,
                real_ip=ip, real_port=port
            )
            self.servers.append(s)

    def __len__(self) -> int:
        return len(self.servers)

    def __getitem__(self, i: int) -> EdgeServer:
        return self.servers[i]

    def reset(self) -> None:
        for s in self.servers:
            s.compromised = False
            s.is_honeypot = False
            s.mutation_count = 0
            s.consumed = 0.0
            s.ip = s.real_ip
            s.port = s.real_port
