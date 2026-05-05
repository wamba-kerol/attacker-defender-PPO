"""
Pont vers Mininet : permet d'instancier la topologie réelle et de
synchroniser quelques événements clés (mutation MTD, déploiement de
honeypot) avec le réseau émulé. Optionnel — non requis pour
l'entraînement, qui se déroule en simulation.

Usage typique :
    bridge = MininetBridge()
    if bridge.available():
        bridge.start_topology(num_iot=12, num_edge=3)
        bridge.apply_iot_mtd(iot_id=4, new_ip='10.0.0.45', new_port=4444)
"""
from __future__ import annotations
from typing import Optional
import shutil
import subprocess


class MininetBridge:
    """Bridge minimaliste : tente d'utiliser mininet/ryu si présents."""

    def __init__(self):
        self._mn = shutil.which("mn")
        self._ryu = shutil.which("ryu-manager")

    def available(self) -> bool:
        return self._mn is not None and self._ryu is not None

    def start_topology(self, num_iot: int = 12, num_edge: int = 3,
                       topo_path: str = "mininet_topo.py") -> Optional[subprocess.Popen]:
        """Lance la topologie Mininet en background. Demande sudo."""
        if not self.available():
            print("[MininetBridge] mininet/ryu non disponibles, simulation seulement.")
            return None
        cmd = ["sudo", "python3", topo_path,
               "--iot", str(num_iot), "--edge", str(num_edge)]
        print(f"[MininetBridge] launching: {' '.join(cmd)}")
        return subprocess.Popen(cmd)

    def apply_iot_mtd(self, iot_id: int, new_ip: str, new_port: int) -> None:
        """Pousse une règle Flow-Mod via Ryu REST (port par défaut 8080)."""
        # En pratique, on enverrait une requête HTTP à ryu.app.ofctl_rest.
        # Stub : on log seulement.
        print(f"[MininetBridge] MTD IoT {iot_id} -> ip={new_ip}, port={new_port}")

    def apply_edge_mtd(self, edge_id: int, new_ip: str, new_port: int) -> None:
        print(f"[MininetBridge] MTD Edge {edge_id} -> ip={new_ip}, port={new_port}")

    def deploy_honeypot(self, target: str, idx: int) -> None:
        print(f"[MininetBridge] Honeypot {target}[{idx}] activé")
