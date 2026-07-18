"""
Exemple d'utilisation du MininetBridge depuis le code Python (hors entraînement).
Ce script :
  1. vérifie que mininet/ryu sont disponibles ;
  2. lance la topologie en background ;
  3. simule l'application d'une mutation MTD côté contrôleur Ryu.

NB : ce module sert de point de départ pour synchroniser de vraies actions
SDN avec les décisions du défenseur PPO. L'entraînement lui-même se déroule
en simulation pure pour la vitesse et la stabilité.
"""
from __future__ import annotations
import time
from envs.mininet_bridge import MininetBridge


def main():
    bridge = MininetBridge(num_iot=100, num_edge=20, num_ap=10)
    if not bridge.available():
        print("Mininet/Ryu non installés sur cette machine.")
        return

    print("Démarrage de la topologie Mininet (sudo requis)...")
    proc = bridge.start_topology(num_iot=12, num_edge=3,
                                 topo_path="mininet_topo.py")
    if proc is None:
        return

    try:
        time.sleep(5)
        print("\nApplication d'une mutation MTD sur IoT[3]...")
        bridge.apply_iot_mtd(iot_id=3, new_ip="10.30.0.99", new_port=4242)

        time.sleep(2)
        print("Déploiement d'un honeypot sur Edge[1]...")
        bridge.deploy_honeypot("edge", 1)
        time.sleep(2)
    finally:
        proc.terminate()
        proc.wait()
        print("Topologie arrêtée.")


if __name__ == "__main__":
    main()
