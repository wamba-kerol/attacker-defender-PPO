#!/usr/bin/env python3
"""
Topologie Mininet pour la démo : reproduit l'architecture du rapport
(3 switches OpenFlow, 3 serveurs Edge, points d'accès, noeuds IoT).

CORRECTIONS apportées :
  1. Tous les hôtes partagent le même sous-réseau (10.0.0.0/8) avec des
     adresses /8 pour permettre la communication inter-segments sans
     routage explicite.
  2. Fallback vers OVSController (learning switch intégré) si Ryu est
     absent — le pingall fonctionne même sans Ryu démarré.
  3. L'hôte "attacker" est placé dans le même espace d'adressage.
  4. La méthode net.pingAll() est appelée automatiquement au démarrage
     pour confirmer la connectivité.

Lancer Ryu d'abord (recommandé, dans le venv) :
    source ryu-env/bin/activate
    ryu-manager ryu.app.simple_switch_13

Puis dans un autre terminal :
    sudo python3 mininet_topo.py --iot 12 --edge 3 --ap 5

Ou sans Ryu (mode autonome avec OVSController) :
    sudo python3 mininet_topo.py --no-ryu
"""
from __future__ import annotations
import argparse


def build_topo(num_iot: int = 12, num_edge: int = 3, num_ap: int = 5,
               controller_ip: str = "127.0.0.1", controller_port: int = 6633,
               use_remote: bool = True):
    try:
        from mininet.net import Mininet
        from mininet.node import RemoteController, OVSController, OVSSwitch
        from mininet.cli import CLI
        from mininet.log import setLogLevel
        from mininet.link import TCLink
    except ImportError:
        print("Mininet non installe. Installez-le pour utiliser cette topologie.")
        return

    setLogLevel("info")

    if use_remote:
        print(f"[mininet] Utilisation du controleur Ryu distant ({controller_ip}:{controller_port})")
        ctrl_class = RemoteController
        ctrl_kwargs = dict(ip=controller_ip, port=controller_port)
    else:
        print("[mininet] Utilisation du controleur OVS integre (mode autonome sans Ryu)")
        ctrl_class = OVSController
        ctrl_kwargs = {}

    net = Mininet(controller=ctrl_class, switch=OVSSwitch, link=TCLink)
    net.addController("c0", controller=ctrl_class, **ctrl_kwargs)

    # Switches
    switches = []
    for i in range(num_edge):
        s = net.addSwitch(f"s{i+1}", protocols="OpenFlow13")
        switches.append(s)
    for i in range(len(switches) - 1):
        net.addLink(switches[i], switches[i + 1])

    # CORRECTION : masque /8 unifie sur 10.0.0.0/8
    # Ancien code : /24 et /16 = sous-reseaux isoles = pingall KO
    # Nouveau code : /8 = tous les hotes dans le meme super-reseau

    # Serveurs edge : 10.10.x.1/8
    edge_hosts = []
    for i in range(num_edge):
        h = net.addHost(f"edge{i+1}", ip=f"10.10.{i}.1/8")
        edge_hosts.append(h)
        net.addLink(h, switches[i])

    # Points d'acces : 10.20.x.1/8
    ap_hosts = []
    for i in range(num_ap):
        ap = net.addHost(f"ap{i+1}", ip=f"10.20.{i}.1/8")
        ap_hosts.append(ap)
        net.addLink(ap, switches[i % num_edge], bw=50, delay="2ms")

    # Noeuds IoT : 10.30.x.y/8
    for i in range(num_iot):
        iot = net.addHost(f"iot{i+1}", ip=f"10.30.{i // 8}.{(i % 8) + 1}/8")
        net.addLink(iot, ap_hosts[i % num_ap], bw=10, delay="5ms")

    # Attaquant : 10.99.0.1/8  (meme espace d'adressage)
    attacker = net.addHost("attacker", ip="10.99.0.1/8")
    net.addLink(attacker, ap_hosts[0], bw=20, delay="3ms")

    print("[mininet] Demarrage du reseau...")
    net.start()

    import time
    print("[mininet] Attente de la connexion des switches au controleur (3 s)...")
    time.sleep(3)

    print("[mininet] Test de connectivite automatique (pingAll)...")
    loss = net.pingAll()
    if loss == 0.0:
        print("[mininet] OK - Tous les equipements communiquent correctement !")
    else:
        print(f"[mininet] ECHEC - Perte de paquets : {loss:.1f}%")
        print("          Verifiez que Ryu est actif, ou relancez avec --no-ryu")

    print("\n[mininet] Entrez 'pingall' pour retester, 'exit' pour quitter.")
    CLI(net)
    net.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Topologie Mininet Edge-SDN")
    p.add_argument("--iot",  type=int, default=12)
    p.add_argument("--edge", type=int, default=3)
    p.add_argument("--ap",   type=int, default=5)
    p.add_argument("--controller-ip",   default="127.0.0.1")
    p.add_argument("--controller-port", type=int, default=6633)
    p.add_argument("--no-ryu", action="store_true",
                   help="Utiliser OVSController integre (sans Ryu)")
    args = p.parse_args()

    build_topo(
        num_iot=args.iot,
        num_edge=args.edge,
        num_ap=args.ap,
        controller_ip=args.controller_ip,
        controller_port=args.controller_port,
        use_remote=not args.no_ryu,
    )
