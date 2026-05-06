#!/usr/bin/env python3
"""
Topologie Mininet — Edge-SDN-v4

Architecture :
  3 switches core (s1, s2, s3) reliés en chaîne avec liens croisés
  (s1-s2, s2-s3, s1-s3) pour éviter les coupures de chemin.

  Les points d'accès (ap1..ap5) sont des switches OVS, PAS des hôtes.
  Chaque AP est connecté à son switch core (round-robin) et les IoT
  y sont rattachés directement — le forwarding L2 fonctionne sans
  configuration supplémentaire.

  Tous les hôtes partagent le même sous-réseau 10.0.0.0/8 (/8) pour
  éviter tout besoin de routage inter-segments.

  Adressage :
    Edge   : 10.10.<i>.1/8
    IoT    : 10.30.<i//8>.<(i%8)+1>/8
    Attaquant : 10.99.0.1/8

Lancer Ryu AVANT ce script (terminal séparé) :
    ryu-manager ryu.app.simple_switch_13 ryu.app.ofctl_rest

Puis :
    sudo python3 mininet_topo.py --iot 12 --edge 3 --ap 5

Sans Ryu (mode autonome OVSController) :
    sudo python3 mininet_topo.py --no-ryu
"""
from __future__ import annotations
import argparse
import time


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
        print("Mininet non installe. Installez-le : sudo apt install mininet")
        return

    setLogLevel("info")

    if use_remote:
        print(f"[mininet] Controleur Ryu distant : {controller_ip}:{controller_port}")
        ctrl_class = RemoteController
        ctrl_kwargs = dict(ip=controller_ip, port=controller_port)
    else:
        print("[mininet] OVSController integre (mode sans Ryu)")
        ctrl_class = OVSController
        ctrl_kwargs = {}

    net = Mininet(controller=ctrl_class, switch=OVSSwitch, link=TCLink)
    c0 = net.addController("c0", controller=ctrl_class, **ctrl_kwargs)

    # ── Switches core (un par serveur Edge) ───────────────────────────
    # Reliés en topologie maillée partielle (chaque switch connecté aux
    # deux autres) pour garantir un chemin entre tous les segments.
    core = []
    for i in range(num_edge):
        s = net.addSwitch(f"s{i+1}", protocols="OpenFlow13")
        core.append(s)

    # Liens inter-switches : maillage complet
    for i in range(len(core)):
        for j in range(i + 1, len(core)):
            net.addLink(core[i], core[j], bw=1000, delay="1ms")

    # ── Serveurs Edge ─────────────────────────────────────────────────
    for i in range(num_edge):
        h = net.addHost(f"edge{i+1}", ip=f"10.10.{i}.1/8")
        net.addLink(h, core[i], bw=1000, delay="1ms")

    # ── Switches d'accès (remplacent les hôtes AP) ────────────────────
    # Les APs sont des OVSSwitch, PAS des hôtes Linux.
    # Un hôte Linux ne fait pas de forwarding L2 — les paquets IoT
    # seraient bloqués si les APs étaient des hôtes.
    ap_switches = []
    for i in range(num_ap):
        ap = net.addSwitch(f"ap{i+1}", protocols="OpenFlow13")
        ap_switches.append(ap)
        # Chaque AP est relié à son switch core (distribution round-robin)
        net.addLink(ap, core[i % num_edge], bw=100, delay="2ms")

    # ── Nœuds IoT ─────────────────────────────────────────────────────
    for i in range(num_iot):
        iot = net.addHost(
            f"iot{i+1}",
            ip=f"10.30.{i // 8}.{(i % 8) + 1}/8"
        )
        # Chaque IoT se connecte à un AP switch (round-robin)
        net.addLink(iot, ap_switches[i % num_ap], bw=10, delay="5ms")

    # ── Attaquant ─────────────────────────────────────────────────────
    attacker = net.addHost("attacker", ip="10.99.0.1/8")
    net.addLink(attacker, ap_switches[0], bw=20, delay="3ms")

    # ── Démarrage ─────────────────────────────────────────────────────
    print("[mininet] Demarrage du reseau...")
    net.start()

    # Attente plus longue avec Ryu : le controleur doit apprendre
    # les MACs de tous les switches (core + AP) avant le pingAll.
    wait = 6 if use_remote else 3
    print(f"[mininet] Attente connexion au controleur ({wait} s)...")
    time.sleep(wait)

    # Premier pingAll : permet à simple_switch_13 d'apprendre les MACs.
    # Un second pingAll confirme que toutes les règles sont en place.
    print("[mininet] Passage 1/2 — apprentissage des MACs...")
    net.pingAll(timeout="2")

    print("[mininet] Passage 2/2 — verification de la connectivite...")
    loss = net.pingAll(timeout="2")

    if loss == 0.0:
        print("[mininet] OK — Tous les equipements communiquent correctement !")
    else:
        print(f"[mininet] ECHEC — Perte de paquets : {loss:.1f}%")
        if use_remote:
            print("          Verifiez que Ryu tourne : "
                  "ryu-manager ryu.app.simple_switch_13 ryu.app.ofctl_rest")
        else:
            print("          Relancez avec --no-ryu pour le mode autonome.")

    print("\n[mininet] Shell interactif — 'pingall' pour retester, 'exit' pour quitter.")
    CLI(net)
    net.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Topologie Mininet Edge-SDN v4")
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
