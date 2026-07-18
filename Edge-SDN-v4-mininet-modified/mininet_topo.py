#!/usr/bin/env python3
"""
Topologie Mininet — Edge-SDN-v4

Architecture :
  3 switches core (s1, s2, s3) reliés en chaîne
  (s1-s2, s2-s3) pour garantir une topologie L2 sans boucle.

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
from functools import partial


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

    # HFSC conserve les limites bw/delay sans générer les warnings HTB "quantum too big".
    link_cls = partial(TCLink, use_hfsc=True)
    net = Mininet(
        controller=ctrl_class,
        switch=OVSSwitch,
        link=link_cls,
        autoStaticArp=True,   # réduit les pertes initiales liées à la découverte ARP
    )
    c0 = net.addController("c0", controller=ctrl_class, **ctrl_kwargs)

    # ── Switches core (un par serveur Edge) ───────────────────────────
    # Reliés en chaîne (s1-s2-s3), topologie sans boucle L2.
    #
    # IMPORTANT — fail_mode='standalone' :
    #   En mode 'secure' (défaut), OVS se reconnecte en boucle si le
    #   contrôleur ne répond pas immédiatement (ex. pendant un flush
    #   de Flow-Mods), ce qui génère des "DPSET: Multiple connections".
    #   En mode 'standalone', OVS passe en L2-learning autonome pendant
    #   la déconnexion → pas de reconnexion intempestive.
    core = []
    for i in range(num_edge):
        core_dpid = f"{i + 1:016x}"
        s = net.addSwitch(
            f"s{i+1}",
            dpid=core_dpid,
            protocols="OpenFlow13",
            failMode="standalone",          # ← évite les reconnexions en boucle
        )
        core.append(s)

    # Liens inter-switches : chaîne (sans boucle L2)
    for i in range(max(0, len(core) - 1)):
        net.addLink(core[i], core[i + 1], bw=1000, delay="1ms")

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
        # DPID explicite pour éviter la collision avec s1/s2/s3
        # (ex: ap1 ne doit pas réutiliser dpid=1).
        ap_dpid = f"{0x100 + i + 1:016x}"
        ap = net.addSwitch(
            f"ap{i+1}",
            dpid=ap_dpid,
            protocols="OpenFlow13",
            failMode="standalone",          # ← même raison que les switches core
        )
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

    # ── Réduire la fréquence de reconnexion OVS ───────────────────────
    # Par défaut OVS envoie des "echo request" toutes les 5 secondes et
    # tente de se reconnecter immédiatement. On allonge ces timers pour
    # éviter les rafales de "DPSET: Multiple connections" pendant les
    # resets d'épisodes RL (qui flushent les flows via l'API REST).
    import subprocess as _sp
    all_switches = [f"s{i+1}" for i in range(num_edge)] + \
                   [f"ap{i+1}" for i in range(num_ap)]
    for sw_name in all_switches:
        try:
            # inactivity_probe=60s  : délai avant de tester la connexion
            # controller_burst_limit=25 : limite les reconnexions rapides
            _sp.run(
                ["ovs-vsctl", "set", "Controller", sw_name,
                 "inactivity_probe=60000",     # ms → 60 secondes
                 "max_backoff=30000"],          # ms → backoff max 30 s
                capture_output=True, timeout=5
            )
        except Exception:
            pass  # non-fatal : le réseau fonctionne quand même

    # Attente plus longue avec Ryu : le contrôleur doit attacher tous les datapaths.
    wait = 6 if use_remote else 3
    print(f"[mininet] Attente connexion au controleur ({wait} s)...")
    time.sleep(wait)
    if use_remote:
        net.waitConnected(timeout=20, delay=0.5)

    # Convergence : on répète pingAll jusqu'à 0% de perte (ou max 8 essais).
    # Objectif : éviter toute perte visible juste après le lancement.
    loss = 100.0
    max_attempts = 8
    for attempt in range(1, max_attempts + 1):
        print(f"[mininet] Verification connectivite ({attempt}/{max_attempts})...")
        loss = net.pingAll(timeout="2")
        if loss == 0.0:
            break
        time.sleep(1.0)

    if loss == 0.0:
        print("[mininet] OK — Tous les equipements communiquent correctement !")
    else:
        print(f"[mininet] ECHEC — Perte de paquets persistante : {loss:.1f}%")
        if use_remote:
            print("          Verifiez que Ryu tourne : "
                  "ryu-manager ryu.app.simple_switch_13 ryu.app.ofctl_rest")
        else:
            print("          Relancez avec --no-ryu pour le mode autonome.")
        print("[mininet] Arrêt automatique : la connectivité doit être à 0% avant usage.")
        net.stop()
        return

    print("\n[mininet] Shell interactif — 'pingall' pour retester, 'exit' pour quitter.")
    CLI(net)
    net.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Topologie Mininet Edge-SDN v4")
    p.add_argument("--iot",  type=int, default=100)
    p.add_argument("--edge", type=int, default=20)
    p.add_argument("--ap",   type=int, default=10)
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
