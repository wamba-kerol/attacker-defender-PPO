#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Topologie Mininet SDN/Edge/IoT (32 nœuds) pilotée par le contrôleur Ryu de déception.

ORDRE DE LANCEMENT (trois terminaux) :
    1) Ryu      : ./scripts/start_ryu.sh                 (reste actif)
    2) Mininet  : sudo ./scripts/start_mininet.sh        (attend Ryu)
    3) Agents   : python3 train.py --backend ryu ...

Ce script :
  * attend que Ryu réponde (il ne le lance ni ne l'arrête jamais) ;
  * construit la topologie décrite par sdn_edge/topology.py (mêmes IP/MAC/DPID que
    l'environnement RL), avec les délais de liens (TCLink) ;
  * attend que tous les datapaths soient connectés à Ryu puis lui envoie le câblage
    (ports), à partir duquel Ryu installe un acheminement L2 proactif sans boucle ;
  * lance un trafic légitime de fond (chaque IoT -> son serveur Edge) ;
  * expose un agent RPC JSON (127.0.0.1:9091) utilisé par l'entraînement pour faire
    émettre de vrais paquets à l'hôte `attacker` et mesurer le trafic légitime ;
  * reste actif (Ctrl-C pour arrêter) ; option --cli pour la console Mininet.
"""
from __future__ import print_function

import argparse
import json
import os
import random
import re
import signal
import socketserver
import subprocess
import sys
import threading
import time
from functools import partial

try:
    from urllib.request import Request, urlopen
except ImportError:  # pragma: no cover
    from urllib2 import Request, urlopen

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sdn_edge.topology import TopologySpec  # noqa: E402


def log(msg):
    print("[mininet] " + msg, flush=True)


def http(method, url, body=None, timeout=5.0):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    req.get_method = lambda: method
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def wait_for_ryu(rest, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            h = http("GET", rest + "/deception/health", timeout=2)
            if h.get("status") == "ok":
                return h
        except Exception:
            pass
        log("en attente de Ryu sur %s ... (lancez scripts/start_ryu.sh)" % rest)
        time.sleep(2)
    raise SystemExit("Ryu ne répond pas sur %s — abandon (Ryu n'est pas touché)." % rest)


def build(spec, args):
    from mininet.link import TCLink
    from mininet.net import Mininet
    from mininet.node import OVSSwitch, RemoteController

    sw_cls = partial(OVSSwitch, protocols="OpenFlow13", failMode="secure", datapath=args.datapath)
    link_cls = partial(TCLink, use_hfsc=True) if not args.no_tc else None
    net = Mininet(controller=None, switch=sw_cls, link=link_cls or None,
                  autoSetMacs=False, autoStaticArp=True, build=False)
    net.addController("c0", controller=RemoteController, ip=args.controller_ip, port=args.of_port)
    d, bw = spec.link_delays_ms, spec.link_bw_mbps

    def L(a, b, key):
        if args.no_tc:
            return net.addLink(a, b)
        return net.addLink(a, b, delay="%gms" % d[key], bw=bw[key])

    nodes = {}
    for s in spec.switches:
        nodes[s["name"]] = net.addSwitch(s["name"], dpid="%016x" % s["dpid"])
    for a in spec.aps:
        nodes[a["name"]] = net.addSwitch(a["name"], dpid="%016x" % a["dpid"])
    core = spec.switches[0]["name"]
    for s in spec.switches[1:]:
        L(nodes[core], nodes[s["name"]], "core_agg")
    for a in spec.aps:
        L(nodes[a["uplink"]], nodes[a["name"]], "agg_ap")
    hosts = [(n["name"], n["ip"], n["mac"], n["attach"], "ap_iot" if n["kind"] == "iot" else "agg_edge")
             for n in spec.nodes]
    hosts += [(h["name"], h["ip"], h["mac"], h["attach"], "agg_edge") for h in spec.honeypots]
    hosts += [(spec.sink["name"], spec.sink["ip"], spec.sink["mac"], spec.sink["attach"], "core_agg")]
    hosts += [(spec.attacker["name"], spec.attacker["ip"], spec.attacker["mac"], spec.attacker["attach"],
               "ap_attacker")]
    for name, ip, mac, attach, key in hosts:
        h = net.addHost(name, ip=ip + "/8", mac=mac)
        nodes[name] = h
        L(h, nodes[attach], key)
    net.build()
    return net, nodes


def wiring_of(net, spec):
    hosts, links = {}, []
    sw = {s.name: s for s in net.switches}
    for link in net.links:
        i1, i2 = link.intf1, link.intf2
        n1, n2 = i1.node, i2.node
        if n1.name in sw and n2.name in sw:
            links.append([int(n1.dpid, 16), n1.ports[i1], int(n2.dpid, 16), n2.ports[i2]])
        else:
            h, hi, s, si = (n1, i1, n2, i2) if n2.name in sw else (n2, i2, n1, i1)
            hosts[h.name] = dict(ip=h.IP(), mac=h.MAC(), dpid=int(s.dpid, 16), port=s.ports[si])
    return dict(hosts=hosts, links=links, sink=dict(ip=spec.sink["ip"], mac=spec.sink["mac"]))


# ======================================================================
#  Agent RPC
# ======================================================================
RTT_RE = re.compile(r"time[=<]([\d.]+)\s*ms")


class Agent(object):
    def __init__(self, net, spec):
        self.net, self.spec = net, spec
        self.att = net.get(spec.attacker["name"])
        self.lock = threading.Lock()

    def _ping(self, host, dst, timeout):
        p = host.popen(["ping", "-n", "-c", "1", "-W", "1", dst],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            out, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            return False, None
        out = out.decode(errors="replace") if isinstance(out, bytes) else out
        m = RTT_RE.search(out or "")
        return p.returncode == 0, (float(m.group(1)) if m else None)

    def handle(self, req):
        cmd = req.get("cmd")
        if cmd == "info":
            return dict(ok=True, signature=self.spec.signature(), total_nodes=self.spec.total_nodes,
                        hosts=len(self.net.hosts), switches=len(self.net.switches))
        if cmd == "ping":
            return dict(ok=True, t=time.time())
        if cmd == "probe":
            ok, rtt = self._ping(self.att, req["dst"], float(req.get("timeout", 0.25)))
            return dict(ok=True, reachable=ok, rtt_ms=rtt)
        if cmd == "flush_arp":
            self.att.popen(["ip", "neigh", "flush", "all"]).wait()
            return dict(ok=True)
        if cmd == "legit":
            k = int(req.get("pairs", 4))
            iots = [n for n in self.spec.nodes if n["kind"] == "iot"]
            chosen = random.sample(iots, min(k, len(iots)))
            res = []
            threads = []

            def one(n):
                h = self.net.get(n["name"])
                edge = self.spec.nodes[n["home_edge"]]
                res.append(self._ping(h, edge["ip"], 1.5))
            for n in chosen:
                t = threading.Thread(target=one, args=(n,))
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
            rtts = [r for ok, r in res if ok and r is not None]
            loss = 1.0 - (sum(1 for ok, _ in res if ok) / float(len(res) or 1))
            return dict(ok=True, loss=loss, rtt_ms=(sum(rtts) / len(rtts)) if rtts else None, n=len(res))
        return dict(ok=False, error="commande inconnue %r" % cmd)


def serve_rpc(agent, port):
    class H(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                for line in self.rfile:
                    try:
                        resp = agent.handle(json.loads(line))
                    except Exception as e:
                        resp = dict(ok=False, error="%s: %s" % (type(e).__name__, e))
                    self.wfile.write(json.dumps(resp).encode() + b"\n")
                    self.wfile.flush()
            except ConnectionResetError:
                return

    class S(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = S(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    ap = argparse.ArgumentParser(description="Topologie Mininet du cadre de déception")
    ap.add_argument("--switches", type=int, default=4)
    ap.add_argument("--edge", type=int, default=4)
    ap.add_argument("--ap", type=int, default=4)
    ap.add_argument("--iot", type=int, default=20)
    ap.add_argument("--attacker-ap", type=int, default=0)
    ap.add_argument("--wifi-delay-ms", type=float, default=15.0)
    ap.add_argument("--controller-ip", default="127.0.0.1")
    ap.add_argument("--of-port", type=int, default=6633)
    ap.add_argument("--rest", default="http://127.0.0.1:8080")
    ap.add_argument("--rpc-port", type=int, default=9091)
    ap.add_argument("--datapath", choices=["kernel", "user"], default="kernel",
                    help="user = datapath OVS en espace utilisateur (conteneurs sans module noyau)")
    ap.add_argument("--no-tc", action="store_true", help="liens sans délai/débit (TCLink désactivé)")
    ap.add_argument("--no-bg-traffic", action="store_true")
    ap.add_argument("--cli", action="store_true", help="ouvrir la console Mininet")
    ap.add_argument("--ryu-wait", type=float, default=120.0)
    args = ap.parse_args()

    if os.geteuid() != 0:
        raise SystemExit("Mininet doit être lancé en root : sudo python3 mininet/topology.py")
    from mininet.cli import CLI
    from mininet.log import setLogLevel
    setLogLevel("warning")

    spec = TopologySpec(num_switches=args.switches, num_edge=args.edge, num_ap=args.ap,
                        num_iot=args.iot, attacker_ap=args.attacker_ap,
                        link_delays_ms=dict(ap_iot=args.wifi_delay_ms))
    log("topologie : %d switches + %d Edge + %d AP + %d IoT = %d nœuds (+ %d leurres, puits, attaquant)"
        % (spec.num_switches, spec.num_edge, spec.num_ap, spec.num_iot, spec.total_nodes,
           len(spec.honeypots)))
    wait_for_ryu(args.rest, args.ryu_wait)
    log("Ryu répond sur %s" % args.rest)

    net, nodes = build(spec, args)
    stop = threading.Event()
    srv = None
    try:
        net.start()
        expected = {d["dpid"] for d in spec.datapaths}
        t0 = time.time()
        while True:
            h = http("GET", args.rest + "/deception/health")
            if expected <= set(h.get("datapaths", [])):
                break
            if time.time() - t0 > 60:
                raise SystemExit("datapaths non connectés à Ryu : %s"
                                 % sorted(expected - set(h.get("datapaths", []))))
            time.sleep(0.5)
        log("%d datapaths connectés à Ryu" % len(expected))
        r = http("POST", args.rest + "/deception/wiring", wiring_of(net, spec), timeout=30)
        log("câblage envoyé à Ryu : %s" % r)
        # désactiver IPv6 (bruit) dans les hôtes
        for h in net.hosts:
            h.cmd("sysctl -qw net.ipv6.conf.all.disable_ipv6=1 net.ipv6.conf.default.disable_ipv6=1")
        time.sleep(1.0)
        # contrôle de connectivité légitime
        agent = Agent(net, spec)
        chk = agent.handle(dict(cmd="legit", pairs=len([n for n in spec.nodes if n["kind"] == "iot"])))
        log("trafic légitime IoT -> Edge : perte %.0f %%, RTT moyen %s ms"
            % (100 * chk["loss"], "%.1f" % chk["rtt_ms"] if chk["rtt_ms"] else "-"))
        if not args.no_bg_traffic:
            for n in spec.nodes:
                if n["kind"] == "iot":
                    edge = spec.nodes[n["home_edge"]]
                    net.get(n["name"]).cmd("ping -q -i 1 %s > /dev/null 2>&1 &" % edge["ip"])
            log("trafic de fond lancé (chaque IoT -> son Edge, 1 paquet/s)")
        srv = serve_rpc(agent, args.rpc_port)
        log("agent RPC prêt sur 127.0.0.1:%d — vous pouvez lancer l'entraînement :" % args.rpc_port)
        log("    python3 train.py --backend ryu --scenario iot")
        if args.cli:
            CLI(net)
        else:
            signal.signal(signal.SIGTERM, lambda *a: stop.set())
            log("Mininet reste actif. Ctrl-C pour arrêter.")
            while not stop.is_set():
                stop.wait(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        log("arrêt de Mininet (Ryu reste actif)")
        if srv is not None:
            srv.shutdown()
        for h in net.hosts:
            h.cmd("kill %ping 2>/dev/null")
        net.stop()


if __name__ == "__main__":
    main()
