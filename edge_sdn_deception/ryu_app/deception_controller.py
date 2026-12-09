# -*- coding: utf-8 -*-
"""
Application Ryu du cadre de déception (contrôleur = capteur ET actionneur, §3.1).

Lancement (venv Ryu, Python 3.8/3.9) :
    ryu-manager --ofp-tcp-listen-port 6633 --wsapi-port 8080 ryu_app/deception_controller.py

Pipeline OpenFlow 1.3 installé sur chaque datapath :
    table 0  ACCT       comptage par source (eth_src) -> entropie des sources, flux actifs
    table 1  DECEPTION  T_MTD : réécriture IP_fict <-> IP_réel (Eq. 1), adresses retirées
                        (drop), redirection vers les leurres, isolation, piège ARP des vIP
    table 2  FORWARD    acheminement L2 proactif calculé à partir du câblage (arbre,
                        donc sans boucle ni tempête de broadcast)

Invariant de transparence (§3.3) : le trafic légitime interne utilise les adresses
réelles et ne traverse aucune règle de déception ; seules les adresses virtuelles
(10.200.0.0/16) exposées à l'extérieur (10.99.0.0/16) sont réécrites.

Latence de reconfiguration (Reviewer 2, Q9) : chaque action renvoie `controller_ms`,
mesuré de la réception de la requête jusqu'à la réception des OFPBarrierReply de
TOUS les datapaths (traitement contrôleur + envoi des Flow-Mod + installation dans
les switches). Le client mesure en plus le temps de bout en bout (HTTP compris).

API REST (JSON) :
    GET  /deception/health
    POST /deception/wiring    {hosts:{name:{ip,mac,dpid,port}}, links:[[dpA,portA,dpB,portB]]}
    POST /deception/reset     {nodes:[{id,real_ip,mac,vip}], honeypots:{node:{ip,mac}}}
    POST /deception/mtd       {node, old_vip, new_vip}
    POST /deception/honeypot  {node, ttl}
    POST /deception/isolate   {src_ip, ttl}
    GET  /deception/stats
    GET  /deception/tmtd
"""
from __future__ import division

import json
import math
import time
from collections import defaultdict, deque

from ryu.app.wsgi import ControllerBase, WSGIApplication, route
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import (CONFIG_DISPATCHER, DEAD_DISPATCHER,
                                    MAIN_DISPATCHER, set_ev_cls)
from ryu.lib import hub
from ryu.lib.packet import arp, ethernet, ether_types, packet
from ryu.ofproto import ofproto_v1_3
from webob import Response

APP_NAME = "deception_app"
T_ACCT, T_DEC, T_FWD = 0, 1, 2

# cookies : KIND << 56 | node << 16
K_BASE, K_VIP_FWD, K_VIP_REV, K_STALE, K_HP_FWD, K_HP_REV, K_ISO, K_ARP, K_ACCT, K_L2 = range(1, 11)
KIND_MASK = 0xFF << 56
NODE_MASK = 0xFFFF << 16

EXT_NET = ("10.99.0.0", "255.255.0.0")
VIP_NET = ("10.200.0.0", "255.255.0.0")
STALE_TTL_S = 120
POLL_S = 0.5


def cookie(kind, node=0):
    return (kind << 56) | ((node & 0xFFFF) << 16)


class DeceptionController(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {"wsgi": WSGIApplication}

    def __init__(self, *args, **kwargs):
        super(DeceptionController, self).__init__(*args, **kwargs)
        kwargs["wsgi"].register(DeceptionRest, {APP_NAME: self})
        self.started = time.time()
        self.datapaths = {}
        self.wiring = None
        self.host_port = {}            # mac -> (dpid, port)
        self.fwd_port = {}             # (dpid, mac) -> port
        # T_MTD
        self.nodes = {}                # node -> {real_ip, mac}
        self.node_vip = {}             # node -> vip courant
        self.tmtd = {}                 # vip -> node (adresses courantes uniquement)
        self.honeypots = {}            # node -> {ip, mac}
        self.hp_expiry = {}            # node -> instant d'expiration
        # synchronisation barrier
        self.waiters = {}
        # statistiques
        self.port_prev = {}            # dpid -> (t, rx, tx)
        self.acct_prev = {}            # dpid -> {mac: bytes}
        self.dp_feat = defaultdict(lambda: dict(rx_Bps=0.0, tx_Bps=0.0, active_sources=0,
                                                src_entropy=0.0, n_flows=0))
        self.rule_counts = {}          # (dpid, cookie, match) -> packets (cumulatif par épisode)
        self.n_flowmods = 0
        self.last_latency = deque(maxlen=200)
        self.poll_thread = hub.spawn(self._poll_loop)

    # ==================================================================
    #  Connexion des datapaths
    # ==================================================================
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def on_features(self, ev):
        dp = ev.msg.datapath
        self.datapaths[dp.id] = dp
        self._install_base(dp)
        if self.wiring is not None:
            self._install_forwarding(dp)
            self._install_accounting(dp)
            self._install_vips(dp)
        self.logger.info("datapath %016x connecté (%d au total)", dp.id, len(self.datapaths))

    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def on_state(self, ev):
        dp = ev.datapath
        if ev.state == DEAD_DISPATCHER and dp.id in self.datapaths:
            del self.datapaths[dp.id]
            self.logger.warning("datapath %016x déconnecté", dp.id)
        elif ev.state == MAIN_DISPATCHER and dp.id is not None:
            self.datapaths[dp.id] = dp

    # ==================================================================
    #  Outils OpenFlow
    # ==================================================================
    def _mod(self, dp, table, prio, match, actions=None, goto=None, ck=0,
             hard=0, idle=0, flags=0):
        p, o = dp.ofproto_parser, dp.ofproto
        inst = []
        if actions:
            inst.append(p.OFPInstructionActions(o.OFPIT_APPLY_ACTIONS, actions))
        if goto is not None:
            inst.append(p.OFPInstructionGotoTable(goto))
        dp.send_msg(p.OFPFlowMod(datapath=dp, table_id=table, priority=prio, match=match,
                                 instructions=inst, cookie=ck, hard_timeout=hard,
                                 idle_timeout=idle, flags=flags))
        self.n_flowmods += 1

    def _del(self, dp, table, ck, mask):
        p, o = dp.ofproto_parser, dp.ofproto
        dp.send_msg(p.OFPFlowMod(datapath=dp, table_id=table, command=o.OFPFC_DELETE,
                                 out_port=o.OFPP_ANY, out_group=o.OFPG_ANY,
                                 cookie=ck, cookie_mask=mask, match=p.OFPMatch()))
        self.n_flowmods += 1

    def _barrier_all(self, timeout=2.0):
        evs = []
        for dp in list(self.datapaths.values()):
            req = dp.ofproto_parser.OFPBarrierRequest(dp)
            dp.set_xid(req)
            ev = hub.Event()
            self.waiters[(dp.id, req.xid)] = ev
            dp.send_msg(req)
            evs.append(((dp.id, req.xid), ev))
        ok = True
        deadline = time.time() + timeout
        for key, ev in evs:
            ok = ev.wait(max(0.0, deadline - time.time())) and ok
            self.waiters.pop(key, None)
        return ok

    @set_ev_cls(ofp_event.EventOFPBarrierReply, MAIN_DISPATCHER)
    def on_barrier(self, ev):
        key = (ev.msg.datapath.id, ev.msg.xid)
        w = self.waiters.get(key)
        if w is not None:
            w.set()

    # ==================================================================
    #  Règles de base
    # ==================================================================
    def _install_base(self, dp):
        p, o = dp.ofproto_parser, dp.ofproto
        for t in (T_ACCT, T_DEC, T_FWD):
            dp.send_msg(p.OFPFlowMod(datapath=dp, table_id=t, command=o.OFPFC_DELETE,
                                     out_port=o.OFPP_ANY, out_group=o.OFPG_ANY, match=p.OFPMatch()))
        # table 0 : IPv6 ignoré (bruit de Mininet), sinon -> table 1
        self._mod(dp, T_ACCT, 50, p.OFPMatch(eth_type=0x86DD), ck=cookie(K_BASE))
        self._mod(dp, T_ACCT, 0, p.OFPMatch(), goto=T_DEC, ck=cookie(K_BASE))
        # table 1 : piège ARP des adresses virtuelles -> contrôleur (proxy ARP de T_MTD)
        self._mod(dp, T_DEC, 100, p.OFPMatch(eth_type=ether_types.ETH_TYPE_ARP, arp_op=1, arp_tpa=VIP_NET),
                  actions=[p.OFPActionOutput(o.OFPP_CONTROLLER, o.OFPCML_NO_BUFFER)], ck=cookie(K_ARP))
        self._mod(dp, T_DEC, 0, p.OFPMatch(), goto=T_FWD, ck=cookie(K_BASE))
        # table 2 : broadcast -> flood (arbre), inconnu -> contrôleur
        self._mod(dp, T_FWD, 5, p.OFPMatch(eth_dst="ff:ff:ff:ff:ff:ff"),
                  actions=[p.OFPActionOutput(o.OFPP_FLOOD)], ck=cookie(K_BASE))
        self._mod(dp, T_FWD, 0, p.OFPMatch(),
                  actions=[p.OFPActionOutput(o.OFPP_CONTROLLER, 128)], ck=cookie(K_BASE))

    def _install_accounting(self, dp):
        p = dp.ofproto_parser
        for name, h in self.wiring["hosts"].items():
            self._mod(dp, T_ACCT, 10, p.OFPMatch(eth_src=h["mac"]), goto=T_DEC, ck=cookie(K_ACCT))

    def _compute_forwarding(self):
        """Port de sortie de chaque datapath vers chaque MAC (BFS sur l'arbre)."""
        adj = defaultdict(list)
        for a, pa, b, pb in self.wiring["links"]:
            adj[a].append((b, pa))
            adj[b].append((a, pb))
        dpids = set(adj.keys()) | {h["dpid"] for h in self.wiring["hosts"].values()}
        self.fwd_port = {}
        self.host_port = {}
        for name, h in self.wiring["hosts"].items():
            mac, hd, hp = h["mac"], h["dpid"], h["port"]
            self.host_port[mac] = (hd, hp)
            # BFS depuis le datapath de l'hôte : pour chaque voisin découvert, le port de
            # sortie est celui qui ramène vers le parent
            self.fwd_port[(hd, mac)] = hp
            seen = {hd}
            q = deque([hd])
            while q:
                u = q.popleft()
                for v, _port_u in adj[u]:
                    if v in seen:
                        continue
                    seen.add(v)
                    # port de v qui mène à u
                    back = [pv for (w, pv) in adj[v] if w == u]
                    if back:
                        self.fwd_port[(v, mac)] = back[0]
                    q.append(v)
        return dpids

    def _install_forwarding(self, dp):
        p = dp.ofproto_parser
        for (d, mac), port in self.fwd_port.items():
            if d == dp.id:
                self._mod(dp, T_FWD, 10, p.OFPMatch(eth_dst=mac),
                          actions=[p.OFPActionOutput(port)], ck=cookie(K_L2))

    # ==================================================================
    #  T_MTD : adresses virtuelles, mutations, leurres
    # ==================================================================
    def _vip_rules(self, dp, node, vip):
        p = dp.ofproto_parser
        n = self.nodes[node]
        self._mod(dp, T_DEC, 200, p.OFPMatch(eth_type=0x0800, ipv4_dst=vip),
                  actions=[p.OFPActionSetField(ipv4_dst=n["real_ip"]), p.OFPActionSetField(eth_dst=n["mac"])],
                  goto=T_FWD, ck=cookie(K_VIP_FWD, node))
        self._mod(dp, T_DEC, 200, p.OFPMatch(eth_type=0x0800, ipv4_src=n["real_ip"], ipv4_dst=EXT_NET),
                  actions=[p.OFPActionSetField(ipv4_src=vip)], goto=T_FWD, ck=cookie(K_VIP_REV, node))

    def _hp_rules(self, dp, node, vip, ttl):
        p, o = dp.ofproto_parser, dp.ofproto
        h, n = self.honeypots[node], self.nodes[node]
        self._mod(dp, T_DEC, 300, p.OFPMatch(eth_type=0x0800, ipv4_src=EXT_NET, ipv4_dst=vip),
                  actions=[p.OFPActionSetField(ipv4_dst=h["ip"]), p.OFPActionSetField(eth_dst=h["mac"])],
                  goto=T_FWD, ck=cookie(K_HP_FWD, node), hard=ttl, flags=o.OFPFF_SEND_FLOW_REM)
        self._mod(dp, T_DEC, 300, p.OFPMatch(eth_type=0x0800, ipv4_src=h["ip"], ipv4_dst=EXT_NET),
                  actions=[p.OFPActionSetField(ipv4_src=vip), p.OFPActionSetField(eth_src=n["mac"])],
                  goto=T_FWD, ck=cookie(K_HP_REV, node), hard=ttl)

    def _install_vips(self, dp):
        for node, vip in self.node_vip.items():
            self._vip_rules(dp, node, vip)

    def _delete_node_kind(self, node, *kinds):
        for dp in list(self.datapaths.values()):
            for k in kinds:
                self._del(dp, T_DEC, cookie(k, node), KIND_MASK | NODE_MASK)

    def do_reset(self, nodes, honeypots):
        t0 = time.time()
        self.nodes = {int(n["id"]): dict(real_ip=n["real_ip"], mac=n["mac"]) for n in nodes}
        self.node_vip = {int(n["id"]): n["vip"] for n in nodes}
        self.tmtd = {v: k for k, v in self.node_vip.items()}
        self.honeypots = {int(k): v for k, v in (honeypots or {}).items()}
        self.hp_expiry = {}
        self.rule_counts = {}
        for dp in list(self.datapaths.values()):
            for k in (K_VIP_FWD, K_VIP_REV, K_STALE, K_HP_FWD, K_HP_REV, K_ISO):
                self._del(dp, T_DEC, cookie(k), KIND_MASK)
            self._install_vips(dp)
        ok = self._barrier_all()
        return self._timing(t0, ok, "reset")

    def do_mtd(self, node, old_vip, new_vip):
        t0 = time.time()
        node = int(node)
        if node not in self.nodes:
            raise ValueError("nœud %d inconnu (reset manquant ?)" % node)
        old = self.node_vip.get(node, old_vip)
        self._delete_node_kind(node, K_VIP_FWD, K_VIP_REV)
        hp_left = self.hp_expiry.get(node, 0) - time.time()
        if hp_left > 0:
            self._delete_node_kind(node, K_HP_FWD, K_HP_REV)
        self.tmtd.pop(old, None)
        self.node_vip[node] = new_vip
        self.tmtd[new_vip] = node
        p = None
        for dp in list(self.datapaths.values()):
            p = dp.ofproto_parser
            self._vip_rules(dp, node, new_vip)
            # l'ancienne adresse devient un piège : tout paquet y est compté puis jeté
            self._mod(dp, T_DEC, 150, p.OFPMatch(eth_type=0x0800, ipv4_dst=old),
                      ck=cookie(K_STALE, node), hard=STALE_TTL_S)
            if hp_left > 0:
                self._hp_rules(dp, node, new_vip, max(1, int(round(hp_left))))
        ok = self._barrier_all()
        return self._timing(t0, ok, "mtd")

    def do_honeypot(self, node, ttl):
        t0 = time.time()
        node = int(node)
        if node not in self.honeypots:
            raise ValueError("aucun leurre défini pour le nœud %d" % node)
        self._delete_node_kind(node, K_HP_FWD, K_HP_REV)
        vip = self.node_vip[node]
        for dp in list(self.datapaths.values()):
            self._hp_rules(dp, node, vip, int(ttl))
        self.hp_expiry[node] = time.time() + int(ttl)
        ok = self._barrier_all()
        return self._timing(t0, ok, "honeypot")

    def do_isolate(self, src_ip, ttl, sink):
        t0 = time.time()
        for dp in list(self.datapaths.values()):
            p = dp.ofproto_parser
            self._mod(dp, T_DEC, 400, p.OFPMatch(eth_type=0x0800, ipv4_src=src_ip),
                      actions=[p.OFPActionSetField(ipv4_dst=sink["ip"]), p.OFPActionSetField(eth_dst=sink["mac"])],
                      goto=T_FWD, ck=cookie(K_ISO), hard=int(ttl))
        ok = self._barrier_all()
        return self._timing(t0, ok, "isolate")

    def _timing(self, t0, ok, what):
        ms = (time.time() - t0) * 1000.0
        self.last_latency.append((what, ms))
        return dict(ok=bool(ok), controller_ms=ms, datapaths=len(self.datapaths),
                    flowmods_total=self.n_flowmods)

    # ==================================================================
    #  Packet-In : proxy ARP des adresses virtuelles
    # ==================================================================
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def on_packet_in(self, ev):
        msg = ev.msg
        dp = msg.datapath
        p, o = dp.ofproto_parser, dp.ofproto
        pkt = packet.Packet(msg.data)
        a = pkt.get_protocol(arp.arp)
        if a is None or a.opcode != arp.ARP_REQUEST:
            return
        node = self.tmtd.get(a.dst_ip)
        if node is None:
            return                              # adresse retirée ou inconnue : pas de réponse
        mac = self.nodes[node]["mac"]
        eth = pkt.get_protocol(ethernet.ethernet)
        rep = packet.Packet()
        rep.add_protocol(ethernet.ethernet(ethertype=ether_types.ETH_TYPE_ARP, dst=eth.src, src=mac))
        rep.add_protocol(arp.arp(opcode=arp.ARP_REPLY, src_mac=mac, src_ip=a.dst_ip,
                                 dst_mac=a.src_mac, dst_ip=a.src_ip))
        rep.serialize()
        in_port = msg.match["in_port"]
        dp.send_msg(p.OFPPacketOut(datapath=dp, buffer_id=o.OFP_NO_BUFFER, in_port=o.OFPP_CONTROLLER,
                                   actions=[p.OFPActionOutput(in_port)], data=rep.data))

    # ==================================================================
    #  Statistiques (capteur) : f_flow par datapath
    # ==================================================================
    def _poll_loop(self):
        while True:
            for dp in list(self.datapaths.values()):
                try:
                    p, o = dp.ofproto_parser, dp.ofproto
                    dp.send_msg(p.OFPPortStatsRequest(dp, 0, o.OFPP_ANY))
                    dp.send_msg(p.OFPFlowStatsRequest(dp, 0, T_ACCT, o.OFPP_ANY, o.OFPG_ANY,
                                                      cookie(K_ACCT), KIND_MASK, p.OFPMatch()))
                    dp.send_msg(p.OFPFlowStatsRequest(dp, 0, T_DEC, o.OFPP_ANY, o.OFPG_ANY,
                                                      0, 0, p.OFPMatch()))
                except Exception as e:  # ne jamais tuer la boucle de collecte
                    self.logger.debug("poll %s : %s", dp.id, e)
            hub.sleep(POLL_S)

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def on_port_stats(self, ev):
        dpid = ev.msg.datapath.id
        o = ev.msg.datapath.ofproto
        rx = tx = 0
        for s in ev.msg.body:
            if s.port_no <= o.OFPP_MAX:
                rx += s.rx_bytes
                tx += s.tx_bytes
        now = time.time()
        prev = self.port_prev.get(dpid)
        if prev:
            dt = max(1e-3, now - prev[0])
            self.dp_feat[dpid]["rx_Bps"] = max(0.0, (rx - prev[1]) / dt)
            self.dp_feat[dpid]["tx_Bps"] = max(0.0, (tx - prev[2]) / dt)
        self.port_prev[dpid] = (now, rx, tx)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def on_flow_stats(self, ev):
        dpid = ev.msg.datapath.id
        body = ev.msg.body
        if not body:
            return
        if body[0].table_id == T_ACCT:
            prev = self.acct_prev.get(dpid, {})
            cur, deltas = {}, []
            for s in body:
                mac = s.match.get("eth_src")
                if mac is None:
                    continue
                cur[mac] = s.byte_count
                d = s.byte_count - prev.get(mac, s.byte_count)
                if d > 0:
                    deltas.append(d)
            self.acct_prev[dpid] = cur
            tot = float(sum(deltas))
            ent = 0.0
            if tot > 0 and len(deltas) > 1:
                ent = -sum((d / tot) * math.log(d / tot) for d in deltas) / math.log(len(cur) or 2)
            f = self.dp_feat[dpid]
            f["active_sources"] = len(deltas)
            f["src_entropy"] = ent
        elif body[0].table_id == T_DEC:
            self.dp_feat[dpid]["n_flows"] = len(body)
            for s in body:
                kind = s.cookie >> 56
                if kind in (K_STALE, K_HP_FWD):
                    key = (dpid, s.cookie, str(s.match))
                    self.rule_counts[key] = max(self.rule_counts.get(key, 0), s.packet_count)

    def stats(self):
        stale = sum(v for (d, c, m), v in self.rule_counts.items() if (c >> 56) == K_STALE)
        hp = sum(v for (d, c, m), v in self.rule_counts.items() if (c >> 56) == K_HP_FWD)
        lat = [ms for _, ms in self.last_latency]
        return dict(datapaths={str(k): dict(v) for k, v in self.dp_feat.items() if k in self.datapaths},
                    counters=dict(stale_hits=stale, honeypot_hits=hp, flowmods=self.n_flowmods),
                    reconfig_ms_recent=dict(mean=(sum(lat) / len(lat)) if lat else None,
                                            max=max(lat) if lat else None, n=len(lat)),
                    t=time.time())

    def health(self):
        return dict(status="ok", uptime_s=round(time.time() - self.started, 1),
                    datapaths=sorted(self.datapaths.keys()),
                    wiring_loaded=self.wiring is not None,
                    hosts=len(self.wiring["hosts"]) if self.wiring else 0,
                    nodes_configured=len(self.nodes), vips=len(self.tmtd))

    def set_wiring(self, wiring):
        self.wiring = dict(hosts=wiring["hosts"], links=[tuple(l) for l in wiring["links"]],
                           sink=wiring.get("sink"))
        self._compute_forwarding()
        for dp in list(self.datapaths.values()):
            self._install_base(dp)
            self._install_forwarding(dp)
            self._install_accounting(dp)
            self._install_vips(dp)
        ok = self._barrier_all()
        self.logger.info("câblage reçu : %d hôtes, %d liens, %d règles L2",
                         len(self.wiring["hosts"]), len(self.wiring["links"]), len(self.fwd_port))
        return dict(ok=ok, hosts=len(self.wiring["hosts"]), l2_rules=len(self.fwd_port))


# ======================================================================
#  REST
# ======================================================================
def _json(obj, status=200):
    return Response(status=status, content_type="application/json", charset="utf-8",
                    body=json.dumps(obj).encode("utf-8"))


def _guard(fn):
    def wrapper(self, req, **kw):
        try:
            body = json.loads(req.body.decode("utf-8")) if req.body else {}
            return _json(fn(self, body))
        except Exception as e:      # une requête invalide ne doit jamais arrêter Ryu
            self.app.logger.exception("REST %s", fn.__name__)
            return _json(dict(ok=False, error="%s: %s" % (type(e).__name__, e)), status=500)
    wrapper.__name__ = fn.__name__
    return wrapper


class DeceptionRest(ControllerBase):
    def __init__(self, req, link, data, **config):
        super(DeceptionRest, self).__init__(req, link, data, **config)
        self.app = data[APP_NAME]

    @route("deception", "/deception/health", methods=["GET"])
    @_guard
    def health(self, body):
        return self.app.health()

    @route("deception", "/deception/stats", methods=["GET"])
    @_guard
    def stats(self, body):
        return self.app.stats()

    @route("deception", "/deception/tmtd", methods=["GET"])
    @_guard
    def tmtd(self, body):
        return dict(tmtd=self.app.tmtd, node_vip={str(k): v for k, v in self.app.node_vip.items()})

    @route("deception", "/deception/wiring", methods=["POST"])
    @_guard
    def wiring(self, body):
        return self.app.set_wiring(body)

    @route("deception", "/deception/reset", methods=["POST"])
    @_guard
    def reset(self, body):
        return self.app.do_reset(body["nodes"], body.get("honeypots"))

    @route("deception", "/deception/mtd", methods=["POST"])
    @_guard
    def mtd(self, body):
        return self.app.do_mtd(body["node"], body.get("old_vip"), body["new_vip"])

    @route("deception", "/deception/honeypot", methods=["POST"])
    @_guard
    def honeypot(self, body):
        return self.app.do_honeypot(body["node"], body.get("ttl", 20))

    @route("deception", "/deception/isolate", methods=["POST"])
    @_guard
    def isolate(self, body):
        sink = (self.app.wiring or {}).get("sink") or {}
        return self.app.do_isolate(body["src_ip"], body.get("ttl", 30), sink)
