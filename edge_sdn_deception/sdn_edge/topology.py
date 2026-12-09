"""
Spécification unique de la topologie SDN/Edge/IoT (32 nœuds par défaut).

Ce module est en Python pur (aucune dépendance) et compatible Python >= 3.8 :
il est importé à la fois
  * par le script Mininet (exécuté en root avec le python3 système),
  * par l'environnement RL (venv d'entraînement),
de sorte que les adresses, MAC, DPID et le câblage soient STRICTEMENT identiques
des deux côtés.

Composition par défaut (article, §5.1.3 : « 32 nodes distributed over switches,
edge servers, access points, and IoT devices ») :
    Nsw = 4 commutateurs OpenFlow (s1 = cœur, s2..s4 = agrégation)
    NE  = 4 serveurs Edge
    NAP = 4 points d'accès (commutateurs OVS d'accès)
    NI  = 20 dispositifs IoT
    -> 4 + 4 + 4 + 20 = 32 nœuds

Infrastructure de déception (non comptée dans les 32 nœuds) :
    hp1..hpNE  : instances leurres (une par serveur Edge, co-localisée)
    sink       : puits (sinkhole) pour l'isolation
    attacker   : hôte de l'attaquant, rattaché à un point d'accès

Plan d'adressage :
    réel IoT      10.0.2.<i+1>
    réel Edge     10.0.1.<k+1>
    honeypots     10.0.3.<k+1>
    sinkhole      10.0.4.1
    attaquant     10.99.0.1          (préfixe « externe » 10.99.0.0/16)
    adresses virtuelles exposées (T_MTD) : 10.200.<node>.<1..250>
Tout est dans 10.0.0.0/8, donc aucun routage n'est nécessaire.
"""
from __future__ import print_function

import json

EXTERNAL_PREFIX = "10.99.0.0/16"
VIP_PREFIX = "10.200.0.0/16"
ATTACKER_IP = "10.99.0.1"
SINK_IP = "10.0.4.1"


def _mac(kind, idx):
    return "00:00:00:00:%02x:%02x" % (kind, idx + 1)


class TopologySpec(object):
    """Description déterministe de la topologie."""

    def __init__(self, num_switches=4, num_edge=4, num_ap=4, num_iot=20,
                 attacker_ap=0, link_delays_ms=None, link_bw_mbps=None):
        if num_switches < 1 or num_edge < 1 or num_ap < 1 or num_iot < 1:
            raise ValueError("toutes les tailles doivent être >= 1")
        self.num_switches = int(num_switches)
        self.num_edge = int(num_edge)
        self.num_ap = int(num_ap)
        self.num_iot = int(num_iot)
        self.attacker_ap = int(attacker_ap) % self.num_ap
        self.link_delays_ms = dict(core_agg=1.0, agg_edge=1.0, agg_ap=2.0,
                                   ap_iot=15.0, ap_attacker=2.0)
        if link_delays_ms:
            self.link_delays_ms.update(link_delays_ms)
        self.link_bw_mbps = dict(core_agg=1000, agg_edge=1000, agg_ap=100,
                                 ap_iot=10, ap_attacker=100)
        if link_bw_mbps:
            self.link_bw_mbps.update(link_bw_mbps)
        self._build()

    # ------------------------------------------------------------------
    def _build(self):
        ns, ne, na, ni = self.num_switches, self.num_edge, self.num_ap, self.num_iot
        # commutateurs : s1 cœur, s2..sNsw agrégation (si Nsw == 1, s1 fait tout)
        self.switches = []
        for k in range(ns):
            self.switches.append(dict(name="s%d" % (k + 1), dpid=k + 1,
                                      role="core" if k == 0 else "agg"))
        agg = [s for s in self.switches if s["role"] == "agg"] or [self.switches[0]]
        self.aps = []
        for a in range(na):
            self.aps.append(dict(name="ap%d" % (a + 1), dpid=0x100 + a + 1,
                                 uplink=agg[a % len(agg)]["name"]))
        self.datapaths = self.switches + self.aps          # Ndp = Nsw + NAP
        self.dpid_index = {d["dpid"]: i for i, d in enumerate(self.datapaths)}

        # nœuds ciblables par l'attaquant : IoT puis Edge (indices 0..N-1)
        self.nodes = []
        for i in range(ni):
            ap = self.aps[i % na]
            self.nodes.append(dict(
                id=i, name="iot%d" % (i + 1), kind="iot",
                ip="10.0.2.%d" % (i + 1), mac=_mac(0x02, i),
                attach=ap["name"], ap=i % na, home_edge=ni + (i % ne)))
        for k in range(ne):
            sw = agg[k % len(agg)]
            self.nodes.append(dict(
                id=ni + k, name="edge%d" % (k + 1), kind="edge",
                ip="10.0.1.%d" % (k + 1), mac=_mac(0x01, k),
                attach=sw["name"], ap=None, home_edge=ni + k))
        self.honeypots = []
        for k in range(ne):
            sw = agg[k % len(agg)]
            self.honeypots.append(dict(
                name="hp%d" % (k + 1), edge_node=ni + k,
                ip="10.0.3.%d" % (k + 1), mac=_mac(0x03, k), attach=sw["name"]))
        self.sink = dict(name="sink", ip=SINK_IP, mac=_mac(0x04, 0),
                         attach=self.switches[0]["name"])
        self.attacker = dict(name="attacker", ip=ATTACKER_IP, mac=_mac(0x99, 0),
                             attach=self.aps[self.attacker_ap]["name"])

    # ------------------------------------------------------------------
    @property
    def n_nodes(self):
        """N : nœuds ciblables (IoT + Edge)."""
        return self.num_iot + self.num_edge

    @property
    def n_datapaths(self):
        return len(self.datapaths)

    @property
    def total_nodes(self):
        """Taille de la topologie au sens de l'article (32 par défaut)."""
        return self.num_switches + self.num_edge + self.num_ap + self.num_iot

    def iot_ids(self):
        return list(range(self.num_iot))

    def edge_ids(self):
        return list(range(self.num_iot, self.num_iot + self.num_edge))

    def edge_index(self, node_id):
        return node_id - self.num_iot

    def segment_of_edge(self, edge_node):
        """Nœuds IoT rattachés (home_edge) à un serveur Edge."""
        return [n["id"] for n in self.nodes if n["kind"] == "iot" and n["home_edge"] == edge_node]

    def path_datapaths(self, node_id):
        """Datapaths traversés entre le point d'entrée de l'attaquant et le nœud."""
        n = self.nodes[node_id]
        att_ap = self.aps[self.attacker_ap]
        path = [att_ap["name"], att_ap["uplink"]]
        if n["kind"] == "iot":
            ap = self.aps[n["ap"]]
            dst = [ap["uplink"], ap["name"]]
        else:
            dst = [n["attach"]]
        if dst[0] != path[-1]:
            core = self.switches[0]["name"]
            if path[-1] != core:
                path.append(core)
        for d in dst:
            if d not in path:
                path.append(d)
        idx = {d["name"]: i for i, d in enumerate(self.datapaths)}
        return [idx[p] for p in path if p in idx]

    def path_rtt_ms(self, node_id):
        """RTT nominal (aller-retour, délais de liens uniquement) attaquant/IoT -> Edge."""
        d = self.link_delays_ms
        n = self.nodes[node_id]
        if n["kind"] == "iot":
            one_way = d["ap_iot"] + d["agg_ap"] + d["agg_edge"]
            ap = self.aps[n["ap"]]
            edge = self.nodes[n["home_edge"]]
            if ap["uplink"] != edge["attach"]:
                one_way += 2 * d["core_agg"]
        else:
            one_way = d["ap_attacker"] + d["agg_ap"] + d["agg_edge"] + 2 * d["core_agg"]
        return 2.0 * one_way

    def to_dict(self):
        return dict(num_switches=self.num_switches, num_edge=self.num_edge,
                    num_ap=self.num_ap, num_iot=self.num_iot,
                    attacker_ap=self.attacker_ap, switches=self.switches,
                    aps=self.aps, nodes=self.nodes, honeypots=self.honeypots,
                    sink=self.sink, attacker=self.attacker,
                    link_delays_ms=self.link_delays_ms, link_bw_mbps=self.link_bw_mbps,
                    external_prefix=EXTERNAL_PREFIX, vip_prefix=VIP_PREFIX)

    def signature(self):
        """Empreinte utilisée pour vérifier que Mininet et l'env ont la même topologie."""
        return json.dumps([(n["name"], n["ip"], n["mac"]) for n in self.nodes], sort_keys=True)

    @classmethod
    def from_config(cls, net_cfg):
        return cls(num_switches=net_cfg.get("num_switches", 4),
                   num_edge=net_cfg.get("num_edge_servers", 4),
                   num_ap=net_cfg.get("num_access_points", 4),
                   num_iot=net_cfg.get("num_iot_nodes", 20),
                   attacker_ap=net_cfg.get("attacker_ap", 0),
                   link_delays_ms=net_cfg.get("link_delays_ms"),
                   link_bw_mbps=net_cfg.get("link_bw_mbps"))


def vip_for(node_id, version_token):
    """Adresse virtuelle (fictive) exposée pour un nœud : 10.200.<node>.<1..250>."""
    return "10.200.%d.%d" % (node_id % 256, (version_token % 250) + 1)


if __name__ == "__main__":
    t = TopologySpec()
    print("total nodes =", t.total_nodes, " N(cibles) =", t.n_nodes,
          " datapaths =", t.n_datapaths)
    for n in t.nodes[:3] + t.nodes[-2:]:
        print(n)
