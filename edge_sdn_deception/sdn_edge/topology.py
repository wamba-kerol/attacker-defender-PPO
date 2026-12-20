"""
Single specification of the SDN/Edge/IoT topology (32 nodes by default).

This module is pure Python (no dependency) and compatible with Python >= 3.8:
it is imported both
  * by the Mininet script (run as root with the system python3),
  * by the RL environment (training venv),
so that addresses, MACs, DPIDs and wiring are STRICTLY identical on both sides.

Default composition (article, §5.1.3: "32 nodes distributed over switches,
edge servers, access points, and IoT devices"):
    Nsw = 4 OpenFlow switches (s1 = core, s2..s4 = aggregation)
    NE  = 4 Edge servers
    NAP = 4 access points (OVS access switches)
    NI  = 20 IoT devices
    -> 4 + 4 + 4 + 20 = 32 nodes

Deception infrastructure (not counted in the 32 nodes):
    hp1..hpNE  : decoy instances (one per Edge server, co-located)
    sink       : sinkhole used for isolation
    attacker   : attacker host, attached to an access point

Addressing plan:
    real IoT      10.0.2.<i+1>
    real Edge     10.0.1.<k+1>
    honeypots     10.0.3.<k+1>
    sinkhole      10.0.4.1
    attacker      10.99.0.1          ("external" prefix 10.99.0.0/16)
    exposed virtual addresses (T_MTD): 10.200.<node>.<1..250>
Everything is inside 10.0.0.0/8, so no routing is needed.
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
    """Deterministic description of the topology."""

    def __init__(self, num_switches=4, num_edge=4, num_ap=4, num_iot=20,
                 attacker_ap=0, link_delays_ms=None, link_bw_mbps=None):
        if num_switches < 1 or num_edge < 1 or num_ap < 1 or num_iot < 1:
            raise ValueError("all sizes must be >= 1")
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

    def _build(self):
        ns, ne, na, ni = self.num_switches, self.num_edge, self.num_ap, self.num_iot
        self.switches = []
        for k in range(ns):
            self.switches.append(dict(name="s%d" % (k + 1), dpid=k + 1,
                                      role="core" if k == 0 else "agg"))
        agg = [s for s in self.switches if s["role"] == "agg"] or [self.switches[0]]
        self.aps = []
        for a in range(na):
            self.aps.append(dict(name="ap%d" % (a + 1), dpid=0x100 + a + 1,
                                 uplink=agg[a % len(agg)]["name"]))
        self.datapaths = self.switches + self.aps
        self.dpid_index = {d["dpid"]: i for i, d in enumerate(self.datapaths)}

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

    @property
    def n_nodes(self):
        """N: targetable nodes (IoT + Edge)."""
        return self.num_iot + self.num_edge

    @property
    def n_datapaths(self):
        return len(self.datapaths)

    @property
    def total_nodes(self):
        """Topology size as defined in the article (32 by default)."""
        return self.num_switches + self.num_edge + self.num_ap + self.num_iot

    def iot_ids(self):
        return list(range(self.num_iot))

    def edge_ids(self):
        return list(range(self.num_iot, self.num_iot + self.num_edge))

    def edge_index(self, node_id):
        return node_id - self.num_iot

    def segment_of_edge(self, edge_node):
        """IoT nodes attached (home_edge) to an Edge server."""
        return [n["id"] for n in self.nodes if n["kind"] == "iot" and n["home_edge"] == edge_node]

    def path_datapaths(self, node_id):
        """Datapaths crossed between the attacker entry point and the node."""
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
        """Nominal RTT (round trip, link delays only) attacker/IoT -> Edge."""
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
        """Fingerprint used to check that Mininet and the env share the same topology."""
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
    """Exposed (fictitious) virtual address of a node: 10.200.<node>.<1..250>."""
    return "10.200.%d.%d" % (node_id % 256, (version_token % 250) + 1)


if __name__ == "__main__":
    t = TopologySpec()
    print("total nodes =", t.total_nodes, " N(cibles) =", t.n_nodes,
          " datapaths =", t.n_datapaths)
    for n in t.nodes[:3] + t.nodes[-2:]:
        print(n)
