#!/usr/bin/env python3
"""
End-to-end test on the REAL network (Ryu + Mininet must be running).

    python3 tests/test_e2e_ryu.py

Checks, with real packets sent by the `attacker` host:
  1. current virtual address reachable (ARP proxy + T_MTD rewriting, Eq. 1)
  2. after mtd(i): the old address is dead, the new one reachable,
     the packet to the old one is counted by the "retired address" rule
  3. legitimate IoT -> Edge traffic is never interrupted (invariant §3.3)
  4. honeypot(e): external flows to the Edge are served by the decoy
  5. real f_flow statistics and reconfiguration latency (barrier)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sdn_edge.backends import RyuMininetBackend  # noqa: E402
from sdn_edge.config import load_config          # noqa: E402
from sdn_edge.game import DeceptionGame          # noqa: E402


def main():
    cfg = load_config("iot", ["backend.kind=ryu", "backend.legit_check_every=1"])
    be = RyuMininetBackend(cfg)
    g = DeceptionGame(cfg, be, seed=0)
    info = be.check(g)
    print("[ok] Ryu + Mininet :", info["ryu"]["datapaths"])
    fails = 0

    def check(cond, msg):
        nonlocal fails
        print(("[ok] " if cond else "[FAIL] ") + msg)
        fails += 0 if cond else 1

    node = 0
    v0 = g.vips[node]
    check(be.probe(g, node, v0, True), f"current vIP {v0} of iot1 reachable")
    lat = []
    old = g.vips[node]
    g.vips[node] = "10.200.0.77" if old != "10.200.0.77" else "10.200.0.78"
    r = be.mtd(g, node, old, g.vips[node])
    lat.append(r)
    time.sleep(0.2)
    check(not be.probe(g, node, old, False), f"after MTD, old address {old} unreachable")
    check(be.probe(g, node, g.vips[node], True), f"after MTD, new address {g.vips[node]} reachable")
    legit = be._rpc("legit", pairs=20)
    check(legit["loss"] == 0.0, f"legitimate traffic intact during the mutation (loss {legit['loss']:.0%})")

    e = g.spec.edge_ids()[0]
    st0 = be._http("GET", "/deception/stats")["counters"]
    r = be.honeypot(g, e, 20)
    lat.append(r)
    time.sleep(0.2)
    ok = be.probe(g, e, g.vips[e], True)
    time.sleep(1.2)
    st1 = be._http("GET", "/deception/stats")["counters"]
    check(ok, f"edge1 ({g.vips[e]}) answers while the decoy is active")
    check(st1["honeypot_hits"] > st0["honeypot_hits"], f"the packet was served by the decoy "
          f"(counter {st0['honeypot_hits']} -> {st1['honeypot_hits']})")
    check(st1["stale_hits"] >= 1, f"packet to the retired address counted ({st1['stale_hits']})")
    legit = be._rpc("legit", pairs=20)
    check(legit["loss"] == 0.0, f"legitimate traffic intact with the decoy active (loss {legit['loss']:.0%})")

    f = be.flow_features(g)
    check(f.sum() > 0, f"real f_flow non-zero (sum {f.sum():.2f}), shape {f.shape}")
    for x in lat:
        print(f"     reconfiguration latency: controller {x['controller_ms']:.2f} ms, end to end {x['e2e_ms']:.2f} ms")
    g.reset()
    check(be.probe(g, node, g.vips[node], True), "after reset(), new vIP reachable")
    print("\nRESULT:", "all OK" if fails == 0 else f"{fails} failure(s)")
    be.close()
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
