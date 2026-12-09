#!/usr/bin/env python3
"""
Test de bout en bout sur le VRAI réseau (Ryu + Mininet doivent tourner).

    python3 tests/test_e2e_ryu.py

Vérifie, avec de vrais paquets émis par l'hôte `attacker` :
  1. adresse virtuelle courante joignable (proxy ARP + réécriture T_MTD, Eq. 1)
  2. après mtd(i) : l'ancienne adresse est morte, la nouvelle joignable,
     le paquet vers l'ancienne est compté par la règle « adresse retirée »
  3. le trafic légitime IoT -> Edge n'est jamais interrompu (invariant §3.3)
  4. honeypot(e) : les flux externes vers l'Edge sont servis par le leurre
  5. statistiques f_flow réelles et latence de reconfiguration (barrier)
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
    g = DeceptionGame(cfg, be, seed=0)          # le constructeur appelle reset() -> /deception/reset
    info = be.check(g)
    print("[ok] Ryu + Mininet :", info["ryu"]["datapaths"])
    fails = 0

    def check(cond, msg):
        nonlocal fails
        print(("[ok] " if cond else "[ÉCHEC] ") + msg)
        fails += 0 if cond else 1

    node = 0
    v0 = g.vips[node]
    check(be.probe(g, node, v0, True), f"vIP courante {v0} de iot1 joignable")
    lat = []
    old = g.vips[node]
    g.vips[node] = "10.200.0.77" if old != "10.200.0.77" else "10.200.0.78"
    r = be.mtd(g, node, old, g.vips[node])
    lat.append(r)
    time.sleep(0.2)
    check(not be.probe(g, node, old, False), f"après MTD, ancienne adresse {old} injoignable")
    check(be.probe(g, node, g.vips[node], True), f"après MTD, nouvelle adresse {g.vips[node]} joignable")
    legit = be._rpc("legit", pairs=20)
    check(legit["loss"] == 0.0, f"trafic légitime intact pendant la mutation (perte {legit['loss']:.0%})")

    e = g.spec.edge_ids()[0]
    st0 = be._http("GET", "/deception/stats")["counters"]
    r = be.honeypot(g, e, 20)
    lat.append(r)
    time.sleep(0.2)
    ok = be.probe(g, e, g.vips[e], True)
    time.sleep(1.2)                       # laisser passer un cycle de collecte des stats
    st1 = be._http("GET", "/deception/stats")["counters"]
    check(ok, f"edge1 ({g.vips[e]}) répond pendant le leurre")
    check(st1["honeypot_hits"] > st0["honeypot_hits"], f"le paquet a été servi par le leurre "
          f"(compteur {st0['honeypot_hits']} -> {st1['honeypot_hits']})")
    check(st1["stale_hits"] >= 1, f"paquet vers l'adresse retirée compté ({st1['stale_hits']})")
    legit = be._rpc("legit", pairs=20)
    check(legit["loss"] == 0.0, f"trafic légitime intact avec le leurre actif (perte {legit['loss']:.0%})")

    f = be.flow_features(g)
    check(f.sum() > 0, f"f_flow réel non nul (somme {f.sum():.2f}), forme {f.shape}")
    for x in lat:
        print(f"     latence reconfiguration : contrôleur {x['controller_ms']:.2f} ms, bout en bout {x['e2e_ms']:.2f} ms")
    g.reset()
    check(be.probe(g, node, g.vips[node], True), "après reset(), nouvelle vIP joignable")
    print("\nRÉSULTAT :", "tout est OK" if fails == 0 else f"{fails} échec(s)")
    be.close()
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
