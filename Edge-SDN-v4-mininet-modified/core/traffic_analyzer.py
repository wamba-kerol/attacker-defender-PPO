"""
Analyseur de trafic : calcule les features utilisées par le défenseur
(entropie source, distribution de ports). Utilisé par le contrôleur SDN.
"""
from __future__ import annotations
from collections import Counter
from typing import Iterable
import numpy as np


def shannon_entropy(values: Iterable[int]) -> float:
    c = Counter(values)
    total = sum(c.values())
    if total == 0:
        return 0.0
    e = 0.0
    for v in c.values():
        p = v / total
        e -= p * np.log2(p)
    return float(e)


def flow_features(packets: list[dict]) -> np.ndarray:
    """
    Calcule (in_rate, out_rate, n_flows, src_entropy) à partir d'une
    fenêtre de paquets.
    """
    if not packets:
        return np.zeros(4, dtype=np.float32)
    in_rate = sum(1 for p in packets if p.get("dir") == "in") / len(packets)
    out_rate = 1.0 - in_rate
    flows = {(p.get("src"), p.get("dst"), p.get("dport")) for p in packets}
    ent = shannon_entropy([p.get("src") for p in packets])
    return np.array([in_rate, out_rate, len(flows) / max(1, len(packets)),
                     min(1.0, ent / 6.0)], dtype=np.float32)
