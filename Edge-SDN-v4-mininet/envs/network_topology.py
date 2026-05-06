"""Topologie réseau résumée : liens IoT <-> Edge."""
from __future__ import annotations
from typing import Dict, List


class NetworkTopology:
    def __init__(self, num_iot: int, num_edge: int):
        self.num_iot = num_iot
        self.num_edge = num_edge
        # IoT i lié à edge (i % num_edge)
        self.iot_to_edge: Dict[int, int] = {i: i % num_edge for i in range(num_iot)}
        self.edge_to_iots: Dict[int, List[int]] = {
            j: [i for i in range(num_iot) if self.iot_to_edge[i] == j]
            for j in range(num_edge)
        }

    def edge_of(self, iot_id: int) -> int:
        return self.iot_to_edge[iot_id]

    def iots_of(self, edge_id: int) -> List[int]:
        return self.edge_to_iots[edge_id]
