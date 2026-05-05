"""
Gestionnaire de règles de flux : abstraction des Flow-Mod OpenFlow
poussés par Ryu. En simulation, garde la trace des règles installées
pour calcul du coût/latence et reproduction côté Mininet bridge.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict
import time


@dataclass
class FlowRule:
    rule_id: int
    switch_id: int
    match: dict
    actions: list
    timestamp: float = field(default_factory=time.time)
    priority: int = 100


class FlowRulesManager:
    def __init__(self):
        self.rules: Dict[int, FlowRule] = {}
        self._next_id = 0

    def push_rule(self, switch_id: int, match: dict, actions: list, priority: int = 100) -> int:
        rid = self._next_id
        self._next_id += 1
        self.rules[rid] = FlowRule(
            rule_id=rid, switch_id=switch_id,
            match=match, actions=actions, priority=priority
        )
        return rid

    def remove_rule(self, rid: int) -> bool:
        return self.rules.pop(rid, None) is not None

    def remove_all(self) -> None:
        self.rules.clear()
        self._next_id = 0

    def num_rules(self) -> int:
        return len(self.rules)

    def list_rules(self) -> List[FlowRule]:
        return list(self.rules.values())
