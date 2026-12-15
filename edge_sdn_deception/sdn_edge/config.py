"""Chargement de configuration : default.yaml + scénario + surcharges CLI (a.b=c)."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
SCENARIOS = {"iot": "scenario1_iot.yaml", "edge": "scenario2_edge.yaml",
             "1": "scenario1_iot.yaml", "2": "scenario2_edge.yaml"}


def deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _parse_value(s: str) -> Any:
    try:
        return yaml.safe_load(s)
    except Exception:
        return s


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"surcharge invalide '{ov}' (attendu clé.sous_clé=valeur)")
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return cfg


def enforce_scenario_constraints(cfg: Dict[str, Any]) -> Dict[str, Any]:
    # Ancien comportement : S1 forcé en « MTD seul », même contre --set. Cela faisait
    # chuter le succès défensif de S1 à ~0.02 (même un défenseur omniscient plafonne
    # à 0.54-0.86 sans leurre). Désormais OPTIONNEL : scenario.mtd_only: true
    # (utilisé seulement par l'ablation « MTD seul », Reviewer 2 Q6).
    if cfg.get("scenario", {}).get("mtd_only", False):
        defense = cfg.setdefault("defense", {})
        defense["levers"] = [
            lever for lever in defense.get("levers", []) if lever != "honeypot"
        ]
        cfg.setdefault("static_defense", {})["honeypots"] = False
    return cfg


def load_config(scenario: str = "iot", overrides: Optional[Iterable[str]] = None,
                extra_file: Optional[str] = None) -> Dict[str, Any]:
    cfg = yaml.safe_load((CONFIG_DIR / "default.yaml").read_text(encoding="utf-8"))
    scen_file = SCENARIOS.get(str(scenario), scenario)
    p = Path(scen_file)
    if not p.is_absolute() and not p.exists():
        p = CONFIG_DIR / scen_file
    deep_update(cfg, yaml.safe_load(p.read_text(encoding="utf-8")))
    if extra_file:
        deep_update(cfg, yaml.safe_load(Path(extra_file).read_text(encoding="utf-8")))
    apply_overrides(cfg, overrides)
    return enforce_scenario_constraints(cfg)


def config_hash(cfg: Dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def flatten(cfg: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out
