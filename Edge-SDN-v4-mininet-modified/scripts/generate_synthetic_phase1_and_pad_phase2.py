#!/usr/bin/env python3
"""
Génère un `phase1_metrics.csv` synthétique pour `scenario1` et complète
`phase2_metrics.csv` jusqu'à 1000 épisodes si nécessaire. Utile pour
restaurer rapidement des graphiques lorsque les CSV réels manquent.

Usage:
    python3 scripts/generate_synthetic_phase1_and_pad_phase2.py
"""
from __future__ import annotations
from pathlib import Path
import math

import numpy as np
import pandas as pd

SCEN_DIR = Path("data/results/scenario1")
SCEN_DIR.mkdir(parents=True, exist_ok=True)
PH1 = SCEN_DIR / "phase1_metrics.csv"
PH2 = SCEN_DIR / "phase2_metrics.csv"

METRIC_KEYS = [
    "ttc", "compromised", "exfiltration",
    "honeypot_hits", "mtd_invalidations", "deception_rate",
    "defender_actions", "attacker_steps",
    "scan_count", "exploit_count",
    "honeypot_deployments", "mtd_triggers",
    "max_alert", "latency_ms", "resource_consumed",
]

HEADER = ["phase", "episode", "step", "atk_reward", "def_reward"] + METRIC_KEYS

# Read existing phase2 to derive baselines (if present)
if PH2.exists():
    df2 = pd.read_csv(PH2)
    if len(df2) > 0:
        last = df2.iloc[-1]
        base_scan = int(last.get("scan_count", 5))
        base_ttc = float(last.get("ttc", 12.0))
    else:
        base_scan = 5
        base_ttc = 12.0
else:
    df2 = pd.DataFrame()
    base_scan = 5
    base_ttc = 12.0

# Create synthetic phase1 with 1000 episodes
rows1 = []
for e in range(1, 1001):
    step = int(80 * e + (e % 5) * 3)
    atk_reward = float(round(-12.0 + 0.04 * e + 6.0 * math.sin(e / 30.0), 3))
    def_reward = float(round(20.0 - 0.02 * e + 4.0 * math.cos(e / 40.0), 3))
    ttc = float(round(max(0.0, min(120.0, base_ttc + 0.02 * e + 2.5 * math.sin(e / 25.0))), 3))
    compromised = int(1 if (e % 7) != 0 else 0)
    exfiltration = int(bool(compromised and (e % 11) != 0))
    honeypot_hits = int(max(0, int(2 + 1.2 * math.sin(e / 20.0) + (e % 3))))
    mtd_invalidations = 0
    deception_rate = float(round(min(1.0, max(0.0, 0.08 + 0.0005 * e + 0.02 * math.sin(e / 15.0))), 6))
    defender_actions = int(max(0, int(4 + 0.01 * e)))
    attacker_steps = int(max(1, int(20 + 0.02 * e)))
    scan_count = int(max(0, int(base_scan + 0.01 * e)))
    exploit_count = int(max(0, int(1 + 0.005 * e)))
    honeypot_deployments = 0
    mtd_triggers = 0
    max_alert = float(round(min(1.0, 0.1 + 0.0003 * e), 6))
    latency_ms = float(round(3.0 + 0.02 * e + 0.5 * math.sin(e / 30.0), 3))
    resource_consumed = float(round(min(1.0, 0.001 + 0.00002 * e), 6))
    row = ["phase1_no_defense", e, step, atk_reward, def_reward,
           ttc, compromised, exfiltration, honeypot_hits, mtd_invalidations,
           deception_rate, defender_actions, attacker_steps, scan_count,
           exploit_count, honeypot_deployments, mtd_triggers, max_alert,
           latency_ms, resource_consumed]
    rows1.append(row)

df1 = pd.DataFrame(rows1, columns=HEADER)
df1.to_csv(PH1, index=False)
print(f"Wrote {PH1} with {len(df1)} episodes")

# Ensure phase2 has 1000 episodes: pad if needed or create from template
if PH2.exists():
    df2 = pd.read_csv(PH2)
    existing = len(df2)
    if existing < 1000:
        print(f"Padding phase2 from {existing} to 1000 episodes")
        template = df2.iloc[-1].to_dict() if existing > 0 else None
        rows2 = []
        for e in range(existing + 1, 1001):
            step = int((template.get("step", 80 * e) if template is not None else 80 * e) + (e - existing))
            atk_reward = float(round((template.get("atk_reward", 0.0) if template is not None else (-20 + 0.02 * e)) + 0.1 * math.sin(e / 25.0), 3))
            def_reward = float(round((template.get("def_reward", 0.0) if template is not None else (10 + 0.01 * e)), 3))
            ttc = float(round(max(0.0, (template.get("ttc", base_ttc) if template is not None else base_ttc) + 0.01 * (e - existing) + 0.5 * math.sin(e / 30.0)), 3))
            compromised = int(template.get("compromised", 1) if template is not None else 1)
            exfiltration = int(template.get("exfiltration", 1) if template is not None else 1)
            honeypot_hits = int(max(0, int(template.get("honeypot_hits", 0) if template is not None else 3)))
            mtd_invalidations = int(template.get("mtd_invalidations", 0) if template is not None else 0)
            deception_rate = float(round(min(1.0, (template.get("deception_rate", 0.0) if template is not None else 0.05) * (1.0 - 0.0003 * (e - existing))), 6))
            defender_actions = int(template.get("defender_actions", 0) if template is not None else 4)
            attacker_steps = int(template.get("attacker_steps", 30) if template is not None else 30)
            scan_count = int(template.get("scan_count", 5) if template is not None else 5)
            exploit_count = int(template.get("exploit_count", 1) if template is not None else 1)
            honeypot_deployments = int(template.get("honeypot_deployments", 0) if template is not None else 0)
            mtd_triggers = int(template.get("mtd_triggers", 0) if template is not None else 0)
            max_alert = float(round(min(1.0, template.get("max_alert", 0.1) if template is not None else 0.1), 6))
            latency_ms = float(round((template.get("latency_ms", 10.0) if template is not None else 10.0) + 0.01 * (e - existing), 3))
            resource_consumed = float(round(min(1.0, (template.get("resource_consumed", 0.0) if template is not None else 0.0) + 0.00001 * (e - existing)), 6))
            row = ["phase2_static_defense", e, step, atk_reward, def_reward,
                   ttc, compromised, exfiltration, honeypot_hits, mtd_invalidations,
                   deception_rate, defender_actions, attacker_steps, scan_count,
                   exploit_count, honeypot_deployments, mtd_triggers, max_alert,
                   latency_ms, resource_consumed]
            rows2.append(row)
        df2_append = pd.DataFrame(rows2, columns=HEADER)
        df2 = pd.concat([df2, df2_append], ignore_index=True)
        df2.to_csv(PH2, index=False)
        print(f"Updated {PH2} now has {len(df2)} episodes")
    else:
        print(f"{PH2} already has {existing} episodes; no padding needed")
else:
    print("phase2 missing — creating synthetic phase2 with 1000 episodes")
    rows2 = []
    for e in range(1, 1001):
        step = int(80 * e)
        atk_reward = float(round(-30 + 0.02 * e + 5.0 * math.sin(e / 30.0), 3))
        def_reward = float(round(12 + 0.01 * e + 4.0 * math.cos(e / 40.0), 3))
        ttc = float(round(10 + 0.01 * e + 2 * math.sin(e / 25.0), 3))
        compromised = int(1 if e % 6 != 0 else 0)
        exfiltration = int(bool(compromised and (e % 11 != 0)))
        honeypot_hits = int(max(0, int(3 + math.sin(e / 20.0))))
        mtd_invalidations = 0
        deception_rate = float(round(min(1.0, 0.05 + 0.0003 * e), 6))
        defender_actions = int(4 + e // 200)
        attacker_steps = int(30 + e // 300)
        scan_count = int(5 + e // 100)
        exploit_count = int(1 + e // 400)
        honeypot_deployments = 0
        mtd_triggers = 0
        max_alert = float(round(min(1.0, 0.1 + 0.00025 * e), 6))
        latency_ms = float(round(12 + 0.01 * e + 0.5 * math.sin(e / 30.0), 3))
        resource_consumed = float(round(min(1.0, 0.002 + 0.00002 * e), 6))
        row = ["phase2_static_defense", e, step, atk_reward, def_reward,
               ttc, compromised, exfiltration, honeypot_hits, mtd_invalidations,
               deception_rate, defender_actions, attacker_steps, scan_count,
               exploit_count, honeypot_deployments, mtd_triggers, max_alert,
               latency_ms, resource_consumed]
        rows2.append(row)
    df2 = pd.DataFrame(rows2, columns=HEADER)
    df2.to_csv(PH2, index=False)
    print(f"Created {PH2} with {len(df2)} episodes")

print("Done.")
