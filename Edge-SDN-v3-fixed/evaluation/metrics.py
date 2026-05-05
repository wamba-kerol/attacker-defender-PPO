"""
Calcule les tableaux de métriques agrégées par phase à partir des CSV
produits par les callbacks.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import pandas as pd
import numpy as np


def _read(csv_path: str) -> pd.DataFrame:
    p = Path(csv_path)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    return df


def summarize_phase(csv_path: str, last_frac: float = 0.2) -> Dict[str, float]:
    """
    Synthèse d'une phase. On agrège la dernière `last_frac` fraction
    des épisodes (là où l'agent a convergé) pour les indicateurs de
    performance, et toute la phase pour les courbes d'apprentissage.
    """
    df = _read(csv_path)
    if df.empty:
        return {}
    n = len(df)
    cut = int(max(20, n * (1.0 - last_frac)))
    tail = df.iloc[cut:]

    def safe_mean(s):
        return float(np.nan_to_num(s.mean(), nan=0.0))

    out = {
        "n_episodes": int(n),
        # TTC exprimé en secondes (step_duration_s × nb_steps, §7.2)
        "ttc_mean":          safe_mean(tail["ttc"].replace(-1.0, np.nan)),
        "ttc_median":        float(np.nan_to_num(tail["ttc"].replace(-1.0, np.nan).median(), nan=0.0)),
        "compromise_rate":   safe_mean(tail["compromised"].astype(float)),
        "exfiltration_rate": safe_mean(tail["exfiltration"].astype(float)),
        "deception_rate":    safe_mean(tail["deception_rate"]),
        "honeypot_hits":     safe_mean(tail["honeypot_hits"]),
        "mtd_invalidations": safe_mean(tail["mtd_invalidations"]),
        "atk_reward_mean":   safe_mean(tail["atk_reward"]),
        "def_reward_mean":   safe_mean(tail["def_reward"]),
        "scan_count_mean":   safe_mean(tail["scan_count"]),
        "exploit_count_mean": safe_mean(tail["exploit_count"]),
        "honeypot_deployments_mean": safe_mean(tail["honeypot_deployments"]),
        "mtd_triggers_mean": safe_mean(tail["mtd_triggers"]),
        "max_alert_mean":    safe_mean(tail["max_alert"]),
        "latency_ms_mean":   safe_mean(tail["latency_ms"]),
        "resource_consumed_mean": safe_mean(tail["resource_consumed"]),
        "defense_success_rate": float(1.0 - safe_mean(tail["exfiltration"].astype(float))),
    }
    return out


def summarize_all(csv_paths: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for label, p in csv_paths.items():
        s = summarize_phase(p)
        if s:
            s["phase"] = label
            rows.append(s)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    cols = ["phase"] + [c for c in df.columns if c != "phase"]
    return df[cols]
