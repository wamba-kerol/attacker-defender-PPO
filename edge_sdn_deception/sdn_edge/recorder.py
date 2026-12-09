"""
Suivi des métriques « à la loupe ».

Pour chaque run (runs/<nom>/) :
  episodes.csv         une ligne par épisode, ~60 colonnes (TTC, succès, récompenses
                       des deux agents, captures, invalidations, latences, ressources,
                       répartition des actions, trafic légitime…)
  updates_<agent>.csv  une ligne par mise à jour PPO (pertes, entropie, KL, clip
                       fraction, variance expliquée, lr…)
  trace.jsonl          (option --trace) chaque pas : actions des deux agents,
                       alertes, récompenses, latence
  tb/                  TensorBoard (épisodes + mises à jour PPO)
  MLflow               (option --mlflow) mêmes métriques + hyperparamètres + modèles
  console              une ligne par épisode + bilan glissant tous les N épisodes
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None


def _fmt(x, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "  -  "
    return f"{x:.{nd}f}"


class Recorder:
    TB_KEYS = ["ttc", "defense_success", "atk_return", "def_return", "honeypot_captures",
               "mtd_invalidations", "deception_rate", "resources_mean", "latency_ms_mean",
               "reconfig_ms_mean", "reconfig_e2e_ms_mean", "legit_loss", "atk_scan_frac",
               "atk_exploit_frac", "atk_pivot_frac", "atk_wait_frac", "def_honeypot", "def_mtd",
               "reflex_actions", "max_alert", "steps", "probe_consistency"]

    def __init__(self, run_dir: Path, cfg: Dict[str, Any], use_tb: bool = True,
                 use_mlflow: bool = False, trace: bool = False, verbose: int = 1,
                 summary_every: int = 25):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.verbose = verbose
        self.summary_every = summary_every
        self.global_episode = 0
        self.phase_episode: Dict[int, int] = {}
        self.t0 = time.time()
        self._csv_file = None
        self._csv_writer = None
        self._fields: Optional[List[str]] = None
        self._upd_files: Dict[str, Any] = {}
        self.window: Dict[int, deque] = {}
        self.tb = SummaryWriter(str(self.dir / "tb")) if (use_tb and SummaryWriter) else None
        self.mlflow = None
        if use_mlflow:
            try:
                import mlflow
                mlflow.set_tracking_uri(f"file:{(self.dir.parent / 'mlruns').resolve()}")
                mlflow.set_experiment(cfg["scenario"]["name"])
                mlflow.start_run(run_name=self.dir.name)
                from .config import flatten
                params = {k: str(v)[:250] for k, v in flatten(cfg).items()}
                for i in range(0, len(params), 90):
                    mlflow.log_params(dict(list(params.items())[i:i + 90]))
                self.mlflow = mlflow
            except Exception as e:  # pragma: no cover
                print(f"[recorder] MLflow indisponible ({e}) — on continue sans.")
        self.trace_file = open(self.dir / "trace.jsonl", "a") if trace else None

    # ------------------------------------------------------------------
    def log_episode(self, phase: int, learner: str, opponent: str, m: Dict[str, Any]) -> Dict[str, Any]:
        self.global_episode += 1
        ep = self.phase_episode.get(phase, 0) + 1
        self.phase_episode[phase] = ep
        row = dict(phase=phase, episode=ep, global_episode=self.global_episode,
                   learner=learner, opponent=opponent,
                   scenario=self.cfg["scenario"]["name"], seed=self.cfg["training"]["seed"],
                   wall_s=round(time.time() - self.t0, 2))
        row.update(m)
        if self._csv_writer is None:
            self._fields = list(row.keys())
            path = self.dir / "episodes.csv"
            new = not path.exists()
            self._csv_file = open(path, "a", newline="")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._fields, extrasaction="ignore")
            if new:
                self._csv_writer.writeheader()
        self._csv_writer.writerow(row)
        self._csv_file.flush()
        if self.tb:
            for k in self.TB_KEYS:
                v = row.get(k)
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    self.tb.add_scalar(f"phase{phase}/{k}", float(v), ep)
        if self.mlflow:
            self.mlflow.log_metrics({f"p{phase}_{k}": float(row[k]) for k in self.TB_KEYS
                                     if isinstance(row.get(k), (int, float)) and not
                                     (isinstance(row.get(k), float) and math.isnan(row[k]))},
                                    step=self.global_episode)
        w = self.window.setdefault(phase, deque(maxlen=self.summary_every))
        w.append(row)
        if self.verbose >= 2:
            self._print_episode(row)
        if self.verbose >= 1 and ep % self.summary_every == 0:
            self._print_summary(phase, ep)
        return row

    def _print_episode(self, r):
        print(f"[P{r['phase']} ep {r['episode']:4d}] learn={r['learner'][:3]:3s} vs {r['opponent'][:14]:14s} "
              f"TTC={r['ttc']:5.1f}s {'BREACH' if r['success'] else 'held  '} "
              f"Ratk={r['atk_return']:7.1f} Rdef={r['def_return']:7.1f} "
              f"hp={r['honeypot_captures']:2d} inv={r['mtd_invalidations']:2d} "
              f"lat={_fmt(r['latency_ms_mean'])}ms rcf={_fmt(r['reconfig_ms_mean'])}ms "
              f"res={_fmt(r['resources_mean'], 3)} "
              f"scan/expl/piv/wait={r['atk_scan_frac']:.2f}/{r['atk_exploit_frac']:.2f}/"
              f"{r['atk_pivot_frac']:.2f}/{r['atk_wait_frac']:.2f}", flush=True)

    def _print_summary(self, phase, ep):
        w = list(self.window[phase])
        def avg(k):
            vals = [x[k] for x in w if isinstance(x.get(k), (int, float)) and not
                    (isinstance(x[k], float) and math.isnan(x[k]))]
            return float(np.mean(vals)) if vals else float("nan")
        el = time.time() - self.t0
        print(f"── P{phase} ep {ep:4d} | moy. {len(w)} derniers épisodes | "
              f"TTC {avg('ttc'):5.1f}s | succès défense {avg('defense_success'):.2f} | "
              f"R_atk {avg('atk_return'):7.1f} | R_def {avg('def_return'):7.1f} | "
              f"capt {avg('honeypot_captures'):4.1f} | inval {avg('mtd_invalidations'):4.1f} | "
              f"lat {_fmt(avg('latency_ms_mean'))} ms | reconf {_fmt(avg('reconfig_ms_mean'), 2)} ms | "
              f"res {_fmt(avg('resources_mean'), 3)} | scan {avg('atk_scan_frac'):.2f} "
              f"expl {avg('atk_exploit_frac'):.2f} | {el/60:5.1f} min", flush=True)

    # ------------------------------------------------------------------
    def log_update(self, agent: str, phase: int, values: Dict[str, Any], step: int) -> None:
        row = dict(agent=agent, phase=phase, step=step, global_episode=self.global_episode)
        row.update({k.replace("train/", ""): v for k, v in values.items()
                    if isinstance(v, (int, float, np.floating))})
        f = self._upd_files.get(agent)
        if f is None:
            path = self.dir / f"updates_{agent}.csv"
            fh = open(path, "a", newline="")
            wr = csv.DictWriter(fh, fieldnames=list(row.keys()), extrasaction="ignore")
            if path.stat().st_size == 0:
                wr.writeheader()
            self._upd_files[agent] = f = (fh, wr)
        f[1].writerow(row)
        f[0].flush()
        if self.tb:
            for k, v in row.items():
                if k not in ("agent", "phase", "step", "global_episode"):
                    self.tb.add_scalar(f"ppo_{agent}/{k}", float(v), step)
        if self.mlflow:
            self.mlflow.log_metrics({f"ppo_{agent}_{k}": float(v) for k, v in row.items()
                                     if k not in ("agent", "phase", "step", "global_episode")}, step=step)
        if self.verbose >= 1:
            g = row.get
            print(f"   ↻ PPO {agent:8s} update #{int(g('n_updates', 0)):4d} | "
                  f"pol_loss {_fmt(g('policy_gradient_loss'), 4)} | val_loss {_fmt(g('value_loss'), 3)} | "
                  f"entropie {_fmt(-g('entropy_loss', float('nan')), 3)} | KL {_fmt(g('approx_kl'), 4)} | "
                  f"clip {_fmt(g('clip_fraction'), 3)} | var.expl {_fmt(g('explained_variance'), 3)}",
                  flush=True)

    def trace(self, record: Dict[str, Any]) -> None:
        if self.trace_file:
            self.trace_file.write(json.dumps(record, default=float) + "\n")

    def log_artifact(self, path: Path) -> None:
        if self.mlflow:
            try:
                self.mlflow.log_artifact(str(path))
            except Exception:
                pass

    def close(self):
        if self._csv_file:
            self._csv_file.close()
        for fh, _ in self._upd_files.values():
            fh.close()
        if self.tb:
            self.tb.close()
        if self.trace_file:
            self.trace_file.close()
        if self.mlflow:
            self.mlflow.end_run()
