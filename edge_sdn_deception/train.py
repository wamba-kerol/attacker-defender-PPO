#!/usr/bin/env python3
"""
Entraînement complet (3 phases) d'un scénario.

  # Backend réel : Ryu et Mininet doivent déjà tourner (voir README)
  python3 train.py --scenario iot --backend ryu --seed 0

 
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdn_edge.config import apply_overrides, load_config  # noqa: E402
from sdn_edge.trainer import Trainer               # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default=None, help="iot | edge | chemin d'un yaml")
    ap.add_argument("--backend", choices=["sim", "ryu"], default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=None, help="épisodes par phase (défaut 5000)")
    ap.add_argument("--phases", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="clé=valeur")
    ap.add_argument("--config", default=None, help="yaml supplémentaire fusionné en dernier")
    ap.add_argument("--init-attacker", default=None, help="modèle .zip d'attaquant à reprendre")
    ap.add_argument("--resume", default=None, help="run précédent : reprendre les deux agents depuis ses checkpoints")
    ap.add_argument("--mlflow", action="store_true", help="journaliser aussi dans MLflow")
    ap.add_argument("--trace", action="store_true", help="écrire chaque pas dans trace.jsonl")
    ap.add_argument("-v", "--verbose", type=int, default=2,
                    help="0 silencieux, 1 bilans + mises à jour PPO, 2 = + une ligne par épisode")
    args = ap.parse_args()

    if args.resume:
        if args.config or args.init_attacker:
            ap.error("--resume reprend les deux agents; --config et --init-attacker sont incompatibles")
        resume_dir = Path(args.resume).expanduser()
        try:
            cfg = json.loads((resume_dir / "run_meta.json").read_text(encoding="utf-8"))["config"]
        except (OSError, json.JSONDecodeError, KeyError) as e:
            ap.error(f"impossible de lire la configuration du run à reprendre ({resume_dir}): {e}")
        if not isinstance(cfg, dict):
            ap.error(f"configuration invalide dans {resume_dir / 'run_meta.json'}")
        if args.scenario:
            ap.error("--resume reprend le scénario du run source; ne précise pas --scenario")
        ov = list(args.set)
        if args.backend:
            ov.append(f"backend.kind={args.backend}")
        if args.seed is not None:
            ov.append(f"training.seed={args.seed}")
        if args.episodes is not None:
            ov.append(f"training.episodes_per_phase={args.episodes}")
            ov.append(f"training.episodes_phase3={args.episodes}")
        apply_overrides(cfg, ov)
    else:
        ov = list(args.set)
        if args.backend:
            ov.append(f"backend.kind={args.backend}")
        if args.seed is not None:
            ov.append(f"training.seed={args.seed}")
        if args.episodes is not None:
            ov.append(f"training.episodes_per_phase={args.episodes}")
            ov.append(f"training.episodes_phase3={args.episodes}")
        if args.init_attacker:
            ov.append(f"training.init_attacker={args.init_attacker}")
        cfg = load_config(args.scenario or "iot", ov, args.config)
    seed = cfg["training"]["seed"]
    run_dir = Path(args.run_dir or f"runs/{cfg['scenario']['name']}_{cfg['backend']['kind']}_s{seed}_"
                                   f"{time.strftime('%Y%m%d-%H%M%S')}")
    if args.resume and run_dir.resolve() == Path(args.resume).expanduser().resolve():
        ap.error("le dossier de sortie doit être différent du run source")
    print(f"Run : {run_dir}   (scénario {cfg['scenario']['name']}, backend {cfg['backend']['kind']}, graine {seed})")
    tr = Trainer(cfg, run_dir, verbose=args.verbose, use_mlflow=args.mlflow, trace=args.trace,
                 resume_from=Path(args.resume).expanduser() if args.resume else None)
    phases = [int(p) for p in (args.phases or "1,2,3").split(",") if p]
    try:
        tr.run(phases, int(cfg["training"]["episodes_per_phase"]))
    finally:
        episodes_csv = run_dir / "episodes.csv"
        has_episodes = False
        if episodes_csv.is_file():
            with episodes_csv.open(encoding="utf-8") as f:
                next(f, None)  # en-tête
                has_episodes = next(f, None) is not None
        if has_episodes:
            try:
                from plots import generate
                generate([str(run_dir)])
            except Exception as e:
                print(f"\n[avertissement] entraînement terminé, mais génération des figures impossible : {e}",
                      file=sys.stderr)
            else:
                print(f"Figures générées automatiquement dans : {run_dir}/figures")
    print(f"\nTerminé. Résultats : {run_dir}/episodes.csv")


if __name__ == "__main__":
    main()
