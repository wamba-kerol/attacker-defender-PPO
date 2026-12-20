#!/usr/bin/env python3
"""
Full training (3 phases) of a scenario.

  # Real backend: Ryu and Mininet must already be running (see README)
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
    ap.add_argument("--scenario", default=None, help="iot | edge | path to a yaml")
    ap.add_argument("--backend", choices=["sim", "ryu"], default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=None, help="episodes per phase (default 5000)")
    ap.add_argument("--phases", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="key=value")
    ap.add_argument("--config", default=None, help="extra yaml merged last")
    ap.add_argument("--init-attacker", default=None, help="attacker .zip model to start from")
    ap.add_argument("--resume", default=None, help="previous run: resume both agents from its checkpoints")
    ap.add_argument("--mlflow", action="store_true", help="also log to MLflow")
    ap.add_argument("--trace", action="store_true", help="write every step to trace.jsonl")
    ap.add_argument("-v", "--verbose", type=int, default=2,
                    help="0 silent, 1 summaries + PPO updates, 2 = + one line per episode")
    args = ap.parse_args()

    if args.resume:
        if args.config or args.init_attacker:
            ap.error("--resume restores both agents; --config and --init-attacker are incompatible")
        resume_dir = Path(args.resume).expanduser()
        try:
            cfg = json.loads((resume_dir / "run_meta.json").read_text(encoding="utf-8"))["config"]
        except (OSError, json.JSONDecodeError, KeyError) as e:
            ap.error(f"cannot read the configuration of the run to resume ({resume_dir}): {e}")
        if not isinstance(cfg, dict):
            ap.error(f"invalid configuration in {resume_dir / 'run_meta.json'}")
        if args.scenario:
            ap.error("--resume uses the source run's scenario; do not pass --scenario")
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
        ap.error("the output directory must differ from the source run")
    print(f"Run: {run_dir}   (scenario {cfg['scenario']['name']}, backend {cfg['backend']['kind']}, seed {seed})")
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
                next(f, None)
                has_episodes = next(f, None) is not None
        if has_episodes:
            try:
                from plots import generate
                generate([str(run_dir)])
            except Exception as e:
                print(f"\n[warning] training finished, but figure generation failed: {e}",
                      file=sys.stderr)
            else:
                print(f"Figures generated automatically in: {run_dir}/figures")
    print(f"\nDone. Results: {run_dir}/episodes.csv")


if __name__ == "__main__":
    main()
