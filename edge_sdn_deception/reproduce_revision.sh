#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
EP3=${EP3:-5000}
SEEDS=${SEEDS:-10}
JOBS=${JOBS:-2}

for S in iot edge; do
  python3 experiments.py seeds --scenario $S --n $SEEDS --jobs $JOBS --set training.episodes_phase3=$EP3
  python3 experiments.py stats "runs/seeds_$S/s*" --out results/$S
  python3 experiments.py holdout runs/seeds_$S/s0 --out results/$S/holdout
  python3 experiments.py ablation --scenario $S --seeds 0,1,2 --jobs $JOBS --episodes3 $EP3 \
      --init-attacker runs/seeds_$S/s0/models/attacker_phase2.zip --out results/$S/ablation
  python3 experiments.py sensitivity --scenario $S --seeds 0,1,2 --jobs $JOBS --episodes3 $EP3 \
      --init-attacker runs/seeds_$S/s0/models/attacker_phase2.zip --out results/$S/sensitivity
  python3 experiments.py ids runs/seeds_$S/s0 --out results/$S/ids
done
python3 experiments.py scaling --out results
echo "R2-Q9 (real latency): start Ryu + Mininet, then  python3 experiments.py latency --n 200"
