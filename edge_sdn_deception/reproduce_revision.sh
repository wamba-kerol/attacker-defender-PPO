#!/usr/bin/env bash
# Reproduit TOUTES les expériences de la révision (Scientific Reports) sur le backend sim.
# Budget : 5 000 épisodes par phase (configs/default.yaml). Durée indicative : plusieurs jours
# sur 2 cœurs CPU (environ 2 h par graine et par scénario). Lancer dans tmux/screen.
#   ./reproduce_revision.sh            # tout
#   EP3=5000 SEEDS=10 ./reproduce_revision.sh
set -euo pipefail
cd "$(dirname "$0")"
EP3=${EP3:-5000}          # épisodes de phase 3 (fixé AVANT de regarder les résultats, ne plus changer)
SEEDS=${SEEDS:-10}
JOBS=${JOBS:-2}

for S in iot edge; do
  # R2-Q5 : 10 graines indépendantes, protocole complet en 3 phases
  python3 experiments.py seeds --scenario $S --n $SEEDS --jobs $JOBS --set training.episodes_phase3=$EP3
  python3 experiments.py stats "runs/seeds_$S/s*" --out results/$S
  # R1 + R2-Q7 : défenseur vs attaquants hors pool + baselines réimplémentées + borne omnisciente
  python3 experiments.py holdout runs/seeds_$S/s0 --out results/$S/holdout
  # R2-Q6 : ablation honeypot / MTD / réflexe (3 graines par variante)
  python3 experiments.py ablation --scenario $S --seeds 0,1,2 --jobs $JOBS --episodes3 $EP3 \
      --init-attacker runs/seeds_$S/s0/models/attacker_phase2.zip --out results/$S/ablation
  # R2-Q3 : sensibilité aux récompenses et seuils (3 graines par variante)
  python3 experiments.py sensitivity --scenario $S --seeds 0,1,2 --jobs $JOBS --episodes3 $EP3 \
      --init-attacker runs/seeds_$S/s0/models/attacker_phase2.zip --out results/$S/sensitivity
  # R2-Q8 : IDS imparfait (faux positifs / faux négatifs)
  python3 experiments.py ids runs/seeds_$S/s0 --out results/$S/ids
done
# R2-Q10 : passage à l'échelle 32 -> 320 nœuds
python3 experiments.py scaling --out results
echo "R2-Q9 (latence réelle) : lancer Ryu + Mininet puis  python3 experiments.py latency --n 200"
