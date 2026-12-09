#!/usr/bin/env bash
# Terminal 2 : topologie Mininet (reste active). À lancer APRÈS Ryu, en root.
#   sudo ./scripts/start_mininet.sh              # 32 nœuds par défaut
#   sudo ./scripts/start_mininet.sh --cli        # avec la console Mininet
#   sudo ./scripts/start_mininet.sh --datapath user   # conteneur sans module noyau OVS
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(id -u)" -eq 0 ] || { echo "à lancer avec sudo"; exit 1; }
exec python3 emulation/topology.py "$@"
