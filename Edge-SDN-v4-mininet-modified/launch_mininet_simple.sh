#!/usr/bin/env bash
# Lance la topologie Mininet (à exécuter après avoir démarré Ryu dans un autre terminal).
set -e
echo "[mininet] Nettoyage état précédent (mn -c)..."
sudo mn -c >/dev/null 2>&1 || true
sudo python3 mininet_topo.py --iot 100 --edge 20 --ap 10 "$@"
