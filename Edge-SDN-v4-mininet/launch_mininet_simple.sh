#!/usr/bin/env bash
# Lance la topologie Mininet (à exécuter après avoir démarré Ryu dans un autre terminal).
set -e
sudo python3 mininet_topo.py --iot 12 --edge 3 --ap 5 "$@"
