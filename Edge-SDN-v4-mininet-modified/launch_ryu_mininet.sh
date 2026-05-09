#!/usr/bin/env bash
# Lance Ryu (simple_switch_13 + ofctl_rest) à partir du venv ryu-env.
# Utiliser exactement comme tu le fais déjà :
#     source ryu-env/bin/activate
#     ryu-manager ryu.app.simple_switch_13 ryu.app.ofctl_rest
set -e

if [ ! -d "ryu-env" ]; then
    echo "venv ryu-env introuvable. Crée-le et installe Ryu d'abord."
    exit 1
fi

# shellcheck disable=SC1091
cd 
source ryu-env/bin/activate
echo "[ryu] simple_switch_13 + ofctl_rest sur :6633 / REST :8080"
ryu-manager ryu.app.simple_switch_13 ryu.app.ofctl_rest --ofp-tcp-listen-port 6633 --wsapi-port 8080