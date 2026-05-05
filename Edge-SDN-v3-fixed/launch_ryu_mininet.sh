#!/usr/bin/env bash
# Lance Ryu (simple_switch_13) à partir du venv ryu-env.
# Utiliser exactement comme tu le fais déjà :
#     source ryu-env/bin/activate
#     ryu-manager ryu.app.simple_switch_13
set -e

if [ ! -d "ryu-env" ]; then
    echo "venv ryu-env introuvable. Crée-le et installe Ryu d'abord."
    exit 1
fi

# shellcheck disable=SC1091
source ryu-env/bin/activate
echo "[ryu] simple_switch_13 sur :6633"
ryu-manager ryu.app.simple_switch_13
