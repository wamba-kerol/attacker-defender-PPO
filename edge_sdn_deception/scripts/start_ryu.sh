#!/usr/bin/env bash
# Terminal 1 : contrôleur Ryu de déception (reste actif ; Ctrl-C pour l'arrêter).
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=${RYU_VENV:-ryu-env}
[ -f "$VENV/bin/activate" ] && . "$VENV/bin/activate"
command -v ryu-manager >/dev/null || { echo "ryu-manager introuvable : ./scripts/install_ryu.sh"; exit 1; }
exec ryu-manager --ofp-tcp-listen-port ${OF_PORT:-6633} --wsapi-port ${REST_PORT:-8080} \
     ryu_app/deception_controller.py "$@"
