#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(id -u)" -eq 0 ] || { echo "must be run with sudo"; exit 1; }
exec python3 emulation/topology.py "$@"
