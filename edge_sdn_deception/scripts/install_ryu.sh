#!/usr/bin/env bash
set -euo pipefail
PY=${PYTHON:-}
if [ -z "$PY" ]; then
  for c in python3.9 python3.8; do command -v $c >/dev/null && PY=$c && break; done
fi
[ -z "$PY" ] && { echo "Python 3.8/3.9 not found. E.g.: sudo apt install python3.9 python3.9-venv"; exit 1; }
cd "$(dirname "$0")/.."
$PY -m venv ryu-env
. ryu-env/bin/activate
pip install -q "pip<24" "setuptools==57.5.0" wheel pbr
PBR_VERSION=4.34 pip install -q --no-build-isolation ryu==4.34 "eventlet==0.30.2" "dnspython<2.3" webob
python -c "import ryu, eventlet; print('Ryu OK —', 'eventlet', eventlet.__version__)"
