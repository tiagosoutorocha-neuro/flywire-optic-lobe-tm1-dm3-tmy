#!/usr/bin/env bash
# Creates .venv, installs dependencies and the project package, registers the Jupyter kernel.
# Usage (from the repository root):  bash scripts/setup_env.sh [python-executable]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${1:-python3.11}"
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
.venv/bin/python -m ipykernel install --user --name ol-connectome --display-name "Python (ol-connectome)"
.venv/bin/python -c "import ol_connectome, navis, flybrains; print('Environment OK')"
