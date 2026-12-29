#!/usr/bin/env bash
# Installs everything the laptop version needs into .venv. Needs Python 3.10 or newer, but no NVIDIA GPU and no compiler.
#
#   bash scripts/setup_laptop.sh
#
# The models (about 5 GB) are downloaded the first time they are used.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/setup_vendor.sh
[ -d .venv ] || python -m venv .venv
PYTHON=.venv/bin/python
if [ -x .venv/Scripts/python.exe ]; then PYTHON=.venv/Scripts/python.exe; fi

"$PYTHON" -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
"$PYTHON" -m pip install -r requirements-laptop.txt
"$PYTHON" -m pip install --no-deps -r requirements-judges.txt

"$PYTHON" scripts/get_insightface.py
echo "Ready. Next: bash scripts/run_laptop.sh"
