#!/usr/bin/env bash
# Installs everything for a computer with an NVIDIA graphics card, such as Colab, into the Python that is active now.
# PyTorch must be there already; on Colab it is.
#
#   bash scripts/setup_gpu.sh
#
# The models (about 9 GB) are downloaded the first time they are used.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/setup_vendor.sh
python -m pip install -q -r requirements.txt
python -m pip install -q --no-deps -r requirements-judges.txt
python scripts/get_insightface.py
python - <<'PY'
import diffusers, onnxruntime, torch, transformers
from portrait_fk.rewards.identity import import_insightface

import_insightface()
print(f"Ready: torch {torch.__version__}, diffusers {diffusers.__version__}, transformers {transformers.__version__}, onnxruntime {onnxruntime.__version__}")
PY
