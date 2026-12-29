#!/usr/bin/env bash
# The whole experiment on a GPU: checks, reference faces, plain and steered runs, report, and every face in every light.
# What is worth taking home is then packed into OUT.zip.
#
#   QUICK=1 bash scripts/run_experiment.sh OUT    40 images into OUT_quick: tries every part, predicts the full time
#   bash scripts/run_experiment.sh OUT            1,920 images; run it again after a disconnect, it continues
#   EXTRAS=1 bash scripts/run_experiment.sh OUT   afterwards: the diversity penalty, and steering without FaceID
#
# Run scripts/setup_gpu.sh first. No NVIDIA GPU? See scripts/run_laptop.sh.
#
# Use an OUT folder that survives a disconnect, e.g. on Google Drive.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-runs/main}"
QUICK="${QUICK:-0}"
EXTRAS="${EXTRAS:-0}"
if [ "$QUICK" = 1 ]; then OUT="${OUT}_quick"; fi

python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit(f"No usable GPU (torch {torch.__version__}). In Colab: Runtime > Change runtime type > T4 GPU, then set up again.")
print("GPU:", torch.cuda.get_device_name(0))
PY

bash scripts/setup_vendor.sh
if [ "$QUICK" = 1 ]; then python -m pytest -q tests/test_tracing.py tests/test_numerics.py tests/test_trust.py tests/test_parts.py tests/test_judges.py; fi

# The faces are kept next to the results, so a restart uses the same ones.
if [ ! -d "$OUT/faces" ]; then
  rm -rf "$OUT/faces.part"
  mkdir -p "$OUT/faces.part"
  OWN="$(find data/faces -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' \))"
  if [ -n "$OWN" ]; then
    echo "$OWN" | while IFS= read -r f; do cp "$f" "$OUT/faces.part/"; done
    if [ -f data/faces/people.json ]; then cp data/faces/people.json "$OUT/faces.part/"; fi
  else
    if [ "$QUICK" = 1 ]; then N=2; else N=6; fi
    python scripts/make_reference_faces.py --n "$N" --out "$OUT/faces.part"
  fi
  mv "$OUT/faces.part" "$OUT/faces"
fi

experiment() { python -m portrait_fk.eval.experiment --faces "$OUT/faces" "$@"; }

if [ "$QUICK" = 1 ]; then
  experiment --out "$OUT" --max-faces 2 --max-prompts 1 --seeds 1 --pool 1
elif [ "$EXTRAS" = 1 ]; then
  experiment --out "$OUT" --methods official steady trust two_parents trust_diverse
  experiment --out "$OUT/no_faceid" --no-faceid --methods official two_parents --seeds 2
  python -m portrait_fk.eval.report "$OUT/no_faceid" > /dev/null
else
  experiment --out "$OUT"
fi

python -m portrait_fk.eval.report "$OUT"
python scripts/two_parent_test.py --out "$OUT/mix" grid --faces "$OUT/faces" --time-steps 50 --calibration "$OUT/calibration.json"
python scripts/pack_results.py "$OUT" "$OUT.zip"
