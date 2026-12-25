#!/usr/bin/env bash
# Full GPU experiment: checks, synthetic reference faces, sweeps, analysis, zip.
# Safe to re-run: finished runs are skipped.
#   bash scripts/run_experiment.sh [output_dir]     (use a Drive path to survive disconnects)
#   QUICK=1 bash scripts/run_experiment.sh          (minimal end-to-end check first)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-runs/gpu_sweep}"

python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit(f"No usable GPU (torch {torch.__version__}). In Colab: Runtime > Change runtime type > T4 GPU, then set up again.")
print("GPU:", torch.cuda.get_device_name(0))
PY

[ -d third_party/Fk-Diffusion-Steering ] || bash scripts/setup_vendor.sh
python -m pytest -q tests

if ! ls data/faces/*.png data/faces/*.jpg >/dev/null 2>&1; then
  python scripts/make_reference_faces.py --n 4
fi

if [ "${QUICK:-0}" = 1 ]; then
  ARGS=(--particles 4 --lmbdas 10 --div-weights 0 --seeds 0 --max-faces 1 --max-prompts 1)
else
  ARGS=(--particles 2 4 8 --lmbdas 10 --div-weights 0 0.3 --seeds 0 1 --max-faces 4)
fi
python -m portrait_fk.eval.sweep --faces data/faces --prompts configs/prompts.json --out "$OUT/faceid" "${ARGS[@]}"
python -m portrait_fk.eval.analyze "$OUT/faceid/results.csv" | tee "$OUT/faceid/summary.txt"

# Ablation: steering without identity conditioning
python -m portrait_fk.eval.sweep --faces data/faces --prompts configs/prompts.json --out "$OUT/no_faceid" --no-faceid "${ARGS[@]}"
python -m portrait_fk.eval.analyze "$OUT/no_faceid/results.csv" | tee "$OUT/no_faceid/summary.txt"

python -c "import shutil,sys; print('zipped', shutil.make_archive('fk_results', 'zip', sys.argv[1]))" "$OUT"
