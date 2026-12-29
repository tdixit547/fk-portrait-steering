#!/usr/bin/env bash
# The experiment on a laptop with an Intel graphics chip: reference faces, all runs, independent marks, report.
#
#   bash scripts/run_laptop.sh OUT            576 images, about 5 hours; run it again after an interruption, it continues
#   SEEDS=2 bash scripts/run_laptop.sh OUT    adds a second repeat of every steered run (384 more images)
#
# It pauses while the laptop is unplugged and leaves the screen and other programs the first turn on the
# graphics chip, but it needs about 3 GB of memory. The model is smaller than in run_experiment.sh, see portrait_fk/laptop.py.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-runs/laptop}"
PYTHON=python
for venv in .venv/Scripts/python.exe .venv/bin/python; do if [ -x "$venv" ]; then PYTHON="$venv"; fi; done

bash scripts/setup_vendor.sh
if [ ! -d "$OUT/faces" ]; then
  rm -rf "$OUT/faces.part"
  "$PYTHON" scripts/make_reference_faces.py --laptop --n 6 --out "$OUT/faces.part"
  mv "$OUT/faces.part" "$OUT/faces"
fi
"$PYTHON" -m portrait_fk.eval.experiment --laptop --seeds "${SEEDS:-1}" --faces "$OUT/faces" --out "$OUT"
"$PYTHON" -m portrait_fk.eval.mark "$OUT"
"$PYTHON" -m portrait_fk.eval.report "$OUT"
