#!/usr/bin/env bash
# The whole experiment on a computer with two graphics cards, such as Kaggle's "GPU T4 x2": 5 hours there.
#
#   bash scripts/run_two_gpus.sh OUT           run it again after an interruption, it continues
#   QUICK=1 bash scripts/run_two_gpus.sh OUT   a few images into OUT_quick, to try every part
#
# Card 1 does what run_experiment.sh does.
# Card 2 meanwhile tests on all 24 face-prompt pairs whether a portrait can have two parents (OUT_family). When the plain runs
# of card 1 are complete, it makes four more repeats for the two methods of the main comparison (OUT_more).
# At the end, OUT_both gets the results page with all eight repeats.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-runs/main}"
if [ "${QUICK:-0}" = 1 ]; then
  BASE="$OUT"; OUT="${OUT}_quick"; PLAIN=2
  FAMILY="--max-faces 2 --looks 0 --moments 15:30"
  REPEATS="--max-faces 2 --max-prompts 1 --pool 1 --first-seed 1 --seeds 2"
else
  BASE="$OUT"; PLAIN=96
  FAMILY="--max-faces 6 --moments 15:15 15:30 30:30 40:40"
  REPEATS="--first-seed 4 --seeds 8"
fi

CUDA_VISIBLE_DEVICES=0 bash scripts/run_experiment.sh "$BASE" &
FIRST=$!

plain_runs() { awk -F, '$2 == "plain" && $6 == 3' "$OUT/images.csv" 2>/dev/null | wc -l; }  # 3: the last image of a run
wait_for_plain() {
  until [ "$(plain_runs)" -ge "$1" ]; do
    kill -0 $FIRST 2>/dev/null || { echo "The first card has stopped."; exit 1; }
    sleep 10
  done
}
traces() {  # what the judges said about every preview, without the pictures: traces FROM TO METHODS
  mkdir -p "$2"
  (cd "$1" && find $3 -name trace.json -print0 | tar --null -T - -cf -) | tar -xf - -C "$2"
}

(
  export CUDA_VISIBLE_DEVICES=1
  wait_for_plain 1  # by then all models have been downloaded
  python scripts/two_parent_test.py --out "${OUT}_family" make --faces "$OUT/faces" --time-steps 50 $FAMILY
  python scripts/two_parent_test.py --out "${OUT}_family" score --show 1
  tar -czf "${OUT}_family.tgz" --exclude='*.png' -C "$(dirname "$OUT")" "$(basename "$OUT")_family"

  wait_for_plain $PLAIN
  if [ ! -f "${OUT}_more/images.csv" ]; then
    traces "$OUT" "${OUT}_more" runs/plain
    grep -E '^(run_id|plain/)' "$OUT/images.csv" > "${OUT}_more/images.csv"
  fi
  python -m portrait_fk.eval.experiment --out "${OUT}_more" --faces "$OUT/faces" --methods official two_parents $REPEATS
) &
SECOND=$!

ALL=1
wait $FIRST || { echo "The first card has stopped with an error."; ALL=0; }
wait $SECOND || { echo "The second card has stopped with an error."; ALL=0; }
[ $ALL = 1 ] || exit 1

traces "$OUT" "${OUT}_both" runs
traces "${OUT}_more" "${OUT}_both" runs
cp "$OUT/plan.json" "${OUT}_both/"
{ cat "$OUT/images.csv"; grep -vE '^(run_id|plain/)' "${OUT}_more/images.csv"; } > "${OUT}_both/images.csv"
python -m portrait_fk.eval.report "${OUT}_both"
python scripts/pack_results.py "${OUT}_both" "${OUT}_both.zip"
