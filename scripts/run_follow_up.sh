#!/usr/bin/env bash
# What came after the main experiment, on a computer with two graphics cards. At Kaggle ("GPU T4 x2") they take about 3 and 2 hours.
#
#   bash scripts/run_follow_up.sh light MAIN OUT     four faces in one light, and the same with colours changed afterwards; can a judge
#                                                    learn somebody's taste; the portrait tool
#   bash scripts/run_follow_up.sh extras MAIN OUT    the diversity penalty, and steering without FaceID
#
# MAIN is the folder of the finished main experiment, or its unpacked zip. It is only read. Run it again after an interruption:
# it continues where it stopped, only the taste test starts over. QUICK=1 tries every part with a few images.
set -euo pipefail
cd "$(dirname "$0")/.."
PART="$1"; MAIN="$2"; OUT="$3"; QUICK="${QUICK:-0}"
bash scripts/setup_vendor.sh
mkdir -p "$OUT"
# Download the face models before both cards need them: insightface doesn't notice that another program is still unpacking them.
python -c "from portrait_fk.rewards.identity import FaceAnalyzer, FaceNetAnalyzer; FaceAnalyzer(), FaceNetAnalyzer()"
FAILED=0
try() { "$@" || { echo "This has stopped with an error: $*"; FAILED=1; }; }  # for what the other steps don't need

light() {
  if [ "$QUICK" = 1 ]; then FEW="--pairs 2"; REPEATS_0="0"; REPEATS_1="1"; PEOPLE="--each 1"
  else FEW=""; REPEATS_0="0 1 2 3"; REPEATS_1="4 5 6 7"; PEOPLE=""; fi

  if [ ! -f "$OUT/four_faces/images.csv" ]; then
    half() { CUDA_VISIBLE_DEVICES=$1 python scripts/four_faces.py make "$MAIN" --faces "$MAIN/faces" --out "$OUT/half_$1" $FEW --repeats $2; }
    half 0 "$REPEATS_0" & A=$!
    half 1 "$REPEATS_1" & B=$!
    wait $A; wait $B
    mkdir -p "$OUT/four_faces"
    for half in half_0 half_1; do cp -r "$OUT/$half/plan.json" "$OUT/$half/runs" "$OUT/four_faces/"; done
    { cat "$OUT/half_0/images.csv"; tail -n +2 "$OUT/half_1/images.csv"; } > "$OUT/four_faces/images.part"
    mv "$OUT/four_faces/images.part" "$OUT/four_faces/images.csv"
    rm -r "$OUT/half_0" "$OUT/half_1"
  fi
  python scripts/four_faces.py score "$MAIN" --out "$OUT/four_faces"

  python -m pip install -q -r requirements-personal.txt
  taste() { python scripts/taste_test.py "$1" --out "$OUT/taste" "${@:2}"; }
  (
    export CUDA_VISIBLE_DEVICES=1
    try taste portraits "$OUT/four_faces" --judge large
    try taste people --judge large $PEOPLE
    exit $FAILED
  ) & LARGE=$!
  export CUDA_VISIBLE_DEVICES=0

  # The portrait tool: with a look in words, with the light of any picture, and further down with somebody's taste.
  FACE="$(ls "$MAIN"/faces/*.png | head -n 1)"
  WHO="$(python -c "import sys; from portrait_fk.faceid import who_is_who; print(who_is_who(sys.argv[1]).get(sys.argv[2], ''))" "$MAIN/faces" "$(basename "$FACE" .png)")"
  studio() { python -m portrait_fk.studio "$FACE" --person "$WHO" --out "$OUT/studio/$1" "${@:2}"; }
  mkdir -p "$OUT/studio"
  python -c "import sys, skimage; from PIL import Image; Image.fromarray(skimage.data.rocket()).save(sys.argv[1])" "$OUT/studio/rocket.jpg"
  try studio look --look "neon night"
  try studio light_from --light-from "$OUT/studio/rocket.jpg"

  try python scripts/colours_afterwards.py "$MAIN" --four "$OUT/four_faces" --faces "$MAIN/faces" --out "$OUT/colours"
  try taste people --judge small clip average $PEOPLE
  taste portraits "$OUT/four_faces" --judge small clip laptop
  try taste steer "$OUT/four_faces" --after "$MAIN" --faces "$MAIN/faces" $FEW
  try wait $LARGE
  taste score "$OUT/four_faces" --after "$MAIN"
  try studio taste --likes "$OUT/taste/liked" --dislikes "$OUT/taste/disliked" --calibration "$OUT/taste/judge_small.json"
}

extras() {
  experiment() { python -m portrait_fk.eval.experiment --faces "$MAIN/faces" "$@"; }
  ALL="official steady trust two_parents trust_diverse"
  if [ "$QUICK" = 1 ]; then
    FEW="--max-faces 2 --max-prompts 1 --seeds 1 --pool 1"
    CUDA_VISIBLE_DEVICES=0 experiment --out "$OUT/diversity" --methods $ALL $FEW & A=$!
    CUDA_VISIBLE_DEVICES=1 experiment --out "$OUT/no_faceid" --no-faceid --methods official two_parents $FEW & B=$!
  else
    if [ ! -d "$OUT/diversity" ]; then  # one more method for the main experiment
      cp -r "$MAIN" "$OUT/diversity.part"
      mv "$OUT/diversity.part" "$OUT/diversity"
    fi
    CUDA_VISIBLE_DEVICES=0 experiment --out "$OUT/diversity" --methods $ALL & A=$!
    CUDA_VISIBLE_DEVICES=1 experiment --out "$OUT/no_faceid" --no-faceid --methods official two_parents --seeds 2 --pool 2 & B=$!
  fi
  try wait $A
  try wait $B
  try python -m portrait_fk.eval.report "$OUT/diversity"
  try python -m portrait_fk.eval.report "$OUT/no_faceid"
}

"$PART"
exit $FAILED
