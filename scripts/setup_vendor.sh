#!/usr/bin/env bash
# Fetch the official FK steering code at the commit this project was built against,
# without the 250 MB of sample pictures that come with it.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=9413005dee1e79f80fb4561a4a7ac8eec704281b
CODE=text_to_image/fkd_diffusers
mkdir -p third_party
cd third_party
if [ ! -d "Fk-Diffusion-Steering/$CODE" ]; then
  rm -rf Fk-Diffusion-Steering  # a download that was cut off
  git clone -q --filter=blob:none --no-checkout https://github.com/zacharyhorvitz/Fk-Diffusion-Steering.git
  git -C Fk-Diffusion-Steering sparse-checkout set --no-cone "$CODE/" README.md
  git -C Fk-Diffusion-Steering checkout -q "$COMMIT"
fi
echo "official FK steering code at $(git -C Fk-Diffusion-Steering rev-parse --short HEAD)"
