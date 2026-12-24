#!/usr/bin/env bash
# Clone the official FK steering repo at the commit this project was built against.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=9413005dee1e79f80fb4561a4a7ac8eec704281b
mkdir -p third_party
if [ ! -d third_party/Fk-Diffusion-Steering ]; then
  git clone https://github.com/zacharyhorvitz/Fk-Diffusion-Steering.git third_party/Fk-Diffusion-Steering
fi
git -C third_party/Fk-Diffusion-Steering fetch --depth 1 origin "$COMMIT" 2>/dev/null || true
git -C third_party/Fk-Diffusion-Steering checkout -q "$COMMIT"
echo "vendored FK steering at $COMMIT"
