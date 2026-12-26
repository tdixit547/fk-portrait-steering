"""
Write one trust-steered run of the toy world (cartoon portraits, no GPU) to runs/demo_synthetic,
so the viewer can be tried on a laptop.

    python scripts/make_demo_trace.py && python -m http.server
    -> http://localhost:8000/viewer/?run=../runs/demo_synthetic
"""

import os
import shutil
import sys
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from portrait_fk.eval.experiment import IMPORTANCE, METHODS  # noqa: E402
from portrait_fk.generate import SteerConfig, steer  # noqa: E402
from portrait_fk.toy import ToyWorld  # noqa: E402
from portrait_fk.trust import balanced_weights, fit_trust  # noqa: E402

world = ToyWorld(n_faces=6, n_prompts=1)
person, *others = world.faces
prompt = world.prompts[0]["prompt"]
cfg = SteerConfig(num_particles=8)

# Learn on the other people when each judge can be believed ...
watched = [
    steer(world.pipe, prompt, world.reward(face, 0, IMPORTANCE), replace(cfg, watch=True), seed=100 * i + s)[1].to_dict()
    for i, face in enumerate(others) for s in range(8)
]
# ... then steer towards this person.
out = os.path.join(ROOT, "runs", "demo_synthetic")
shutil.rmtree(out, ignore_errors=True)
reward = world.reward(person, 0, balanced_weights(watched, IMPORTANCE))
_, tracer = steer(world.pipe, prompt, reward, replace(cfg, **METHODS["trust"]), seed=3, trust=fit_trust(watched), out_dir=out)
print("wrote", out, "| resampled at steps", [s["sampling_idx"] for s in tracer.steps if s["resampled"]])
