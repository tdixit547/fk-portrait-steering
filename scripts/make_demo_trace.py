"""
Write a synthetic run (no GPU, no diffusion model) to runs/demo_synthetic so the
viewer can be developed and checked locally. Particles are flat colour images;
the reward prefers warm (red) colours, so you should see red lineages take over.

    python scripts/make_demo_trace.py && python -m http.server
    -> http://localhost:8000/viewer/?run=../runs/demo_synthetic
"""

import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from portrait_fk.tracing import RunTracer, TracedFKD  # noqa: E402

N, T = 8, 50
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "demo_synthetic")

tracer = RunTracer(out_dir=out)
tracer.meta.update(prompt="synthetic demo: reward = warmth", config={"lmbda": 12.0, "potential_type": "max"})


def warmth(imgs):
    r, b = imgs[:, 0].mean((1, 2)), imgs[:, 2].mean((1, 2))
    tracer.component_source = lambda: {"warmth": (r - b).tolist(), "brightness": imgs.mean((1, 2, 3)).tolist()}
    return (r - b) / 2


fkd = TracedFKD(
    potential_type="max", lmbda=12.0, num_particles=N, adaptive_resampling=True,
    resample_frequency=5, resampling_t_start=15, resampling_t_end=40, time_steps=T,
    reward_fn=warmth, device=torch.device("cpu"), tracer=tracer,
)

torch.manual_seed(1)
x = torch.rand(N, 3, 1, 1).expand(N, 3, 32, 32).clone() * 2 - 1
for i in range(T):
    x = (x + 0.08 * torch.randn(N, 3, 1, 1)).clamp(-1, 1).expand(N, 3, 32, 32).clone()
    x, _ = fkd.resample(sampling_idx=i, latents=x, x0_preds=x)

finals = [Image.fromarray(((p.permute(1, 2, 0) + 1) * 127.5).byte().numpy()).resize((128, 128)) for p in x]
tracer.record_final(finals, {"reward": warmth(x).tolist()})
print("wrote", tracer.save())
