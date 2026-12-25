"""
Generate synthetic reference faces with plain SD1.5 (no real people, so no consent
or licensing issues), keeping only images where insightface finds exactly one
reasonably large face.

    python scripts/make_reference_faces.py --n 3 --out data/faces
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PEOPLE = [
    "a middle-aged woman with short grey hair",
    "a young man with curly black hair and a beard",
    "an elderly man with glasses",
    "a young woman with long red hair and freckles",
    "a middle-aged man with a shaved head",
    "a woman in her thirties with braided hair",
]
TEMPLATE = "a studio headshot photograph of {}, facing the camera, neutral expression, even soft lighting, sharp focus, plain grey background"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--out", default="data/faces")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--tries", type=int, default=3, help="seeds per person before giving up")
    ap.add_argument("--unet", default=None, help="distilled SD1.x UNet, e.g. nota-ai/bk-sdm-tiny")
    args = ap.parse_args()

    import numpy as np
    import torch

    from portrait_fk.rewards.identity import FaceAnalyzer
    from portrait_fk.vendor import load_pipeline

    os.makedirs(args.out, exist_ok=True)
    pipe = load_pipeline(unet_id=args.unet)
    fa = FaceAnalyzer("buffalo_l")
    made = 0
    for p_idx, person in enumerate(PEOPLE):
        if made >= args.n:
            break
        for seed in range(args.tries):
            g = torch.Generator(pipe.device).manual_seed(1000 * p_idx + seed)
            img = pipe(
                prompt=TEMPLATE.format(person),
                negative_prompt="blurry, deformed, cartoon, painting, multiple people, sunglasses",
                num_inference_steps=args.steps, guidance_scale=7.5, generator=g, fkd_args=None,
            ).images[0]
            faces = fa.app.get(np.asarray(img)[:, :, ::-1])
            big = [f for f in faces if (f.bbox[2] - f.bbox[0]) > 0.25 * img.width]
            if len(faces) == 1 and big:
                path = os.path.join(args.out, f"synthetic_{p_idx:02d}.png")
                img.save(path)
                print("saved", path, "det_score", round(float(faces[0].det_score), 3))
                made += 1
                break
            print(f"rejected {person!r} seed {seed}: {len(faces)} faces")
    print(f"{made} reference faces in {args.out}")


if __name__ == "__main__":
    main()
