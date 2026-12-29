"""
Generate synthetic reference faces with plain SD1.5 (no real people, so no consent
or licensing issues). An image is kept only if insightface finds exactly one reasonably large
face and FaceNet, the independent likeness judge, finds it too. people.json says who is who; the
experiment's prompts use it.

    python scripts/make_reference_faces.py --n 6 --out data/faces
    python scripts/make_reference_faces.py --laptop     # no NVIDIA GPU needed, see portrait_fk/laptop.py
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PEOPLE = [  # two more than the experiment needs, in case no usable face comes out for someone
    "a middle-aged white woman with short grey hair",
    "a young Indian man with curly black hair and a beard",
    "an elderly East Asian man with glasses",
    "a young woman with long red hair and freckles",
    "a middle-aged Black man with a shaved head",
    "a Latina woman in her thirties with braided hair",
    "a young Black woman with short natural hair",
    "a middle-aged Middle Eastern man with a moustache",
]
TEMPLATE = "a studio headshot photograph of {}, facing the camera, neutral expression, even soft lighting, sharp focus, plain grey background"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="data/faces")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--tries", type=int, default=6, help="seeds per person before giving up")
    ap.add_argument("--unet", default=None, help="distilled SD1.x UNet, e.g. nota-ai/bk-sdm-tiny")
    ap.add_argument("--laptop", action="store_true", help="run on an Intel graphics chip")
    args = ap.parse_args()

    import torch

    from portrait_fk.rewards.identity import FaceAnalyzer, FaceNetAnalyzer

    os.makedirs(args.out, exist_ok=True)
    if args.laptop:
        from portrait_fk.laptop import load_laptop_pipeline, wait_for_mains

        wait_for_mains()
        pipe = load_laptop_pipeline()
    else:
        from portrait_fk.vendor import load_pipeline

        pipe = load_pipeline(unet_id=args.unet)
    fa, facenet = FaceAnalyzer("buffalo_l"), FaceNetAnalyzer()
    people = {}
    for p_idx, person in enumerate(PEOPLE):
        if len(people) >= args.n:
            break
        for seed in range(args.tries):
            g = torch.Generator(pipe.device).manual_seed(1000 * p_idx + seed)
            img = pipe(
                prompt=TEMPLATE.format(person),
                negative_prompt="blurry, deformed, cartoon, painting, multiple people, sunglasses",
                num_inference_steps=args.steps, guidance_scale=7.5, generator=g, fkd_args=None, **getattr(pipe, "size", {}),
            ).images[0]
            faces = fa.faces(img)
            width = float(faces[0].bbox[2] - faces[0].bbox[0]) / img.width if faces else 0
            if len(faces) != 1:
                problem = f"{len(faces)} faces"
            elif width < 0.2:  # about 100 of 512 pixels; ArcFace looks at 112
                problem = f"face fills only {width:.0%} of the width"
            elif facenet.embed(img) is None:
                problem = "FaceNet finds no face"
            else:
                path = os.path.join(args.out, f"synthetic_{p_idx:02d}.png")
                img.save(path)
                print("saved", path, "det_score", round(float(faces[0].det_score), 3), flush=True)
                people[f"synthetic_{p_idx:02d}"] = person
                break
            print(f"rejected {person!r} seed {seed}: {problem}", flush=True)
    with open(os.path.join(args.out, "people.json"), "w") as f:
        json.dump(people, f, indent=1)
    print(f"{len(people)} of {args.n} reference faces in {args.out}")
    if len(people) < 2:
        sys.exit("The experiment needs at least 2 faces.")


if __name__ == "__main__":
    main()
