"""
Experiment sweep: FK steering vs. unsteered best-of-N at matched particle counts.

Usage (on a GPU runtime):
    python -m portrait_fk.eval.sweep --faces data/faces --prompts configs/prompts.json \
        --out runs/sweep1 --particles 2 4 8 --lmbdas 5 10 --seeds 0 1 2

Each run writes runs/<...>/trace.json + images (viewable in viewer/index.html);
all metrics go to <out>/results.csv, one row per (face, prompt, seed, config).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from dataclasses import asdict, replace

from PIL import Image

from portrait_fk.eval.metrics import Evaluator, select_best
from portrait_fk.faceid import faceid_embeds, load_faceid_adapter
from portrait_fk.generate import SteerConfig, steer
from portrait_fk.rewards.composite import build_portrait_reward
from portrait_fk.vendor import load_pipeline


def configs(particles, lmbdas, potentials, div_weights, base: SteerConfig):
    """Yields (name, SteerConfig, diversity_weight). Baseline first for each N."""
    for n in particles:
        yield f"base_n{n}", replace(base, num_particles=n, use_smc=False), 0.0
        for lm, pot, dw in itertools.product(lmbdas, potentials, div_weights):
            yield f"fk_n{n}_l{lm}_{pot}_div{dw}", replace(base, num_particles=n, lmbda=lm, potential_type=pot), dw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", required=True, help="folder of reference face images (you must have consent/licence)")
    ap.add_argument("--prompts", required=True, help='JSON list of {"prompt": ..., "vibe": ...}')
    ap.add_argument("--out", required=True)
    ap.add_argument("--particles", type=int, nargs="+", default=[4])
    ap.add_argument("--lmbdas", type=float, nargs="+", default=[10.0])
    ap.add_argument("--potentials", nargs="+", default=["max"])
    ap.add_argument("--div-weights", type=float, nargs="+", default=[0.0, 0.3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--time-steps", type=int, default=50)
    ap.add_argument("--no-faceid", action="store_true", help="disable IP-Adapter-FaceID conditioning (ablation)")
    ap.add_argument("--faceid-scale", type=float, default=0.6)
    ap.add_argument("--max-faces", type=int, default=None)
    ap.add_argument("--size", type=int, default=None, help="image height/width (default: 512)")
    ap.add_argument("--unet", default=None, help="distilled SD1.x UNet, e.g. nota-ai/bk-sdm-tiny (needs --no-faceid)")
    ap.add_argument("--max-prompts", type=int, default=None)
    ap.add_argument("--no-quality", action="store_true", help="drop PickScore from reward and eval (saves ~2-4 GB)")
    ap.add_argument("--reward-clip", default="openai/clip-vit-large-patch14",
                    help="CLIP used for steering; eval always uses ViT-B/16, so don't pass that here")
    ap.add_argument("--quality-metric", default="PickScore",
                    help='use "ImageReward" for an eval metric independent of the PickScore reward term')
    args = ap.parse_args()
    if args.unet and not args.no_faceid:
        ap.error("--unet needs --no-faceid: FaceID weights only fit the full SD1.5 UNet")

    os.makedirs(args.out, exist_ok=True)
    prompts = json.load(open(args.prompts))[: args.max_prompts]
    faces = sorted(f for f in os.listdir(args.faces) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    faces = faces[: args.max_faces] if args.max_faces else faces

    pipe = load_pipeline(unet_id=args.unet)
    if not args.no_faceid:
        load_faceid_adapter(pipe, scale=args.faceid_scale)
    base = SteerConfig.for_steps(args.time_steps, height=args.size, width=args.size)

    csv_path = os.path.join(args.out, "results.csv")
    writer, fh = None, open(csv_path, "a", newline="")
    done = set()
    if os.path.getsize(csv_path) > 0:  # resume: skip rows already written (Colab sessions die)
        with open(csv_path) as f:
            done = {r["run_id"] for r in csv.DictReader(f)}

    for face_file in faces:
        face = Image.open(os.path.join(args.faces, face_file)).convert("RGB")
        embeds = None if args.no_faceid else faceid_embeds(face, pipe)
        for p_idx, item in enumerate(prompts):
            evaluator = Evaluator(reference_face=face, vibe_text=item.get("vibe"), quality_metric=None if args.no_quality else args.quality_metric)
            for dw in sorted(set(args.div_weights) | {0.0}):
                reward = build_portrait_reward(
                    reference_face=face, vibe_text=item.get("vibe"), weights={"diversity": dw},
                    include_quality=not args.no_quality, clip_model=args.reward_clip,
                )
                for name, cfg, cfg_dw in configs(args.particles, args.lmbdas, args.potentials, args.div_weights, base):
                    if cfg_dw != dw:
                        continue
                    for seed in args.seeds:
                        run_id = f"{os.path.splitext(face_file)[0]}/p{p_idx}/{name}/s{seed}"
                        if run_id in done:
                            continue
                        run_dir = os.path.join(args.out, "runs", run_id)
                        images, tracer = steer(
                            pipe, item["prompt"], reward, cfg, seed=seed,
                            ip_adapter_image_embeds=embeds, out_dir=run_dir,
                        )
                        trace = tracer.to_dict()
                        sel = select_best(tracer.final_components(), reward.weights)
                        metrics = evaluator(images, item["prompt"], trace=trace, select_idx=sel)
                        row = {"run_id": run_id, "face": face_file, "prompt_idx": p_idx, "config": name,
                               "seed": seed, "diversity_weight": dw, "faceid": not args.no_faceid,
                               **{f"cfg_{k}": v for k, v in asdict(cfg).items()}, **metrics}
                        if writer is None:
                            writer = csv.DictWriter(fh, fieldnames=list(row), extrasaction="ignore")
                            if not done:
                                writer.writeheader()
                        writer.writerow(row)
                        fh.flush()
                        print(run_id, {k: round(v, 3) for k, v in metrics.items() if isinstance(v, float)})
    fh.close()
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
