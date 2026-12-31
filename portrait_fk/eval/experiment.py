"""
The main experiment, in two stages.

  1. plain    Generate without steering, but let the judges score every preview. These runs give
              the best-of-N baseline, the trust curves and each judge's scale.
  2. steered  The same faces, prompts and seeds under each steering method:
                official       the paper's recipe: running-max potential, fixed strength
                steady         same selection pressure at every check, early scores at face value
                trust          steady + WHEN: early scores translated by the trust curves
                two_parents    trust + WHERE: every face judged in the best light on offer, which its child then gets
                trust_diverse  trust + the pairwise diversity penalty (optional extra)

Whatever is measured for steering towards one face is always fitted on the *other* faces.

    python -m portrait_fk.eval.experiment --out runs/main               # NVIDIA GPU
    python -m portrait_fk.eval.experiment --out runs/laptop --laptop    # smaller model, no NVIDIA GPU needed
    python -m portrait_fk.eval.experiment --out runs/toy --toy          # cartoon rehearsal, about a minute
    python -m portrait_fk.eval.report runs/main                         # numbers, tables and charts

Finished runs are skipped on restart, and seeds are the outer loop, so stopping early still
leaves a balanced (interim) result.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import zlib
from collections import Counter
from dataclasses import dataclass, replace
from typing import Dict, List

from portrait_fk.faceid import about
from portrait_fk.generate import SteerConfig, steer
from portrait_fk.parts import CUTS, PartTable, best_cut
from portrait_fk.tracing import final_components, lineage_roots, load_trace
from portrait_fk.trust import TrustTable, balanced_weights, fit_trust

# How much each quality matters, per standard deviation of its judge's scores. A choice, not a tuned value.
IMPORTANCE = {"identity": 1.0, "lighting": 0.5, "quality": 0.5}
DIVERSITY = 0.3
TASTE = 1.0  # one person's own taste, if it is known (rewards/personal.py)
# The paper uses lambda=10 on ImageReward. Its SD1.5 table (one sample 0.187, best of 4 0.737) implies a
# spread of about 0.53 between images of one prompt, so its strength is about 5 per standard deviation.
PAPER_STRENGTH = 5.0
STEADY = dict(potential_type="diff", ess_target=1.5)
METHODS = {
    "official": dict(potential_type="max", lmbda=PAPER_STRENGTH),
    "steady": STEADY,
    "trust": STEADY,
    "two_parents": STEADY,
    "trust_diverse": STEADY,
}
JUDGES = list(IMPORTANCE)
FIELDS = (
    ["run_id", "method", "face", "prompt_idx", "seed", "slot"]
    + [f"steer_{k}" for k in JUDGES + ["diversity"]]
    + [f"judge_{k}" for k in JUDGES + ["face_found", "similarity"]]
    + ["resamples", "families", "swaps", "wall_seconds", "check_seconds"]
)


class RealWorld:
    """Real portraits: Stable Diffusion with FaceID and the real judges, on an NVIDIA GPU or a laptop."""

    toy = False

    def __init__(self, faces_dir, prompts_path, max_faces, max_prompts, faceid=True, quality_judge="ImageReward", laptop=False):
        from PIL import Image

        from portrait_fk.memo import UNetMemo

        files = sorted(f for f in os.listdir(faces_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
        self._images = {
            os.path.splitext(f)[0]: Image.open(os.path.join(faces_dir, f)).convert("RGB") for f in files[:max_faces]
        }
        self.faces = list(self._images)
        need_two_faces(self.faces)
        with open(prompts_path) as f:
            self.prompts = json.load(f)[:max_prompts]
        # A laptop has no room for PickScore, nor for the independent judges next to the image model: they mark
        # everything afterwards, see eval/mark.py.
        self.laptop, self.quality_judge = laptop, quality_judge
        self.steering_quality = "Aesthetic" if laptop else "PickScore"
        self._embeds = {}
        from portrait_fk.faceid import faceid_embeds, load_faceid_adapter, who_is_who

        self.people = who_is_who(faces_dir)
        if laptop:
            from portrait_fk.laptop import load_laptop_pipeline

            self.pipe = load_laptop_pipeline()  # has FaceID built in
        else:
            from portrait_fk.vendor import load_pipeline

            self.pipe = load_pipeline()
            if faceid:
                load_faceid_adapter(self.pipe)
        self.pipe.memo = UNetMemo(self.pipe.unet)
        if faceid:
            self._embeds = {f: faceid_embeds(im, self.pipe) for f, im in self._images.items()}
        # Load every judge now: a missing package should stop us before the first image, not after it.
        self.reward(self.faces[0], 0, {k: 1.0 for k in JUDGES + ["diversity"]})
        self.judges(self.faces[0], 0)

    def embeds(self, face):
        return self._embeds.get(face)

    def target_picture(self, face: str, p_idx: int):
        """What the report shows next to the results."""
        return self._images[face]

    def reward(self, face: str, p_idx: int, weights: Dict[str, float]):
        from portrait_fk.rewards.composite import build_portrait_reward

        return build_portrait_reward(
            reference_face=self._images[face], light=self.prompts[p_idx]["light"], quality=self.steering_quality,
            weights={k: weights.get(k, 0.0) for k in JUDGES + ["diversity"]},
        )

    def judges(self, face: str, p_idx: int):
        if self.laptop:
            return lambda images, prompt: {}
        from portrait_fk.eval.metrics import Judges

        return Judges(self._images[face], self.prompts[p_idx]["light"], quality=self.quality_judge)


def open_world(plan: dict, faces: str, prompts: str):
    """The toy world or the real one, as the options of an experiment say, or its plan.json."""
    if plan["toy"]:
        from portrait_fk.toy import ToyWorld

        return ToyWorld(plan["max_faces"], plan["max_prompts"], plan["toy_caution"], plan["toy_leak"])
    return RealWorld(faces, prompts, plan["max_faces"], plan["max_prompts"], not plan["no_faceid"], plan["quality_judge"], plan["laptop"])


def need_two_faces(faces) -> None:
    if len(faces) < 2:
        raise SystemExit(f"Need at least 2 faces, found {len(faces)}: trust for one face is fitted on the others.")


@dataclass
class Calibration:
    """What the plain runs of the other faces teach about the judges."""

    others: List[dict]
    trust: TrustTable  # when each judge can see

    def weights(self, importance: Dict[str, float]) -> Dict[str, float]:
        return balanced_weights(self.others, importance)

    def parts(self, importance: Dict[str, float]) -> PartTable:  # where each judge looks
        return best_cut(self.others, self.weights(importance))


def calibrate(plain: Dict[str, List[dict]]) -> Dict[str, Calibration]:
    """One calibration per face, fitted without that face's own runs."""
    need_two_faces(plain)
    others = {face: [t for f, traces in plain.items() if f != face for t in traces] for face in plain}
    return {face: Calibration(traces, fit_trust(traces)) for face, traces in others.items()}


def with_taste(weights: Dict[str, float], scale: Dict[str, float], spread: float) -> Dict[str, float]:
    """The usual reward weights, plus those for a taste whose scores typically differ by `spread` between plain portraits."""
    from portrait_fk.rewards.personal import SAME_EYES

    one = weights["identity"] * scale["identity"] / IMPORTANCE["identity"]  # what an importance of 1 is worth
    return {**weights, **dict.fromkeys(SAME_EYES, TASTE * one / spread)}


def watched(base: SteerConfig) -> SteerConfig:
    """A plain run whose previews are scored from 10% to 90% of the way, to see the whole trust curve."""
    tenth = max(1, round(0.1 * base.time_steps))
    return replace(base, watch=True, resampling_t_start=tenth, resampling_t_end=base.time_steps - tenth, resample_frequency=tenth, swap_tests=CUTS)


LAPTOP = dict(time_steps=30, seeds=1, pool=2)  # what a laptop can do in one night


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--laptop", action="store_true", help="a smaller Stable Diffusion on an Intel graphics chip, with fewer steps and runs")
    ap.add_argument("--toy", action="store_true", help="cartoon world with an exact denoiser; no GPU or downloads")
    ap.add_argument("--toy-caution", type=float, default=0.0, help="0: judges overrate blurry previews, 1: they don't")
    ap.add_argument("--toy-leak", type=float, default=0.05, help="how much light and the rest blend into each other, so that they can't be swapped cleanly; 0: not at all")
    ap.add_argument("--faces", default="data/faces", help="folder of reference faces (you need consent or a licence)")
    ap.add_argument("--prompts", default="configs/prompts.json", help='JSON list of {"prompt": ..., "light": {...}}')
    ap.add_argument("--max-faces", type=int, default=6)
    ap.add_argument("--max-prompts", type=int, default=4)
    ap.add_argument("--methods", nargs="+", default=["official", "steady", "trust", "two_parents"], choices=list(METHODS))
    ap.add_argument("--particles", type=int, default=4, help="images per run")
    ap.add_argument("--seeds", type=int, default=4, help="steered runs per face, prompt and method")
    ap.add_argument("--first-seed", type=int, default=0, help="leave out the steered runs before this seed, to share the work between computers")
    ap.add_argument("--pool", type=int, default=4, help="plain runs per face and prompt")
    ap.add_argument("--time-steps", type=int, default=50)
    ap.add_argument("--no-faceid", action="store_true", help="ablation: no identity conditioning")
    ap.add_argument("--quality-judge", default="ImageReward")
    if ap.parse_args(argv).laptop:
        ap.set_defaults(**LAPTOP)
    args = ap.parse_args(argv)
    if args.particles < 3:
        ap.error("--particles must be at least 3: with 2, the official rule (effective count below N/2 = 1) never resamples")

    if args.laptop:
        from portrait_fk.laptop import wait_for_mains

        wait_for_mains()  # before 3 GB of memory are taken
    world = open_world(vars(args), args.faces, args.prompts)
    pairs = [(f, p) for f in world.faces for p in range(len(world.prompts))]
    base = SteerConfig.for_steps(args.time_steps, num_particles=args.particles, **getattr(world.pipe, "size", {}))
    todo = [("plain", f, p, 1000 + s) for s in range(args.pool) for f, p in pairs]
    todo += [(m, f, p, s) for s in range(args.first_seed, args.seeds) for f, p in pairs for m in args.methods]

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "plan.json"), "w") as f:
        json.dump({**vars(args), "faces_dir": args.faces, "faces": world.faces, "people": world.people, "prompts": world.prompts, "runs": len(todo)}, f, indent=2)
    os.makedirs(os.path.join(args.out, "targets"), exist_ok=True)
    for face, p_idx in example_pairs(world.faces, world.prompts):
        picture = world.target_picture(face, p_idx)
        picture.resize((256, round(256 * picture.height / picture.width))).save(os.path.join(args.out, "targets", f"{face}.png"))
    csv_path = os.path.join(args.out, "images.csv")
    trace_path = lambda *run: os.path.join(args.out, "runs", run_id(*run), "trace.json")
    done = keep_finished_runs(csv_path, args.out, args.particles)
    calibration = None
    images_left = args.particles * sum(run_id(*r) not in done for r in todo)
    started, made = time.time(), 0

    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        for run in todo:
            method, face, p_idx, seed = run
            if run_id(*run) in done:
                continue
            trust = parts = None
            if method == "plain":
                cfg, reward = watched(base), world.reward(face, p_idx, {k: 1.0 for k in JUDGES + ["diversity"]})
            else:
                if calibration is None:  # all plain runs come first, so they are complete here
                    plain = {f: [load_trace(trace_path(*r)) for r in todo if r[0] == "plain" and r[1] == f] for f in world.faces}
                    calibration = calibrate(plain)
                known = calibration[face]
                trust = known.trust if method in ("trust", "two_parents", "trust_diverse") else None
                parts = known.parts(IMPORTANCE) if method == "two_parents" else None
                cfg = replace(base, **METHODS[method])
                extra = {"diversity": DIVERSITY} if method == "trust_diverse" else {}
                reward = world.reward(face, p_idx, known.weights({**IMPORTANCE, **extra}))
            if args.laptop:
                wait_for_mains()
            writer.writerows(make_run(world, run, cfg, reward, args.out, trust, parts))
            fh.flush()
            made, images_left = made + args.particles, images_left - args.particles
            if not world.toy:
                per_image = (time.time() - started) / made
                print(f"{run_id(*run)}  done; {images_left} images left, about {images_left * per_image / 3600:.1f} h", flush=True)
    print("wrote", csv_path)
    if args.laptop:
        print(f"Next, the independent judges: python -m portrait_fk.eval.mark {args.out}")
    elif made and not world.toy:
        per_image = (time.time() - started) / made
        print(f"{per_image:.1f} s per image here. The default experiment has 1,920 images: about {1920 * per_image / 3600:.1f} h.")


def make_run(world, run: tuple, cfg: SteerConfig, reward, out: str, trust=None, parts=None) -> List[dict]:
    """One run: its pictures and family tree are saved in `out`, its images marked by the independent judges. Returns their rows for images.csv."""
    method, face, p_idx, seed = run
    prompt = about(world.prompts[p_idx]["prompt"], world.people.get(face))
    if not world.toy:
        world.pipe.memo.start((face, p_idx, seed))
    # The toy world makes hundreds of runs in a minute, so it keeps only the pictures the report shows.
    keep_images = not world.toy or (seed % 1000 == 0 and (face, p_idx) in example_pairs(world.faces, world.prompts))
    images, tracer = steer(world.pipe, prompt, reward, cfg, seed=noise_seed(face, p_idx, seed), trust=trust, parts=parts, save_images=keep_images,
                           ip_adapter_image_embeds=world.embeds(face), out_dir=os.path.join(out, "runs", run_id(*run)))
    trace = tracer.to_dict()
    steering, marks = final_components(trace), world.judges(face, p_idx)(images, prompt)
    common = dict(run_id=run_id(*run), method=method, face=face, prompt_idx=p_idx, seed=seed,
                  resamples=sum(s["resampled"] for s in trace["steps"]), families=len(set(lineage_roots(trace)) or images),
                  swaps=sum(second is not None for s in trace["steps"] for second in s.get("light_from", [])),
                  wall_seconds=round(trace["meta"]["wall_seconds"], 2), check_seconds=round(trace["meta"].get("check_seconds", 0.0), 2))
    return [{**common, "slot": i, **{f"steer_{k}": v[i] for k, v in steering.items()}, **{f"judge_{k}": v[i] for k, v in marks.items()}}
            for i in range(len(images))]


def keep_finished_runs(csv_path: str, out: str, particles: int) -> set:
    """Ids of the finished runs. A disconnect can leave half a run behind: its rows are removed, so it is made again."""
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    count = Counter(r["run_id"] for r in rows)
    done = {r for r, n in count.items() if n == particles and os.path.exists(os.path.join(out, "runs", r, "trace.json"))}
    with open(csv_path + ".tmp", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(r for r in rows if r["run_id"] in done)
    os.replace(csv_path + ".tmp", csv_path)
    return done


def example_pairs(faces, prompts) -> List[tuple]:
    """The face-prompt pairs shown as pictures in the report. A fixed rule, so nothing is hand-picked."""
    return [(face, i % len(prompts)) for i, face in enumerate(faces)]


def run_id(method, face, p_idx, seed) -> str:
    return f"{method}/{face}/p{p_idx}/s{seed}"


def noise_seed(face, p_idx, seed) -> int:
    """
    The same noise for every method, so comparisons are matched, but different noise for every
    face-prompt pair. Reusing seeds 0..3 for all pairs would make their luck shared, not independent.
    """
    return zlib.crc32(f"{face}/{p_idx}/{seed}".encode())


if __name__ == "__main__":
    main()
