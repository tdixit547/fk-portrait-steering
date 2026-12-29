"""
Can a portrait have two parents? The method's riskiest assumption, tested on real portraits.

A plain run of 4 portraits is taken back to a moment halfway. From there grow

  copy   one of the portraits, finished again with new noise
  child  the same, but its light replaced by that of another portrait (portrait_fk/parts.py),
         finished with the same new noise as the copy

so child minus copy is exactly what the swap did. Four questions:

  1. Does the child get the light of the other parent?
  2. Is it still the same person, and still a good picture?
  3. When should the light change hands, and does a light that was seen earlier still do?
  4. Do the quick swap tests on finished pictures predict all this? The method relies on them.

    python scripts/two_parent_test.py make --faces data/faces --laptop     # continues where it stopped
    python scripts/two_parent_test.py score
    python scripts/two_parent_test.py --out runs/mix grid --faces data/faces --laptop     # every face in every light: 16 portraits from 4
"""

import argparse
import functools
import glob
import json
import os
import sys
import zlib
from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from portrait_fk.eval.experiment import IMPORTANCE, RealWorld, example_pairs, watched  # noqa: E402
from portrait_fk.eval.report import NAMES, picture_grid  # noqa: E402
from portrait_fk.faceid import about  # noqa: E402
from portrait_fk.generate import SteerConfig, signal_after, steer  # noqa: E402
from portrait_fk.parts import SWAP_FROM, Unfinished, fit_parts, mix, share_and_cost  # noqa: E402
from portrait_fk.tracing import final_components, load_trace  # noqa: E402
from portrait_fk.trust import fit_trust  # noqa: E402

N = 4


def plain_runs(args, pairs, result, n):
    """
    Make the plain runs of these (face, look) pairs whose folder has no `result` file yet. Yields for each its folder, the
    name of the look, the unfinished pictures after every step, and children(latents, step, files): it finishes n changed
    pictures from that step on, always with the same new noise, saves them in these files and returns their scores.
    """
    import torch

    from portrait_fk.laptop import wait_for_mains

    pause = wait_for_mains if args.laptop and not args.on_battery else lambda: None
    pause()  # before 3 GB of memory are taken
    world = RealWorld(args.faces, args.prompts, args.max_faces, 99, laptop=args.laptop)
    pipe, sched = world.pipe, world.pipe.scheduler
    base = SteerConfig.for_steps(args.time_steps, num_particles=N, **getattr(pipe, "size", {}))

    for face, p in pairs(world):
        folder = os.path.join(args.out, f"{face}_look{p}")
        if os.path.exists(os.path.join(folder, result)):
            continue
        pause()
        prompt, seed = about(world.prompts[p]["prompt"], world.people.get(face)), zlib.crc32(f"family/{face}/{p}".encode())
        reward = world.reward(face, p, {k: 1.0 for k in IMPORTANCE})
        unfinished, original = {}, sched.step

        @functools.wraps(original)
        def step(eps, t, x, **options):  # the ordinary step, but remember the unfinished pictures and what they seem to become
            out = original(eps, t, x, **options)
            i = int((sched.timesteps == t).nonzero())
            unfinished[i] = Unfinished.of(out.prev_sample, out.pred_original_sample, signal_after(sched, i))
            return out

        sched.step = step
        pipe.memo.start(folder)
        steer(pipe, prompt, reward, watched(base), seed=seed, ip_adapter_image_embeds=world.embeds(face), out_dir=folder)
        del sched.step

        negative = "blurry, deformed, low quality, extra fingers, nude"
        good, bad = pipe.encode_prompt([prompt] * n, pipe.device, 1, True, [negative] * n)
        text = torch.cat([bad, good])
        faces = pipe.prepare_ip_adapter_image_embeds(None, world.embeds(face), pipe.device, n, True)

        @torch.no_grad()
        def children(x, after, files):
            pipe.memo.answers.clear()
            for i in range(after + 1, args.time_steps):
                t = sched.timesteps[i]
                eps = pipe.unet(torch.cat([x, x]), t, encoder_hidden_states=text, added_cond_kwargs={"image_embeds": faces}, return_dict=False)[0]
                without, guided = eps.chunk(2)
                eps = without + base.guidance_scale * (guided - without)
                noise = torch.Generator(pipe.device).manual_seed(seed % 10 ** 6 + 1000 * after + i)
                x = sched.step(eps, t, x, eta=base.eta, generator=noise).prev_sample
            image = pipe.vae.decode(x / pipe.vae.config.scaling_factor, return_dict=False)[0]
            images = pipe.image_processor.postprocess(image.detach(), output_type="pil")
            reward(images, [prompt] * n)
            for picture, file in zip(images, files):
                picture.save(os.path.join(folder, file), quality=90)  # .png files are exact all the same
            return [{k: float(v[i]) for k, v in reward.last_components.items()} for i in range(n)]

        yield folder, world.prompts[p].get("name", f"look {p}"), {i: (u, signal_after(sched, i)) for i, u in unfinished.items()}, children
        print("made", folder, flush=True)


def make(args):
    n, pairs = args.children, lambda world: [(face, p) for p in args.looks for face in world.faces]
    for folder, look, unfinished, children in plain_runs(args, pairs, "children.json", n):
        family, rest = [], list(range(n))
        light = [(i + 1) % N for i in rest]  # a fixed rule, so nothing is hand-picked
        plans = [(given, given, 0) for given in sorted({given for _, given in args.moments})]  # cut 0: no swap, the plain copy
        plans += [(seen, given, cut) for seen, given in args.moments for cut in args.cuts]
        for seen, given, cut in plans:
            picture, signal = unfinished[given]
            latents = picture.at(signal)[rest]
            if cut:
                latents = mix(unfinished[seen][0].at(signal)[light], latents, cut)
            files = [f"seen{seen:02d}_given{given:02d}_cut{cut}_{i}.png" for i in rest]
            family += [{"seen": seen, "given": given, "cut": cut, "rest": i, "light": light[i], "image": file, "scores": scores}
                       for i, file, scores in zip(rest, files, children(latents, given, files))]
        with open(os.path.join(folder, "children.json"), "w") as f:
            json.dump({"look": look, "children": family}, f, indent=1)


def who_decides(portraits, judge):
    """
    Which part of a judge's differences between the 16 portraits comes from the face, which from the light, and which from
    neither alone. If the scores were only luck, this would give 20%, 20% and 60%.
    """
    scores = np.zeros((N, N))
    for p in portraits:
        scores[p["face"], p["light"]] = p["scores"][judge]
    scores -= scores.mean()
    face, light, all_of_it = N * (scores.mean(1) ** 2).sum(), N * (scores.mean(0) ** 2).sum(), (scores ** 2).sum()
    return np.array([face, light, all_of_it - face - light]) / (all_of_it or 1.0)


def grid(args):
    """
    Every face in every light: 16 portraits from the 4 of a plain run, 4 of them the originals. See viewer/mix.html.
    The first person in the first look, the second in the second and so on, like in the report.
    """
    weights = None
    if args.calibration:
        with open(args.calibration) as f:
            known = json.load(f)["weights"]
        weights = {k: known[k] for k in IMPORTANCE}  # with these, the sum of the scores has a spread of 1 between plain portraits
    given = args.given or round(SWAP_FROM * args.time_steps)
    for folder, look, unfinished, children in plain_runs(args, lambda world: example_pairs(world.faces, world.prompts), "grid.json", N):
        picture, signal = unfinished[given]
        latents, portraits, name = picture.at(signal), [], "face{}_light{}.jpg".format
        for light in range(N):
            files = [name(face, light) for face in range(N)]
            made = children(mix(latents[light][None], latents, args.cut), given, files)
            portraits += [{"face": face, "light": light, "image": files[face], "scores": scores} for face, scores in enumerate(made)]
        with open(os.path.join(folder, "grid.json"), "w") as f:
            json.dump({"look": look, "finished": given / args.time_steps, "cut": args.cut, "weights": weights, "portraits": portraits}, f, indent=1)
        picture_grid(os.path.join(folder, "grid.jpg"), [[os.path.join(folder, name(face, light)) for light in range(N)] for face in range(N)],
                     [f"light of {i + 1}" for i in range(N)], [f"face of {i + 1}" for i in range(N)], framed=[(i, i) for i in range(N)])

    folders = sorted(os.path.basename(os.path.dirname(g)) for g in glob.glob(os.path.join(args.out, "*", "grid.json")))
    with open(os.path.join(args.out, "grids.json"), "w") as f:
        json.dump(folders, f)
    made = [json.load(open(os.path.join(args.out, f, "grid.json")))["portraits"] for f in folders]
    print(f"What the scores of {len(made)} x 16 portraits depend on:\n\n| Judge | The face | The light | Neither alone |\n|---|---|---|---|")
    for judge in IMPORTANCE:
        shares = np.mean([who_decides(portraits, judge) for portraits in made], axis=0)
        print(f"| {NAMES[judge]} | " + " | ".join(f"{share:.0%}" for share in shares) + " |")


def score(args):
    from PIL import Image

    from portrait_fk.rewards.identity import FaceNetAnalyzer

    folders = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(args.out, "*", "children.json")))
    traces = [load_trace(os.path.join(f, "trace.json")) for f in folders]
    made = [json.load(open(os.path.join(f, "children.json"))) for f in folders]
    families = [m["children"] for m in made]
    spread, quick, judge = fit_trust(traces).scale, fit_parts(traces), FaceNetAnalyzer()

    points, same_face, strangers = {}, {}, []  # per cut and moment: (difference between the parents, effect of the swap) for each child
    for folder, trace, family in zip(folders, traces, families):
        final, face = final_components(trace), {c["image"]: judge.embed(Image.open(os.path.join(folder, c["image"]))) for c in family}
        copies = {(c["given"], c["rest"]): c for c in family if c["cut"] == 0}
        alike = lambda a, b: np.nan if face[a["image"]] is None or face[b["image"]] is None else float(face[a["image"]] @ face[b["image"]])
        strangers += [alike(copies[given, i], copies[given, j]) for given, i in copies for g, j in copies if g == given and i < j]
        for c in family:
            if c["cut"]:
                copy, key = copies[c["given"], c["rest"]], (c["cut"], c["seen"], c["given"])
                same_face.setdefault(key, []).append(alike(c, copy))
                for k in IMPORTANCE:
                    points.setdefault(key, {}).setdefault(k, []).append((final[k][c["light"]] - final[k][c["rest"]], c["scores"][k] - copy["scores"][k]))

    def row(title, fits, likeness):
        cells = [f"{100 * fits['lighting'][0]:.0f}%"] + [f"{cost / spread[k]:+.2f}{f' ± {error / spread[k]:.2f}' if error else ''}" for k, (_, cost, error) in fits.items()]
        return f"| {title} | {' | '.join(cells)} | {likeness} |"

    def fit(pairs):
        share, cost = share_and_cost(pairs)
        return share, cost, np.std([y - share * x for x, y in pairs], ddof=1) / len(pairs) ** 0.5

    lines = [f"{len(folders)} plain runs, {sum(c['cut'] > 0 for f in families for c in f)} children. The costs are what the swap itself does to each score, "
             "in standard deviations between plain portraits, with standard errors. The last column compares the child's face with the same portrait "
             f"without the swap (FaceNet, 1 = identical; two different portraits of one run: {np.nanmean(strangers):.2f}).\n",
             "| Light swapped | Light that arrives | " + " | ".join(f"{NAMES[k]}: cost" for k in IMPORTANCE) + " | Same face |", "|---|---|" + "---|" * (len(IMPORTANCE) + 1)]
    for cut in sorted({cut for cut, _, _ in points}):
        lines.append(row(f"cut {cut}, on finished pictures (quick test)", {k: (quick[cut].share[k], quick[cut].cost[k], None) for k in IMPORTANCE}, ""))
        for key in sorted(k for k in points if k[0] == cut):
            likeness = f"{np.nanmean(same_face[key]):.2f} ± {np.nanstd(same_face[key], ddof=1) / len(same_face[key]) ** 0.5:.2f}"
            lines.append(row(f"cut {cut}, light of step {key[1]} given at step {key[2]}", {k: fit(points[key][k]) for k in IMPORTANCE}, likeness))
    print("\n".join(lines))
    for seen, given in sorted({key[1:] for key in points}):
        picture = sheet(args.out, folders, families, [m["look"] for m in made], seen, given, args.show)
        lines.append(f"\n## Light of step {seen}, given at step {given}\n\n![parents and children]({picture})")
    with open(os.path.join(args.out, "TWO_PARENTS.md"), "w", encoding="utf-8") as f:
        f.write("# Can a portrait have two parents?\n\n" + "\n".join(lines) + "\n")


def sheet(out, folders, families, looks, seen, given, cuts=None):
    """One column per plain run: the parents, the copy and the children of its first portrait. Not hand-picked."""
    columns = []
    for folder, family in zip(folders, families):
        first = [c for c in family if c["rest"] == 0 and c["given"] == given and (c["cut"] == 0 or c["seen"] == seen and c["cut"] in (cuts or [c["cut"]]))]
        parents = [f"final/{slot:02d}.png" for slot in (first[0]["light"], 0)]
        columns.append([os.path.join(folder, name) for name in parents + [c["image"] for c in first]])
    rows = ["light from", "all else from"] + ["without a swap" if c["cut"] == 0 else "child" if len(first) == 2 else f"child, cut {c['cut']}" for c in first]
    name = f"two_parents_{seen:02d}_{given:02d}.jpg"
    picture_grid(os.path.join(out, name), list(zip(*columns)), looks, rows)
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "two_parents"))
    sub = ap.add_subparsers(dest="what", required=True)
    m, g = sub.add_parser("make"), sub.add_parser("grid")
    for maker, faces in ((m, 2), (g, 4)):
        maker.add_argument("--faces", default="data/faces")
        maker.add_argument("--prompts", default=os.path.join(ROOT, "configs", "prompts.json"))
        maker.add_argument("--max-faces", type=int, default=faces)
        maker.add_argument("--laptop", action="store_true")
        maker.add_argument("--on-battery", action="store_true", help="don't wait for the charger")
        maker.add_argument("--time-steps", type=int, default=30)
    m.add_argument("--looks", type=int, nargs="+", default=[0, 1, 2, 3])
    g.add_argument("--given", type=int, help="the step after which the light changes hands, by default 60%% of the way")
    g.add_argument("--cut", type=int, default=2)
    g.add_argument("--calibration", help="calibration.json of an experiment: how much each judge's score counts")
    m.add_argument("--moments", type=lambda s: tuple(map(int, s.split(":"))), nargs="+", default=[(9, 9), (9, 18), (18, 18), (24, 24)],
                   help="seen:given, the step whose light is taken and the step after which it changes hands")
    m.add_argument("--cuts", type=int, nargs="+", default=[1, 2])
    m.add_argument("--children", type=int, default=4, help="children per plain run, at most 4")
    s = sub.add_parser("score")
    s.add_argument("--show", type=int, nargs="+", help="cut-offs to show in the pictures, otherwise all")
    args = ap.parse_args()
    {"make": make, "score": score, "grid": grid}[args.what](args)
