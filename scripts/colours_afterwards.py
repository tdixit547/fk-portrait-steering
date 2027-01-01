"""
Is it worth handing over the light while the pictures are still being made? The simplest alternative to "four faces, one light":
finish the four portraits as they are, and change their colours afterwards, which any photo editor can do. Three ways:

`shared`: every finished portrait is tried with the average colour of the best lit one of the four.
`asked`: every finished portrait is tried in exactly the light that was asked for (its brightness, warmth and so on).
`both`: the same as `asked`, but with the portraits that already shared one light halfway.

The judges that steer see every portrait with and without the change, and the best one is delivered. It is compared with the best
of the same four as they were, and with "four faces, one light" from the same noise.

    python scripts/colours_afterwards.py runs/main --four runs/four_faces --out runs/colours     # after scripts/four_faces.py

Expected, written down before the run: `shared` is about as good as "four faces, one light". Between finished portraits just as much
of the light arrived (69%), and the quality fell by 0.12 to 0.17 standard deviations instead of 0.09 (docs/two_parents_full_model).
`asked` gets an almost perfect mark for the light, because it sets what the light meter reads, so its overall mark should be the
best. What it costs in quality is open. `both` is no better than `asked`: what the shared light brings, the editing brings as well.
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from portrait_fk.eval.experiment import example_pairs, run_id  # noqa: E402
from portrait_fk.eval.report import NAMES, PAIR, Results, delivered, fmt, matched, picture_grid  # noqa: E402
from portrait_fk.faceid import about  # noqa: E402

WAYS = {"shared": "Colours afterwards: the average of the best lit one", "asked": "Colours afterwards: exactly the light that was asked for",
        "both": "Four faces, one light, and then exactly the light that was asked for"}


def recolour(picture: Image.Image, change) -> Image.Image:
    """
    `change` gets and returns the Lab values: brightness, tint (green to magenta) and warmth (blue to yellow). Three times,
    because a screen can't show some of the new colours, and without them the picture misses its goal a little.
    """
    from skimage.color import lab2rgb, rgb2lab

    pixels = np.asarray(picture) / 255.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # about those colours
        for _ in range(3):
            pixels = lab2rgb(change(rgb2lab(pixels))).clip(0, 1)
    return Image.fromarray((pixels * 255).round().astype(np.uint8))


def with_average_of(picture: Image.Image, other: Image.Image) -> Image.Image:
    from skimage.color import rgb2lab

    wanted = rgb2lab(np.asarray(other) / 255.0).mean((0, 1))
    return recolour(picture, lambda lab: lab + wanted - lab.mean((0, 1)))


def as_asked(picture: Image.Image, light: dict) -> Image.Image:
    """Sets the readings that the light meter aims for (see rewards/lighting.py), and leaves the others alone."""
    def change(lab):
        bright, colours = lab[..., :1], lab[..., 1:]
        if "contrast" in light:
            bright = bright.mean() + (bright - bright.mean()) * light["contrast"] / max(bright.std(), 1e-6)
        if "brightness" in light:
            bright = bright + light["brightness"] - bright.mean()
        if "colour" in light:
            colours = colours * light["colour"] / max(np.hypot(*np.moveaxis(colours, -1, 0)).mean(), 1e-6)
        wanted = [light.get(k, now) - now for k, now in zip(("tint", "warmth"), colours.mean((0, 1)))]
        return np.concatenate([bright, colours + wanted], -1)

    return recolour(picture, change)


def main(args) -> dict:
    from portrait_fk.eval.metrics import Judges
    from portrait_fk.rewards.composite import build_portrait_reward

    after, rows, shown = Results(args.after), [], {}
    plan, faces = after.plan, args.faces or after.plan["faces_dir"]
    if plan["toy"]:
        raise SystemExit("This needs real portraits: the toy world doesn't keep its pictures.")
    made = pd.read_csv(os.path.join(args.four, "images.csv"))
    chosen = delivered(after.rated(made)).set_index("run_id")["slot"]
    examples = example_pairs(plan["faces"], plan["prompts"])
    os.makedirs(args.out, exist_ok=True)

    def finished(run: str) -> list:
        files = [os.path.join(args.four, "runs", run, "final", f"{slot:02d}") for slot in range(plan["particles"])]
        return [Image.open(next(f + end for end in (".png", ".jpg") if os.path.exists(f + end))).convert("RGB") for f in files]

    for (face, p), pair in made[made["method"] == "plain"].groupby(PAIR):
        look = plan["prompts"][p]
        prompt = about(look["prompt"], plan.get("people", {}).get(face))
        reference = Image.open(next(os.path.join(faces, f) for f in sorted(os.listdir(faces)) if os.path.splitext(f)[0] == face)).convert("RGB")
        reward = build_portrait_reward(reference_face=reference, light=look["light"], quality="Aesthetic" if plan["laptop"] else "PickScore",
                                       weights={**after.weights[face], "diversity": 0})
        judges = Judges(reference, look["light"], quality=plan["quality_judge"])
        for seed in sorted(pair["seed"].unique()):
            plain, one_light = (finished(run_id(method, face, p, seed)) for method in ("plain", "one_light"))
            lights = pair[pair["seed"] == seed].set_index("slot")["steer_lighting"]
            before = {"shared": plain, "asked": plain, "both": one_light}
            changed = {"shared": [with_average_of(picture, plain[lights.idxmax()]) for picture in plain],
                       **{way: [as_asked(picture, look["light"]) for picture in before[way]] for way in ("asked", "both")}}
            picks = {method: (int(chosen[run_id(method, face, p, seed)]), False) for method in ("plain", "one_light")}
            pictures = {"plain": plain[picks["plain"][0]], "one_light": one_light[picks["one_light"][0]]}
            for way in WAYS:
                tried = before[way] + changed[way]  # as they were, then with other colours
                best = int(np.argmax(list(reward(before[way], [prompt] * len(plain))) + list(reward(changed[way], [prompt] * len(plain)))))
                picks[way] = (best % len(plain), best >= len(plain))
                pictures[way] = tried[best]
            marks = judges(list(pictures.values()), prompt)
            rows += [{"run_id": run_id(method, face, p, seed), "method": method, "face": face, "prompt_idx": p, "seed": seed, "slot": slot, "changed": new,
                      **{f"steer_{k}": np.nan for k in after.weights[face]}, **{f"judge_{k}": marks[k][i] for k in after.marks}}
                     for i, (method, (slot, new)) in enumerate(picks.items())]
            if (face, p) in examples and (face, p) not in shown:
                shown[face, p] = []
                for method, picture in pictures.items():
                    shown[face, p].append(os.path.join(args.out, f"{face}_{method}.png"))
                    picture.save(shown[face, p][-1])
        print(f"{face}, look {p}: done", flush=True)
    rows = pd.DataFrame(rows)
    rows.to_csv(os.path.join(args.out, "images.csv"), index=False)
    return score(args, after, rows, made, [(look, shown[key]) for key in examples if key in shown for look in [plan["prompts"][key[1]]["name"]]])


def score(args, after: Results, rows: pd.DataFrame, made: pd.DataFrame, sheet: list) -> dict:
    best, columns = after.rated(rows), after.marks + ["overall"]
    once_more = best.merge(after.rated(made)[["run_id", "slot", *columns]], on=["run_id", "slot"], suffixes=("", "_before"))
    once_more = once_more[once_more["method"].isin(["plain", "one_light"])]
    num = {
        "runs": int(best.groupby([*PAIR, "seed"]).ngroups), "pairs": int(best.groupby(PAIR).ngroups),
        "against": {other: {way: {c: matched(best, way, other, c) for c in columns} for way in WAYS} for other in ("plain", "one_light")},
        "one_light": {c: matched(best, "one_light", "plain", c) for c in columns},
        "added_by_sharing": {c: matched(best, "both", "asked", c) for c in columns},
        "changed": {way: float(best[best["method"] == way]["changed"].mean()) for way in WAYS},
        # the same portraits marked twice: if the pictures were kept as JPEG, this is what that does to the marks
        "marked_again": {c: float((once_more[c] - once_more[f"{c}_before"]).mean()) for c in columns},
    }
    with open(os.path.join(args.out, "numbers.json"), "w") as f:
        json.dump(num, f, indent=2, allow_nan=False)
    names = " | ".join(NAMES[c] for c in columns)
    lines = ["# Could the colours be changed afterwards?\n",
             f"The simplest alternative to handing over the light halfway: finish the {after.plan['particles']} portraits as they are, and then change their colours. Each is tried "
             "with the average colour of the best lit one, or in exactly the light that was asked for. The judges that steer choose the best portrait, with or without the change. "
             f"{num['runs']} runs, the same as in the test of four faces in one light. Differences in standard deviations, with 95% intervals over {num['pairs']} pairs of face and look.\n"]
    for other, title in (("plain", "the best of the same portraits as they were"), ("one_light", "four faces, one light")):
        lines += [f"| Compared with {title} | {names} |", "|---|" + "---|" * len(columns)]
        results = {**({"Four faces, one light": num["one_light"]} if other == "plain" else {}), **{WAYS[way]: num["against"][other][way] for way in WAYS}}
        lines += [f"| {name} | " + " | ".join(fmt(c[k]) for k in columns) + " |" for name, c in results.items()] + [""]
    lines += ["Does sharing the light halfway still add something if the colours are changed afterwards anyway (the last row against the one before)? "
              f"Overall **{fmt(num['added_by_sharing']['overall'])}**.\n",
              "The delivered portrait had other colours in " + " and ".join(f"{share:.0%} ({way})" for way, share in num["changed"].items()) + " of the runs. "
              "The light is measured with the same meter that chooses it, and `asked` sets exactly what this meter reads. Whether the pictures look natural has to be seen:\n"]
    if sheet:
        picture_grid(os.path.join(args.out, "colours.jpg"), [files for _, files in sheet], ["as it was", "one light, halfway", "shared colour,\nafterwards", "asked colour,\nafterwards", "one light, and\nasked colour"], [look for look, _ in sheet])
        for _, files in sheet:
            for file in files:
                os.remove(file)
        lines += ["![the delivered portraits](colours.jpg)\n\nNot hand-picked: always the first noise, and one look per face in a fixed order."]
    page = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "COLOURS.md"), "w", encoding="utf-8") as f:
        f.write(page)
    print(page)
    return num


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("after", help="folder of the finished main experiment")
    ap.add_argument("--four", default=os.path.join(ROOT, "runs", "four_faces"), help="output of four_faces.py, with its pictures")
    ap.add_argument("--faces", help="folder of the reference faces, if it has moved since the main experiment")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "colours"))
    main(ap.parse_args())
