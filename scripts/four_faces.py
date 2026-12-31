"""
Four faces, one light: the idea that came out of the main experiment, tested on new portraits.

Steering beat the official recipe, but not the simplest method: make four portraits and keep the best one. It had
settled on one face before any judge could tell whose it was. So here nobody is dropped. Once, when the four portraits
are 60% finished, each gets the best light of the four if that is expected to pay. The best one is chosen at the end,
when every judge can see.

Every run is made twice from the same noise: as it is, and with the shared light. So the best of the four with the shared
light is compared with the best of the very same four without it. scripts/next_idea.py calculated +0.07 beforehand.

    python scripts/four_faces.py make runs/main --out runs/four_faces      # after the main experiment; continues where it stopped
    python scripts/four_faces.py score runs/main --out runs/four_faces     # writes FOUR_FACES.md, numbers.json and a picture sheet

When the judges can see, where they look and how much each counts is taken from the main experiment, for each face from the
other faces. The noise is new.
"""

import argparse
import csv
import json
import os
import sys
from dataclasses import replace
from glob import glob

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from portrait_fk.eval.experiment import FIELDS, IMPORTANCE, calibrate, example_pairs, keep_finished_runs, make_run, open_world, run_id  # noqa: E402
from portrait_fk.eval.report import METHOD_NAMES, NAMES, PAIR, Results, delivered, fmt, interval, matched, picture_grid, verdict  # noqa: E402
from portrait_fk.generate import SteerConfig  # noqa: E402
from portrait_fk.parts import share_and_cost  # noqa: E402
from portrait_fk.tracing import load_trace  # noqa: E402

NEW_NOISE = 2000  # the main experiment used the seeds 0 to 7 and 1000 to 1003


def make(args):
    with open(os.path.join(args.after, "plan.json")) as f:
        plan = json.load(f)
    pause = lambda: None
    if plan["laptop"]:
        from portrait_fk.laptop import wait_for_mains as pause
    pause()  # before 3 GB of memory are taken
    faces = args.faces or plan["faces_dir"]
    world = open_world(plan, faces, args.prompts)
    if (world.faces, world.prompts) != (plan["faces"], plan["prompts"]):
        raise SystemExit(f"{args.after} was made with other faces or looks.")
    plain = {face: [load_trace(t) for t in sorted(glob(os.path.join(args.after, "runs", "plain", face, "*", "*", "trace.json")))] for face in world.faces}
    known = calibrate(plain)
    parts = {face: known[face].parts(IMPORTANCE) for face in world.faces}

    pairs = [(face, p) for face in world.faces for p in range(len(world.prompts))] if args.pairs is None else example_pairs(world.faces, world.prompts)[:args.pairs]
    base = SteerConfig.for_steps(plan["time_steps"], num_particles=plan["particles"], **getattr(world.pipe, "size", {}))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "plan.json"), "w") as f:
        json.dump({**plan, "faces_dir": faces}, f, indent=2)
    table = os.path.join(args.out, "images.csv")
    done = keep_finished_runs(table, args.out, plan["particles"])
    with open(table, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        for seed in (NEW_NOISE + repeat for repeat in args.repeats):
            for face, p in pairs:
                plain, shared = ("plain", face, p, seed), ("one_light", face, p, seed)
                if {run_id(*plain), run_id(*shared)} <= done:
                    continue
                pause()
                reward = world.reward(face, p, known[face].weights(IMPORTANCE))
                if run_id(*plain) not in done:
                    writer.writerows(make_run(world, plain, replace(base, use_smc=False), reward, args.out))
                if run_id(*shared) not in done:  # the first 60% are the same pictures, so they aren't computed again
                    writer.writerows(make_run(world, shared, base.keep_faces(), reward, args.out, known[face].trust, parts[face]))
                f.flush()
                if not world.toy:
                    print(f"{face}, look {p}, noise {seed}: done", flush=True)


def what_the_light_did(images: pd.DataFrame, marks: list, out: str) -> dict:
    """The portraits that got another one's light, compared with the same portraits without it."""
    images = images.set_index(["method", *PAIR, "seed", "slot"]).sort_index()[["steer_lighting", *marks]]
    points, change, portraits = [], [], 0
    for face, p, seed in images.loc["one_light"].index.droplevel("slot").unique():
        light_from = load_trace(os.path.join(out, "runs", run_id("one_light", face, p, seed), "trace.json"))["steps"][0]["light_from"]
        before, after = images.loc[("plain", face, p, seed)], images.loc[("one_light", face, p, seed)]
        portraits += len(before)
        for slot, giver in enumerate(light_from):
            if giver:
                own = before.loc[slot, "steer_lighting"]
                points.append((before.loc[giver[1], "steer_lighting"] - own, after.loc[slot, "steer_lighting"] - own))
                change.append(after.loc[slot] - before.loc[slot])
    change = pd.DataFrame(change)
    return {"portraits": portraits, "got_light": len(points), "arrives": share_and_cost(points)[0],
            "change": {k: {"mean": float(change[k].mean()), "error": float(change[k].sem())} for k in marks}}


def score(args):
    main = Results(args.after)
    images = pd.read_csv(os.path.join(args.out, "images.csv"))
    if images["judge_lighting"].isna().any():
        raise SystemExit(f"The independent judges haven't marked everything yet. First run: python -m portrait_fk.eval.mark {args.out}")
    both = images.groupby([*PAIR, "seed"])["method"].transform("nunique") == 2
    images = main.rated(images[both].reset_index(drop=True))
    best, columns = delivered(images), main.marks + ["overall"]
    mean = lambda method, column: best[best["method"] == method].groupby(PAIR)[column].mean()
    seconds = images.drop_duplicates("run_id").groupby("method")[["wall_seconds", "check_seconds"]].mean()
    n = main.plan["particles"]
    slots = best.pivot(index=[*PAIR, "seed"], columns="method", values="slot")
    num = {
        "toy": main.plan["toy"], "runs": len(slots), "pairs": int(best.groupby(PAIR).ngroups), "repeats": int(best["seed"].nunique()),
        "gain": {c: matched(best, "one_light", "plain", c) for c in columns},
        "against": {m: {c: interval((mean("one_light", c) - main.of(m, c)).dropna()) for c in columns} for m in main.methods},
        "plain_then_and_now": interval((mean("plain", "overall") - main.plain_best_of(n, "overall")).dropna()),
        "other_portrait_delivered": float((slots["plain"] != slots["one_light"]).mean()),
        # compared with a whole plain run: the other one gets its first 60% from memory; 0.00 seconds are possible in the toy world
        "extra_time": float(seconds.loc["one_light", "check_seconds"] / (seconds.loc["plain", "wall_seconds"] or float("inf"))),
        "light": what_the_light_did(images, main.marks, args.out),
    }
    with open(os.path.join(args.out, "numbers.json"), "w") as f:
        json.dump(num, f, indent=2, allow_nan=False)
    page = write_page(num, main, sheet(args, main, best))
    with open(os.path.join(args.out, "FOUR_FACES.md"), "w", encoding="utf-8") as f:
        f.write(page)
    print(page)
    return num


def write_page(num: dict, main: Results, has_sheet: bool) -> str:
    n, c, light, L = main.plan["particles"], num["gain"]["overall"], num["light"], []
    add, names = L.append, [NAMES[k] for k in main.marks + ["overall"]]
    add("# Four faces, one light\n")
    if num["toy"]:
        add("> **Toy rehearsal.** Cartoon portraits from an exact mini-model. Not results about real portraits.\n")
    add(f"Nobody is dropped. When the {n} portraits of a run are 60% finished, each gets the best light of the {n} if that is expected to pay, and "
        f"the best portrait is chosen at the end. Compared with the best of the very same {n} portraits without the shared light, overall mark in "
        f"standard deviations:\n\n**{fmt(c)}**, i.e. **{verdict(c)}**. The portrait was better in {c['win_rate']:.0%} of {c['runs']} runs "
        f"(no change counts as half), and on average for {c['faces_won']} of {c['faces']} people.\n")
    add("| Four faces, one light compared with | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    add(f"| **the best of the same {n} portraits** | " + " | ".join(fmt(num["gain"][k]) for k in main.marks + ["overall"]) + " |")
    for m, against in num["against"].items():
        add(f"| {METHOD_NAMES[m].lower()} (other noise) | " + " | ".join(fmt(against[k]) for k in main.marks + ["overall"]) + " |")
    add(f"\n{num['repeats']} repeats of {num['pairs']} pairs of face and look, with new noise. 95% intervals over the pairs.\n")
    add("## What the light did\n")
    add(f"- **Who got it:** {light['got_light'] / light['portraits']:.0%} of the portraits got another one's light. The others had the best one, or one that was good enough.")
    add(f"- **How much arrives:** {light['arrives']:.0%} of the difference in light between the two portraits.")
    add("- **What it changed in these portraits**, in standard deviations with standard errors: "
        + ", ".join(f"{NAMES[k].lower()} {v['mean']:+.2f} ± {v['error']:.2f}" for k, v in light["change"].items()) + ".")
    add(f"- **The choice at the end:** in {num['other_portrait_delivered']:.0%} of the runs, another face was delivered than without the shared light.")
    if not num["toy"]:
        add(f"- **Extra time:** {num['extra_time']:.0%}, for looking at the {n} previews.")
    add(f"- **Same measure as before:** the best of {n} plain portraits scored {fmt(num['plain_then_and_now'])} compared with the main experiment's, where 0 is expected.")
    if has_sheet:
        add(f"\n![before and after](four_faces.jpg)\n\nLeft: the {n} portraits as they were. Right: the same {n} with the shared light. Framed: the one that is delivered. "
            "Not hand-picked: always the first noise, and one look per face in a fixed order.")
    return "\n".join(L) + "\n"


def sheet(args, main: Results, best: pd.DataFrame) -> bool:
    """One row per example pair: the portraits as they were, and with the shared light. The delivered ones are framed."""
    n, rows, looks, framed = main.plan["particles"], [], [], []
    chosen = best.set_index("run_id")["slot"]
    for face, p in example_pairs(main.plan["faces"], main.plan["prompts"]):
        runs = [run_id(method, face, p, NEW_NOISE) for method in ("plain", "one_light")]
        files = [os.path.join(args.out, "runs", run, "final", f"{slot:02d}.png") for run in runs for slot in range(n)]
        if all(run in chosen for run in runs) and all(os.path.exists(file) for file in files):
            framed += [(len(rows), half * n + int(chosen[run])) for half, run in enumerate(runs)]
            rows.append(files)
            looks.append(main.plan["prompts"][p]["name"])
    if rows:
        picture_grid(os.path.join(args.out, "four_faces.jpg"), rows, ["as it was"] * n + ["shared light"] * n, looks, framed)
    return bool(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    m, s = sub.add_parser("make"), sub.add_parser("score")
    for command in (m, s):
        command.add_argument("after", help="folder of the finished main experiment")
        command.add_argument("--out", default=os.path.join(ROOT, "runs", "four_faces"))
    m.add_argument("--faces", help="folder of the reference faces, if it has moved since the main experiment")
    m.add_argument("--prompts", default=os.path.join(ROOT, "configs", "prompts.json"))
    m.add_argument("--repeats", type=int, nargs="+", default=list(range(8)), help="which repeats to make, to share the work between computers")
    m.add_argument("--pairs", type=int, help="only a few pairs of face and look, to try it out")
    args = ap.parse_args()
    {"make": make, "score": score}[args.what](args)
