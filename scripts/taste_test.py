"""
Can a judge learn somebody's taste from 8 pairs of pictures (this one I like, this one I don't), and does steering follow it?

`portraits`: invented users, whose taste is known exactly. One always prefers the warmer of two portraits, one the colder,
one the brighter, one the darker. After 8 pairs, the judge sees portraits of other people. How often does it prefer the one
that this user would have preferred? Guessing is right half of the time. Each taste is tested together with its opposite, on
the same pictures: a judge that only follows a taste of its own is right for one of the two and wrong for the other.
`people`: the same with real people, and what they chose on Pick-a-Pic, a website that shows two pictures at a time.
`steer`: the same portraits, made for two users with opposite tastes. Do they get what they like?

    python scripts/taste_test.py portraits runs/four_faces --judge small clip    # or large: see JUDGES
    python scripts/taste_test.py people --judge small clip average
    python scripts/taste_test.py steer runs/four_faces --after runs/main
    python scripts/taste_test.py score runs/four_faces --after runs/main         # writes TASTE.md, numbers.json and pictures

The first folder is only used for its plain portraits: the output of four_faces.py, or any experiment whose pictures were
kept. `--after` is the main experiment, which measured when the judges can see and how much their scores vary.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from glob import glob

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from portrait_fk.eval.experiment import IMPORTANCE, METHODS, calibrate, example_pairs, make_run, open_world, run_id  # noqa: E402
from portrait_fk.eval.report import NAMES, PAIR, Results, fmt, interval, picture_grid  # noqa: E402
from portrait_fk.faceid import about  # noqa: E402
from portrait_fk.generate import SteerConfig  # noqa: E402
from portrait_fk.rewards import personal  # noqa: E402
from portrait_fk.rewards.lighting import read_light  # noqa: E402
from portrait_fk.rewards.personal import TASTE, LearnUserPrefReward, LearnUserPrefScorer, TasteDirection, UserHistory  # noqa: E402
from portrait_fk.tracing import load_trace  # noqa: E402
from portrait_fk.trust import within_run_sd  # noqa: E402

USERS = {"warm light": ("warmth", 1), "cold light": ("warmth", -1), "bright light": ("brightness", 1), "dark light": ("brightness", -1)}
OPPOSITES = (("warm light", "cold light"), ("bright light", "dark light"))
JUDGES = {
    "large": "Large: learn-user-pref, 8 billion numbers, trained for this",
    "small": "Small: the way from the disliked to the liked pictures, in the eyes of PickScore and a light meter",
    "clip": "The small one without its light meter",
    "laptop": "The small one for a laptop, with a smaller CLIP model",
    "average": "What people like on average (PickScore), knowing nothing about this person",
}
NOISE = 3000  # not used by any other test


def judge_of_taste(name: str):
    """What makes a judge out of somebody's pairs."""
    if name == "large":
        model = LearnUserPrefScorer.from_pretrained()
        return lambda history: LearnUserPrefReward(history, model)
    if name == "laptop":
        from portrait_fk.rewards.vibe import ClipEncoder

        see = ClipEncoder("openai/clip-vit-base-patch16")
    else:
        from portrait_fk import rewards

        see = rewards.get("PickScore")
    if name == "average":
        return lambda history: see
    return lambda history: TasteDirection(history, see, light_meter=name != "clip")


# ---- invented users ------------------------------------------------------------------------------


def plain_portraits(folder: str) -> pd.DataFrame:
    """One row per plain portrait: its file, what it was asked to show, and how warm and bright it is."""
    with open(os.path.join(folder, "plan.json")) as f:
        plan = json.load(f)
    rows = pd.read_csv(os.path.join(folder, "images.csv"))
    rows = rows[rows["method"] == "plain"].reset_index(drop=True)
    rows["file"] = [os.path.join(folder, "runs", run, "final", f"{slot:02d}.png") for run, slot in zip(rows["run_id"], rows["slot"])]
    rows["prompt"] = [about(plan["prompts"][p]["prompt"], plan.get("people", {}).get(face)) for face, p in zip(rows["face"], rows["prompt_idx"])]
    rows["half"] = rows["face"].map({face: i % 2 for i, face in enumerate(plan["faces"])})  # who shows the taste, and who tests it
    return rows.join(pd.DataFrame([read_light(Image.open(file)) for file in rows["file"]])[["warmth", "brightness"]])


def extremes(portraits: pd.DataFrame, reading: str) -> tuple:
    """Of every run, the portrait with the most and the one with the least of it."""
    runs = portraits.groupby("run_id")[reading]
    return portraits.loc[runs.idxmax()], portraits.loc[runs.idxmin()]


def eight_pairs(portraits: pd.DataFrame, user: str) -> UserHistory:
    """What this user shows the judge. A fixed draw, spread evenly over the looks. The opposite user shows the same pairs the other way round."""
    reading, sign = USERS[user]
    most, least = extremes(portraits, reading)
    order = most["prompt_idx"].reset_index(drop=True).sample(frac=1, random_state=0)
    order = order.index[np.argsort(order.groupby(order).cumcount().to_numpy(), kind="stable")][:8]
    pictures = lambda rows: [Image.open(file).convert("RGB") for file in rows["file"].iloc[order]]
    liked, disliked = (most, least) if sign > 0 else (least, most)
    return UserHistory(liked=pictures(liked), disliked=pictures(disliked), prompts=list(most["prompt"].iloc[order]), user_id=user)


def judge_portraits(args):
    """Every user explains their taste on one half of the people, and the judge scores the portraits of the other half."""
    portraits = plain_portraits(args.portraits)
    os.makedirs(args.out, exist_ok=True)
    for name in args.judge:
        judge_of, scores, seconds = judge_of_taste(name), portraits[["run_id", "slot"]].copy(), []
        for user in USERS:
            for half in (0, 1):
                judge = judge_of(eight_pairs(portraits[portraits["half"] != half], user))
                for prompt, group in portraits[portraits["half"] == half].groupby("prompt", sort=False):
                    pictures, started = [Image.open(file).convert("RGB") for file in group["file"]], time.time()
                    scores.loc[group.index, user] = judge(pictures, [prompt] * len(pictures))
                    seconds.append((time.time() - started) / len(pictures))
            print(f"{name}: {user} done", flush=True)
        scores.to_csv(os.path.join(args.out, f"scores_{name}.csv"), index=False)
        right = hits(portraits, scores)
        result = {"seconds_per_picture": float(np.median(seconds)), "runs": len(right), "right": {user: float(right[user].mean()) for user in USERS},
                  "both": {" or ".join(pair): interval(right.groupby(PAIR)[list(pair)].mean().mean(axis=1)) for pair in OPPOSITES},
                  "taste_spread": within_run_sd([group.to_numpy() for user in USERS for _, group in scores.groupby("run_id")[user]])}
        with open(os.path.join(args.out, f"judge_{name}.json"), "w") as f:
            json.dump(result, f, indent=1)
        print(json.dumps(result, indent=1), flush=True)


def hits(portraits: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """One row per run: does the judge prefer what each user would prefer, the most or the least of it? 1 = yes, 0.5 = no difference, 0 = no."""
    portraits = portraits[["run_id", "slot", *PAIR, "warmth", "brightness"]].merge(scores, on=["run_id", "slot"])
    right = {}
    for user, (reading, sign) in USERS.items():
        most, least = (rows.set_index("run_id") for rows in extremes(portraits, reading))
        right[user] = (np.sign(most[user] - least[user]) * sign + 1) / 2
    return pd.DataFrame(right).join(portraits.drop_duplicates("run_id").set_index("run_id")[PAIR])


# ---- real people ---------------------------------------------------------------------------------


def questions(table: pd.DataFrame, each: int) -> pd.DataFrame:
    """
    A fixed draw of up to `each` questions per person. Only those with two pictures that this person hasn't judged in the 8
    pairs: Pick-a-Pic keeps showing the picture that was chosen last, so many questions of the test set contain an example.
    """
    shown = [{*row["reference_list"][:8], *row["reference_list_bad"][:8]} for _, row in table.iterrows()]
    new = np.array([first not in seen and second not in seen for first, second, seen in zip(table["image0"], table["image1"], shown)])
    print(f"{len(table)} questions about {table['user_id'].nunique()} people; both pictures are new in {sum(new)}", flush=True)
    table = table[new & table["label0"].isin([0, 1])]
    return table.sample(frac=1, random_state=0).groupby("user_id").head(each).sort_index()


def judge_people(args):
    """The test set of the large judge's authors: from 8 choices of a person, guess another one."""
    os.makedirs(args.out, exist_ok=True)
    table = questions(personal.load_benchmark(), args.each)
    judges, rows = {name: judge_of_taste(name) for name in args.judge}, []
    for row, question in table.iterrows():
        history, prompt = UserHistory.from_benchmark(question), str(question["prompt"])
        pair = [personal.open_picture(question[k]) for k in ("image0", "image1")]
        rows.append({"row": row, "person": question["user_id"]})
        for name, judge_of in judges.items():
            first, second = judge_of(history)(pair, [prompt] * 2)
            rows[-1][name] = (np.sign(first - second) * (1 if question["label0"] == 1 else -1) + 1) / 2
        if len(rows) % 50 == 0:
            print(f"{len(rows)} of {len(table)} questions done", flush=True)
    rows = pd.DataFrame(rows).set_index(["row", "person"])
    for name in judges:
        rows[[name]].to_csv(os.path.join(args.out, f"people_{name}.csv"))
    print(rows.mean())


# ---- steering ------------------------------------------------------------------------------------


def steer(args):
    """
    The same people and the same noise, once for each of two users with opposite tastes. Steered with "when": likeness and light
    count once they can be seen. The user's taste takes the place of the average taste (the quality judge) and counts as much as likeness.
    """
    from portrait_fk.rewards.composite import build_portrait_reward

    with open(os.path.join(args.after, "plan.json")) as f:
        plan = json.load(f)
    portraits, judge_of = plain_portraits(args.portraits), judge_of_taste(args.judge)
    with open(os.path.join(args.out, f"judge_{args.judge}.json")) as f:
        spread = json.load(f)["taste_spread"]
    world = open_world(plan, args.faces or plan["faces_dir"], args.prompts)
    known = calibrate({face: [load_trace(t) for t in sorted(glob(os.path.join(args.after, "runs", "plain", face, "*", "*", "trace.json")))] for face in world.faces})
    cfg = replace(SteerConfig.for_steps(plan["time_steps"], num_particles=plan["particles"], **getattr(world.pipe, "size", {})), **METHODS["trust"])
    halves = portraits.drop_duplicates("face").set_index("face")["half"]
    tastes = {(user, half): judge_of(eight_pairs(portraits[portraits["half"] != half], user)) for user in OPPOSITES[0] for half in (0, 1)}
    rows = []
    pairs = [(face, p) for face in world.faces for p in range(len(world.prompts))] if args.pairs is None else example_pairs(world.faces, world.prompts)[:args.pairs]
    for face, p in pairs:
        weights = taste_weights(known[face].trust.scale, spread)
        for user in OPPOSITES[0]:
            reward = build_portrait_reward(reference_face=world.target_picture(face, p), light=world.prompts[p]["light"], quality=None,
                                           include_personal=tastes[user, halves[face]], weights={**weights, "diversity": 0})
            made = make_run(world, (user.replace(" ", "_"), face, p, NOISE), cfg, reward, args.out, known[face].trust)
            rows += [{**row, "user": user, "select": sum(w * row[f"steer_{k}"] for k, w in weights.items())} for row in made]
        print(f"{face}, look {p}: done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "steered.csv"), index=False)


def taste_weights(scale: dict, spread: float) -> dict:
    """Every judge is divided by its typical spread between plain portraits."""
    return {"identity": IMPORTANCE["identity"] / scale["identity"], "lighting": IMPORTANCE["lighting"] / scale["lighting"], "personal": TASTE / spread}


def follows_taste(delivered: pd.DataFrame, main: Results, unit: float) -> dict:
    """How much warmer is what the user gets who likes it warm, than what the other one gets? And how good are the portraits otherwise?"""
    warm, cold = (delivered[delivered["user"] == user].groupby(PAIR)["warmth"].mean() for user in OPPOSITES[0])
    marks = {}
    for k in main.marks:
        centre, spread = main.typical[k]
        marks[k] = interval(((delivered[f"judge_{k}"] - delivered.join(centre, on=PAIR)["centre"]) / spread).groupby([delivered[c] for c in PAIR]).mean())
    return {"warmer": interval((warm - cold) / unit), "marks": marks}


def steering(args, main: Results, portraits: pd.DataFrame, spread: float) -> dict:
    steered = pd.read_csv(os.path.join(args.out, "steered.csv"))
    best = steered.loc[steered.groupby("run_id")["select"].idxmax()].reset_index(drop=True)
    best["warmth"] = [read_light(Image.open(os.path.join(args.out, "runs", run, "final", f"{slot:02d}.png")))["warmth"] for run, slot in zip(best["run_id"], best["slot"])]
    scores, chosen = pd.read_csv(os.path.join(args.out, f"scores_{args.judge}.csv")), []
    plain = portraits.merge(scores, on=["run_id", "slot"])
    for user in OPPOSITES[0]:
        total = pd.Series(0.0, index=plain.index)
        for face, known in main.calibration.items():
            rows, w = plain["face"] == face, taste_weights(known.trust.scale, spread)
            total[rows] = w["identity"] * plain["steer_identity"] + w["lighting"] * plain["steer_lighting"] + w["personal"] * plain[user]
        chosen.append(plain.loc[total.groupby(plain["run_id"]).idxmax()].assign(user=user))
    unit = within_run_sd([group.to_numpy() for _, group in portraits.groupby("run_id")["warmth"]])
    return {"unit": unit, "steered": follows_taste(best, main, unit), "choosing": follows_taste(pd.concat(chosen, ignore_index=True), main, unit)}


def taste_sheets(args, portraits: pd.DataFrame) -> None:
    """The delivered portraits for both users, and the eight pairs of one of them, also as two folders for studio.py --likes and --dislikes."""
    best = pd.read_csv(os.path.join(args.out, "steered.csv"))
    best = best.loc[best.groupby("run_id")["select"].idxmax()].set_index("run_id")["slot"]
    with open(os.path.join(args.portraits, "plan.json")) as f:
        plan = json.load(f)
    examples = [(face, p) for face, p in example_pairs(plan["faces"], plan["prompts"]) if run_id("warm_light", face, p, NOISE) in best]
    runs = [[run_id(user.replace(" ", "_"), face, p, NOISE) for face, p in examples] for user in OPPOSITES[0]]
    files = [[os.path.join(args.out, "runs", run, "final", f"{int(best[run]):02d}.png") for run in row] for row in runs]
    picture_grid(os.path.join(args.out, "taste.jpg"), files, [plan["prompts"][p]["name"] for _, p in examples], [f"likes {user}" for user in OPPOSITES[0]])
    shown, files = eight_pairs(portraits[portraits["half"] == 1], OPPOSITES[0][0]), []
    for name, pictures in (("liked", shown.liked), ("disliked", shown.disliked)):
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        files.append([os.path.join(args.out, name, f"{i}.jpg") for i in range(len(pictures))])
        for file, picture in zip(files[-1], pictures):
            picture.save(file, quality=90)
    picture_grid(os.path.join(args.out, "eight_pairs.jpg"), files, [""] * len(shown.liked), ["I like this", "not this"])


# ---- the page ------------------------------------------------------------------------------------


def score(args):
    main, portraits, found = Results(args.after), plain_portraits(args.portraits), lambda name: os.path.join(args.out, name)
    num = {"portraits": {name: json.load(open(found(f"judge_{name}.json"))) for name in JUDGES if os.path.exists(found(f"judge_{name}.json"))}}
    percent = lambda c: f"**{c['diff']:.0%}** ({max(c['low'], 0):.0%} to {min(c['high'], 1):.0%})"
    lines = ["# Can a judge learn somebody's taste?\n",
             "## Invented users, whose taste is known exactly\n",
             "One always prefers the warmer of two portraits, one the colder, one the brighter, one the darker. Each showed the judge 8 pairs of portraits. Then the judge "
             f"had to say which of two portraits of other people this user would prefer, {next(iter(num['portraits'].values()))['runs']} times per user. Guessing gives 50%.\n",
             "| Judge | " + " | ".join(" or ".join(pair) for pair in OPPOSITES) + " | Time per picture |", "|---|" + "---|" * (len(OPPOSITES) + 1)]
    lines += [f"| {JUDGES[name]} | " + " | ".join(percent(c) for c in result["both"].values()) + f" | {result['seconds_per_picture']:.2f} s |" for name, result in num["portraits"].items()]
    lines += ["\nEach taste is counted together with its opposite, so a judge that only follows a taste of its own gets 50%. 95% intervals over the pairs of face and look. "
              "The light meter reads exactly what these users care about. So for the small judge the question was only whether 8 pairs are enough to find out what that is."]

    choices = [pd.read_csv(found(f"people_{name}.csv"), index_col=["row", "person"]) for name in JUDGES if os.path.exists(found(f"people_{name}.csv"))]
    if choices:
        choices = pd.concat(choices, axis=1, join="inner")
        by_person = choices.groupby("person").mean()
        num["people"] = {"people": len(by_person), "questions": len(choices), "right": {name: interval(by_person[name]) for name in choices}}
        lines += ["\n## Real people\n",
                  f"{len(by_person)} people who chose between pictures on the website Pick-a-Pic. The judge saw 8 pairs with the choice of a person, and had to guess what the same person "
                  f"chose in another pair ({len(choices)} questions). The pictures show anything, not only portraits. Only questions with two pictures that aren't among the examples.\n",
                  "| Judge | Right | Better than knowing nothing about the person |", "|---|---|---|"]
        for name, c in num["people"]["right"].items():
            better = interval(by_person[name] - by_person["average"]) if "average" in by_person and name != "average" else None
            if better:
                num["people"].setdefault("better_than_average_taste", {})[name] = better
            lines.append(f"| {JUDGES[name]} | {percent(c)} | " + (f"{better['diff']:+.0%} ({better['low']:+.0%} to {better['high']:+.0%})" if better else "") + " |")
        lines += ["\n95% intervals over the people."]

    if os.path.exists(found("steered.csv")):
        num["steering"] = steering(args, main, portraits, num["portraits"][args.judge]["taste_spread"])
        unit = num["steering"]["unit"]
        lines += ["\n## Portraits for two users with opposite tastes\n",
                  f"The same people and the same noise, for the user who likes warm light and for the one who likes cold light. The {args.judge} judge knows them from their "
                  "8 pairs. Their taste counts as much as likeness, and takes the place of the judge of average taste.\n",
                  "| | How much warmer the first user's portraits are | " + " | ".join(f"{NAMES[k]} of the portraits" for k in main.marks) + " |",
                  "|---|---|" + "---|" * len(main.marks)]
        lines += [f"| {title} | **{fmt(result['warmer'])}** | " + " | ".join(fmt(result["marks"][k]) for k in main.marks) + " |"
                  for title, result in ((f"Choosing from {main.plan['particles']} plain portraits", num["steering"]["choosing"]),
                                        (f"Steering {main.plan['particles']} portraits", num["steering"]["steered"]))]
        lines += [f"\nIn standard deviations between plain portraits (for warmth, 1 is {unit:.1f} units of b*). The marks compare with an average plain portrait of the same face and look."]
        taste_sheets(args, portraits)
        lines += ["\n![for two users](taste.jpg)\n\nNot hand-picked: one look per face in a fixed order. What the judge was shown by the user who likes warm light:\n\n![eight pairs](eight_pairs.jpg)"]
    with open(found("numbers.json"), "w") as f:
        json.dump(num, f, indent=1)
    page = "\n".join(lines) + "\n"
    with open(found("TASTE.md"), "w", encoding="utf-8") as f:
        f.write(page)
    print(page)
    return num


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    commands = {"portraits": judge_portraits, "people": judge_people, "steer": steer, "score": score}
    for name in commands:
        command = sub.add_parser(name)
        command.add_argument("--out", default=os.path.join(ROOT, "runs", "taste"))
        if name != "people":
            command.add_argument("portraits", help="folder with plain runs whose pictures were kept, e.g. the output of four_faces.py")
        if name in ("portraits", "people"):
            command.add_argument("--judge", nargs="+", choices=[j for j in JUDGES if j != "average" or name == "people"], default=["small"])
        else:
            command.add_argument("--judge", choices=["small", "laptop"], default="small", help="the one that steers")
            command.add_argument("--after", required=True, help="folder of the finished main experiment")
        if name == "people":
            command.add_argument("--each", type=int, default=7, help="questions per person")
        if name == "steer":
            command.add_argument("--faces", help="folder of the reference faces, if it has moved since the main experiment")
            command.add_argument("--prompts", default=os.path.join(ROOT, "configs", "prompts.json"))
            command.add_argument("--pairs", type=int, help="only a few pairs of face and look, to try it out")
    args = ap.parse_args()
    commands[args.what](args)
