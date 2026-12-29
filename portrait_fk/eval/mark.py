"""
Second pass: the independent judges mark the finished images of an experiment.

On an NVIDIA GPU this happens during the experiment. A laptop has no room for these judges next to
the image model, so there they come afterwards. Only runs without marks are looked at.

    python -m portrait_fk.eval.mark runs/laptop
"""

import json
import os
import sys

import pandas as pd
from PIL import Image

from portrait_fk.faceid import about


def main(out: str) -> None:
    from portrait_fk.eval.metrics import Judges

    path = os.path.join(out, "images.csv")
    rows = pd.read_csv(path)
    with open(os.path.join(out, "plan.json")) as f:
        plan = json.load(f)
    todo = rows[rows["judge_identity"].isna()]
    for (face, p_idx), pair in todo.groupby(["face", "prompt_idx"]):
        look = plan["prompts"][p_idx]
        reference = next(os.path.join(plan["faces_dir"], f) for f in os.listdir(plan["faces_dir"]) if os.path.splitext(f)[0] == face)
        judges = Judges(Image.open(reference).convert("RGB"), look["light"], quality=plan["quality_judge"])
        prompt = about(look["prompt"], plan.get("people", {}).get(face))
        for run, images in pair.groupby("run_id"):
            files = [os.path.join(out, "runs", run, "final", f"{slot:02d}.png") for slot in images["slot"]]
            for name, marks in judges([Image.open(f).convert("RGB") for f in files], prompt).items():
                rows.loc[images.index, f"judge_{name}"] = marks
        rows.to_csv(path + ".tmp", index=False)  # after every pair, so nothing is lost if this is stopped
        os.replace(path + ".tmp", path)
        print(f"marked {face}, look {p_idx}", flush=True)
    print(f"{len(todo)} images marked in {path}")


if __name__ == "__main__":
    main(sys.argv[1])
