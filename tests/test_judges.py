"""The light meter, and loading the independent quality judge."""

import importlib.util
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from portrait_fk.rewards.lighting import LightMeter, read_light


def grey(level, tint=(0, 0, 0), size=64):
    return Image.fromarray(np.clip(np.full((size, size, 3), level) + np.array(tint), 0, 255).astype(np.uint8))


def test_light_readings_mean_what_they_say():
    dark, bright, warm, cool = grey(40), grey(210), grey(128, (40, 0, -40)), grey(128, (-40, 0, 40))
    assert read_light(dark)["brightness"] < 25 < 80 < read_light(bright)["brightness"]
    assert read_light(warm)["warmth"] > 10 and read_light(cool)["warmth"] < -10
    assert read_light(bright)["contrast"] == pytest.approx(0, abs=1e-6)


def test_light_meter_ranks_by_distance_to_the_target():
    dark, mid, bright = LightMeter({"brightness": 20})([grey(45), grey(120), grey(220)])
    assert dark > mid > bright and dark <= 0
    photo = grey(150, (30, 0, -20))
    same, other = LightMeter(photo)([photo, grey(60)])
    assert same == pytest.approx(0) and other < -1
    with pytest.raises(ValueError):
        LightMeter({"mood": 3})


def test_colours_changed_afterwards_read_as_they_should():
    from skimage import data

    from scripts.colours_afterwards import as_asked, with_average_of

    astronaut, cup = (Image.fromarray(picture).resize((128, 128)) for picture in (data.astronaut(), data.coffee()))
    mixed, wanted = read_light(with_average_of(astronaut, cup)), read_light(cup)
    assert [mixed[k] for k in ("brightness", "warmth", "tint")] == pytest.approx([wanted[k] for k in ("brightness", "warmth", "tint")], abs=2)
    for look in json.load(open("configs/prompts.json")):
        before, after = LightMeter(look["light"])([astronaut, as_asked(astronaut, look["light"])])
        assert after > max(before, -0.25)  # not exactly 0: a screen can't show some of the new colours


def test_every_prompt_has_a_light_target():
    with open("configs/prompts.json") as f:
        for p in json.load(f):
            LightMeter(p["light"])


def test_faces_are_found_whether_large_or_small():
    """With insightface's usual setting, close-ups have 'no face' and would score zero likeness."""
    if importlib.util.find_spec("insightface") is None:
        pytest.skip("insightface not installed")
    if not os.path.isdir(os.path.expanduser("~/.insightface/models/buffalo_l")):
        pytest.skip("ArcFace weights not downloaded")
    from skimage import data

    from portrait_fk.rewards.identity import IdentityReward

    photo = Image.fromarray(data.astronaut())
    close_up = photo.crop((150, 40, 290, 200)).resize((512, 512))
    far = Image.new("RGB", (512, 512), "grey")
    far.paste(photo.resize((256, 256)), (128, 128))
    judge = IdentityReward(photo)
    scores = judge([close_up, far, Image.new("RGB", (512, 512), "grey")])
    assert judge.last_face_found == [True, True, False]
    assert min(scores[:2]) > 0.6 and scores[2] == 0


class FakeImageReward(torch.nn.Module):
    def __init__(self, med_config, device):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)
        self.register_buffer("position_ids", torch.arange(3))  # newer transformers versions don't save this one

    def score(self, prompt, image):
        return len(prompt)


@pytest.fixture
def fake_download(monkeypatch, tmp_path):
    import huggingface_hub

    from portrait_fk.rewards import quality

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name: str(tmp_path / name))
    monkeypatch.setattr(quality, "_image_reward_code", lambda: type("Code", (), {"ImageReward": FakeImageReward}))
    return tmp_path / "ImageReward.pt"


def test_quality_judge_loads_complete_weights_only(fake_download):
    from portrait_fk.rewards.quality import ImageRewardScorer

    weights = FakeImageReward(None, None).state_dict()
    weights.pop("position_ids")
    torch.save(weights, fake_download)
    assert ImageRewardScorer(device="cpu")([None, None], ["ab", "abc"]) == [2.0, 3.0]

    weights.pop("layer.bias")
    torch.save(weights, fake_download)
    with pytest.raises(RuntimeError, match="layer.bias"):
        ImageRewardScorer(device="cpu")


def test_image_reward_package_can_be_imported():
    """Its own import fails next to our versions, so quality.py loads the scoring network only."""
    pytest.importorskip("timm")
    import importlib.util

    if importlib.util.find_spec("ImageReward") is None:
        pytest.skip("image-reward not installed")
    from portrait_fk.rewards.quality import _image_reward_code

    assert isinstance(_image_reward_code().ImageReward, type)
