"""
Tests for the learn-user-pref adapter using a tiny random Idefics2 (~15 MB).
The real checkpoint is an 8B model, so these check wiring and equivalence only.
"""

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from PIL import Image  # noqa: E402

from portrait_fk.rewards.personal import (  # noqa: E402
    SAME_EYES,
    LearnUserPrefReward,
    LearnUserPrefScorer,
    TasteDirection,
    UserHistory,
    build_prompt,
    light_in_words,
    load_preference_tokens,
    read_table,
)

TINY = "trl-internal-testing/tiny-Idefics2ForConditionalGeneration"


def rand_img(seed):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).resize((256, 256))


@pytest.fixture(scope="module")
def scorer():
    from transformers import AutoProcessor, Idefics2ForConditionalGeneration

    try:
        model = Idefics2ForConditionalGeneration.from_pretrained(TINY, torch_dtype=torch.float32).eval()
        proc = AutoProcessor.from_pretrained(TINY, size={"longest_edge": 448, "shortest_edge": 378}, do_image_splitting=False)
    except OSError as e:
        pytest.skip(f"offline: {e}")
    torch.manual_seed(0)
    tokens = torch.rand(10, model.config.text_config.hidden_size)
    return LearnUserPrefScorer(model, proc, tokens, max_batch=2)


@pytest.fixture
def history():
    return UserHistory(liked=[rand_img(i) for i in range(3)], disliked=[rand_img(10 + i) for i in range(3)],
                       prompts=["a cat", "a dog in the snow", "portrait, oil painting"])


def test_prompt_format_matches_eval_py():
    # mirrors learn-user-pref/eval.py calculate_score with list prompts
    expected = ""
    for p in ["x", "y"]:
        expected += f"User:<image>The prompt is '{p}' Score for this image?<end_of_utterance>\nAssistant: -<end_of_utterance>\n"
        expected += f"User:<image>The prompt is '{p}' Score for this image?<end_of_utterance>\nAssistant: +<end_of_utterance>\n"
    expected += "User:<image>The prompt is 'z' Score for this image?<end_of_utterance>\nAssistant: "
    assert build_prompt(2, ["x", "y"], "z") == expected


def test_cached_equals_uncached(scorer, history):
    images = [rand_img(100 + i) for i in range(3)]  # odd count exercises a partial batch
    fast = scorer.score(images, history, "a portrait")
    slow = scorer.score_uncached(images, history, "a portrait")
    assert fast == pytest.approx(slow, abs=1e-4)
    assert all(0 <= p <= 1 for p in fast)


def test_preference_tokens_change_scores(scorer, history):
    images = [rand_img(200)]
    with_tokens = scorer.score_uncached(images, history, "a portrait")
    bare = LearnUserPrefScorer(scorer.model, scorer.processor, None)
    assert bare.score_uncached(images, history, "a portrait") != pytest.approx(with_tokens, abs=1e-9)


def test_reward_range_and_cache_reuse(scorer, history):
    r = LearnUserPrefReward(history, scorer=scorer)
    a = r([rand_img(1)], ["a portrait"])
    prefix = scorer._prefix
    b = r([rand_img(2)], ["another portrait, with a longer text"])
    assert scorer._prefix is prefix  # the user's own pictures aren't computed again, not even for another prompt
    assert b == pytest.approx([2 * scorer.score_uncached([rand_img(2)], history, "another portrait, with a longer text")[0] - 1], abs=1e-4)
    assert -1 <= a[0] <= 1


def test_every_user_is_judged_by_their_own_pictures(scorer):
    """The pictures of a user who is no longer needed must not be used for the next one, whose data may get the same address in memory."""
    fresh = lambda first: UserHistory(liked=[rand_img(first)], disliked=[rand_img(first + 50)])
    image = [rand_img(300)]
    for first in range(400, 406):
        history = fresh(first)
        assert scorer.score(image, history) == pytest.approx(scorer.score_uncached(image, history), abs=1e-4)
        del history


class SeesNoLight:
    """Stands in for CLIP: its vectors say what is in the picture (here: which half is textured), but nothing about the light."""

    def images(self, images):
        texture = [[np.asarray(half, dtype=np.float32).std() for half in (im.crop((0, 0, 32, 64)), im.crop((32, 0, 64, 64)))] for im in images]
        e = torch.tensor(np.array(texture)) + 1e-3
        return e / e.norm(dim=-1, keepdim=True)


def picture(colour, busy_left: bool):
    """A plain colour, with a pattern on one side."""
    pixels = np.full((64, 64, 3), colour, dtype=np.uint8)
    side = pixels[:, :32] if busy_left else pixels[:, 32:]
    side[::2] = side[::2] // 2
    return Image.fromarray(pixels)


WARM, COLD = (230, 160, 90), (90, 160, 230)


def test_small_judge_learns_what_the_pairs_have_in_common(tmp_path):
    new = [picture(WARM, True), picture(WARM, False), picture(COLD, True), picture(COLD, False)]
    mixed = [True, False, True, False]
    likes_warm = UserHistory(liked=[picture(WARM, left) for left in mixed], disliked=[picture(COLD, not left) for left in mixed])
    scores = TasteDirection(likes_warm, SeesNoLight())(new)
    assert min(scores[:2]) > max(scores[2:])  # it was the light, not the pattern
    assert light_in_words(likes_warm)[0] == "warm"
    blind = TasteDirection(likes_warm, SeesNoLight(), light_meter=False)(new)
    assert blind[0] == pytest.approx(blind[2], abs=1e-3)  # without the light meter it can't tell warm from cold

    likes_left = UserHistory(liked=[picture(c, True) for c in (WARM, COLD)] * 2, disliked=[picture(c, False) for c in (COLD, WARM)] * 2)
    scores = TasteDirection(likes_left, SeesNoLight())(new)
    assert min(scores[0], scores[2]) > max(scores[1], scores[3])  # and here it was the pattern
    assert light_in_words(likes_left) == []
    judges = TasteDirection(likes_left, SeesNoLight()).judges()  # in steering, one for each pair of eyes
    assert set(judges) == set(SAME_EYES) and np.add(*[judge(new, ["a prompt"] * 4) for judge in judges.values()]) == pytest.approx(scores)
    assert judges["taste_rest"](new)[0] > judges["taste_rest"](new)[1] + 0.1 and judges["taste_light"](new) == pytest.approx([0] * 4, abs=0.1)

    opposite = UserHistory(liked=likes_warm.disliked, disliked=likes_warm.liked)
    assert TasteDirection(opposite, SeesNoLight())(new) == pytest.approx([-s for s in TasteDirection(likes_warm, SeesNoLight())(new)], abs=1e-5)
    assert light_in_words(opposite)[0] == "cold"
    same = UserHistory(liked=likes_warm.liked, disliked=likes_warm.liked)
    assert TasteDirection(same, SeesNoLight())(new) == [0, 0, 0, 0]  # nothing to learn, and no division by zero


def test_taste_from_two_folders(tmp_path):
    for name, pictures in (("likes", [picture(WARM, True)] * 3), ("dislikes", [picture(COLD, True)] * 4), ("nothing", [])):
        (tmp_path / name).mkdir()
        for i, im in enumerate(pictures):
            im.save(tmp_path / name / f"{i}.png")
    history = UserHistory.from_folders(str(tmp_path / "likes"), str(tmp_path / "dislikes"))
    assert len(history.liked) == len(history.disliked) == 3  # as many of one as of the other
    with pytest.raises(ValueError, match="no pictures"):
        UserHistory.from_folders(str(tmp_path / "likes"), str(tmp_path / "nothing"))


def real_people():
    """A table like that of the large judge's authors: two people who like warm pictures, with 4 questions each."""
    import io

    import pandas as pd

    def content(im):
        file = io.BytesIO()
        im.save(file, "PNG")
        return file.getvalue()

    liked, disliked = [[content(picture(colour, left)) for left in (True, False)] * 6 for colour in (WARM, COLD)]
    new = content(picture((220, 170, 100), True)), content(picture((100, 170, 220), True))
    asked = [(*new, 1.0), (*new[::-1], 0.0), (*new, 0.5), (liked[0], new[1], 1.0)]  # the last one is too easy: it contains an example
    return pd.DataFrame([{
        "user_id": user, "reference_list": liked, "reference_list_bad": disliked, "reference_prompt_list": ["a cat"] * 12, "prompt": "a dog",
        "image0": first, "image1": second, "label0": answer} for user in (7, 9) for first, second, answer in asked])


def test_choices_of_real_people(tmp_path, monkeypatch):
    from argparse import Namespace

    import pandas as pd

    from portrait_fk import rewards
    from portrait_fk.rewards import personal
    from scripts import taste_test

    for protocol in (2, 4, 5):  # as saved by different versions
        real_people().to_pickle(tmp_path / "bench.pkl", protocol=protocol)
        assert read_table(str(tmp_path / "bench.pkl")).equals(real_people())
    monkeypatch.setattr(personal, "load_benchmark", lambda: read_table(str(tmp_path / "bench.pkl")))

    class LikesNothing(SeesNoLight):
        def __call__(self, images, prompts):
            return [0.0] * len(images)

    monkeypatch.setitem(rewards._REGISTRY, "PickScore", LikesNothing())
    taste_test.judge_people(Namespace(judge=["small", "average"], out=str(tmp_path / "out"), each=5))
    margins = pd.concat([pd.read_csv(tmp_path / "out" / f"people_{name}.csv", index_col=["row", "person"]) for name in ("small", "average")], axis=1)
    assert list(margins.index) == [(0, 7), (1, 7), (4, 9), (5, 9)]  # nobody's undecided choice, and no picture that was among the examples
    assert (margins["small"] > 0).all() and (margins["average"] == 0).all()
    known = taste_test.about_people(margins)
    assert (known["people"], known["questions"]) == (2, 4) and known["right"]["small"]["diff"] == 1 and known["gain"]["small"]["diff"] == 0.5
    assert len(taste_test.questions(real_people(), each=1)) == 2


def test_two_judges_of_real_people_have_an_equal_say():
    import pandas as pd

    from scripts.taste_test import about_people

    questions = pd.MultiIndex.from_tuples([(0, "a"), (1, "a"), (2, "b"), (3, "b")], names=["row", "person"])
    known = about_people(pd.DataFrame({"small": [0.01, 0.03, -0.01, 0.01], "average": [-10.0, 10.0, 30.0, -10.0]}, index=questions))
    assert [known["right"][name]["diff"] for name in ("small", "average")] == [0.75, 0.5]
    assert known["with_average"]["small"]["diff"] == 0.75  # the first and the last question end in a tie, although one judge uses far bigger numbers


def test_poisoned_files_are_refused(tmp_path):
    """Loading a file from the internet must not run code that somebody hid in it."""
    import functools
    import os
    import pickle

    class Poison:
        def __reduce__(self):
            return os.mkdir, (str(tmp_path / "ran"),)

    torch.save(Poison(), tmp_path / "prompt_pool.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_preference_tokens(str(tmp_path / "prompt_pool.pt"))
    for poison in (Poison(), functools.partial(os.mkdir, str(tmp_path / "ran"))):
        (tmp_path / "bench.pkl").write_bytes(pickle.dumps(poison))
        with pytest.raises(pickle.UnpicklingError, match="mkdir is not part of a table"):
            read_table(str(tmp_path / "bench.pkl"))
    assert not (tmp_path / "ran").exists()


def test_load_real_preference_tokens():
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download("wenyii/learn-user-pref", "prompt_pool.pt")
    except Exception as e:  # offline
        pytest.skip(str(e))
    t = load_preference_tokens(path)
    assert t.ndim == 2 and t.shape[1] == 4096  # Idefics2-8B hidden size
    assert torch.isfinite(t).all()
