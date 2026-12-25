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
    LearnUserPrefReward,
    LearnUserPrefScorer,
    UserHistory,
    build_prompt,
    load_preference_tokens,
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
    r([rand_img(2)], ["a portrait"])
    assert scorer._prefix is prefix  # context not recomputed
    assert -1 <= a[0] <= 1


def test_load_real_preference_tokens():
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download("wenyii/learn-user-pref", "prompt_pool.pt")
    except Exception as e:  # offline
        pytest.skip(str(e))
    t = load_preference_tokens(path)
    assert t.ndim == 2 and t.shape[1] == 4096  # Idefics2-8B hidden size
    assert torch.isfinite(t).all()
