"""
Judges of one person's taste, told by a few pairs of pictures: this one I like, this one I don't.

Small: `TasteDirection`. In which direction do the liked pictures differ from the disliked ones, and how far
does a new picture lie in it? Nothing is trained. It works with what is loaded anyway, even on a laptop.

Large: `LearnUserPrefScorer`, from "Learning User Preferences for Image Generation Model" (Mo et al.,
arXiv:2508.08220; github.com/Mowenyii/learn-user-pref, MIT licence). It is Idefics2-8B plus their LoRA and
10 learned "preference tokens". It sees a user's history as 8 (disliked, liked) image pairs in context, then
reads off P("+") vs P("-") for a query image.

This is a re-implementation of their eval.py scoring path that avoids importing their train2.py (which needs
deepspeed). The only architectural change in their model class is that it prepends the preference tokens to
the LM input embeddings, which we do directly on the stock HF Idefics2 modules.

Speed-up for steering: the 16 pictures of a user are the same for every particle and every check, so their
KV cache is computed once per user. Each picture then only runs its own ~100 tokens instead of ~1.3k.
tests/test_personal.py checks that cached and uncached scores are equal.

scripts/taste_test.py measures how often each of them is right about somebody's taste.
"""

from __future__ import annotations

import copy
import io
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch

from .lighting import UNITS, read_light

# In steering, the small judge counts as two, one for each pair of eyes. Nobody measured when and where these two can see,
# but each looks with the same eyes as a judge that was measured. So it is believed as early as that one, about the same part.
SAME_EYES = {"taste_light": "lighting", "taste_rest": "quality"}
WORDS = {"brightness": ("bright", "dark"), "contrast": ("strong contrast", "soft contrast"), "warmth": ("warm", "cold"),
         "tint": ("pinkish", "greenish"), "colour": ("colourful", "pale")}
CONTEXT_SIZE = 512  # eval.py resizes every image to 512x512 before processing
PLUS_ID, MINUS_ID = 648, 387  # "+" / "-" token ids hard-coded in eval.py


# ----------------------------------------------------------------------------- user data


@dataclass
class UserHistory:
    """A user's taste as (disliked, liked) pairs; prompts[i] is the prompt shown for pair i (optional)."""

    liked: List = field(default_factory=list)
    disliked: List = field(default_factory=list)
    prompts: Optional[List[str]] = None
    user_id: str = ""

    def __post_init__(self):
        if len(self.liked) != len(self.disliked):
            raise ValueError("need the same number of liked and disliked images")

    @classmethod
    def from_benchmark(cls, row, num_pairs: int = 8) -> "UserHistory":
        """What one person chose before: a row of `load_benchmark`."""
        return cls(
            liked=[open_picture(b) for b in row["reference_list"][:num_pairs]],
            disliked=[open_picture(b) for b in row["reference_list_bad"][:num_pairs]],
            prompts=[str(p) for p in row["reference_prompt_list"][:num_pairs]],
        )

    @classmethod
    def from_folders(cls, liked_dir: str, disliked_dir: str, num_pairs: int = 8) -> "UserHistory":
        """The first pictures of both folders, in the order of their names."""
        from PIL import Image, ImageOps

        def load(d):
            fs = sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
            if not fs:
                raise ValueError(f"no pictures in {d}")
            return [ImageOps.exif_transpose(Image.open(os.path.join(d, f))).convert("RGB") for f in fs[:num_pairs]]

        liked, disliked = load(liked_dir), load(disliked_dir)
        n = min(len(liked), len(disliked))
        return cls(liked=liked[:n], disliked=disliked[:n])


def open_picture(content: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(content)).convert("RGB")


def load_benchmark():
    """
    Choices of real people, collected by Pick-a-Pic v2 and put together by the authors of the large judge (550 MB, downloaded
    once). One row per person: 8 pairs of pictures (reference_list: what they chose, reference_list_bad: what they didn't),
    and a ninth pair (image0, image1) with their answer (label0 = 1: they chose image0).
    """
    from huggingface_hub import hf_hub_download

    return read_table(hf_hub_download("wenyii/learn-user-pref", "bench_test_w_bad.pkl", repo_type="dataset"))


# What a saved table consists of, under its names in the various versions of pandas and numpy.
TABLE_PARTS = {
    "builtins": ("slice", "bytearray"),
    "__builtin__": ("slice", "bytearray"),
    "_codecs": ("encode",),
    "functools": ("partial",),  # can only call what is in this list
    "numpy": ("ndarray", "dtype"),
    "numpy.core.multiarray": ("_reconstruct", "scalar"),
    "numpy._core.multiarray": ("_reconstruct", "scalar"),
    "numpy.core.numeric": ("_frombuffer",),
    "numpy._core.numeric": ("_frombuffer",),
    "pandas": ("DataFrame", "Index", "RangeIndex", "StringDtype"),
    "pandas.arrays": ("StringArray",),
    "pandas._libs.arrays": ("__pyx_unpickle_NDArrayBacked",),
    "pandas._libs.internals": ("_unpickle_block",),
    "pandas.core.frame": ("DataFrame",),
    "pandas.core.internals.blocks": ("new_block",),
    "pandas.core.internals.managers": ("BlockManager",),
    "pandas.core.indexes.base": ("Index", "_new_Index"),
    "pandas.core.indexes.numeric": ("Int64Index",),
    "pandas.core.indexes.range": ("RangeIndex",),
}


def read_table(path: str):
    """A table that was saved as a pickle. Only the parts of a table are let in, because a pickle could run any code."""
    import pickle

    from pandas.compat import pickle_compat

    class TablesOnly(pickle_compat.Unpickler):
        def find_class(self, module, name):
            if name not in TABLE_PARTS.get(module, ()):
                raise pickle.UnpicklingError(f"{module}.{name} is not part of a table")
            return super().find_class(module, name)

    with open(path, "rb") as f:
        return TablesOnly(f).load()


def build_prompt(num_pairs: int, ref_prompts: Optional[Sequence[str]], tgt_prompt: str) -> str:
    """Exactly the chat format of learn-user-pref eval.py `calculate_score` (disliked '-' then liked '+')."""
    s = ""
    for i in range(num_pairs):
        if ref_prompts is None:
            q = "User:<image>Score for this image?<end_of_utterance>\n"
            s += q + "Assistant: -<end_of_utterance>\n" + q + "Assistant: +<end_of_utterance>\n"
        else:
            q = f"User:<image>The prompt is '{ref_prompts[i]}' Score for this image?<end_of_utterance>\n"
            s += q + "Assistant: -<end_of_utterance>\n" + q + "Assistant: +<end_of_utterance>\n"
    if ref_prompts is not None and tgt_prompt:
        s += f"User:<image>The prompt is '{tgt_prompt}' Score for this image?<end_of_utterance>\n"
    else:
        s += "User:<image>Score for this image?<end_of_utterance>\n"
    return s + "Assistant: "


def load_preference_tokens(path: str) -> torch.Tensor:
    """
    prompt_pool.pt is a pickled `prompt_pool.PromptPool` nn.Module. Unpickle it against a stand-in class (no need for
    their repo) and return its (length, 4096) prompt. Only tensors and that class are let in: a pickle could run any code.
    """
    stand_in = type("PromptPool", (torch.nn.Module,), {"__module__": "prompt_pool"})
    with torch.serialization.safe_globals([stand_in]):
        obj = torch.load(path, map_location="cpu", weights_only=True)
    prompt = obj.prompt if hasattr(obj, "prompt") else obj["prompt"]
    return prompt.detach().float()


# ----------------------------------------------------------------------------- scorer


class LearnUserPrefScorer:
    def __init__(self, model, processor, preference_tokens: Optional[torch.Tensor] = None, max_batch: int = 4):
        base = model.get_base_model() if hasattr(model, "get_base_model") else model  # unwrap PeftModel
        self.model, self.core, self.lm_head = model, base.model, base.lm_head
        self.processor = processor
        self.max_batch = max_batch
        emb = self.core.text_model.get_input_embeddings()
        self.device, self.dtype = emb.weight.device, emb.weight.dtype
        self.prompt_tokens = (
            None if preference_tokens is None else preference_tokens.to(self.device, self.dtype).unsqueeze(0)
        )
        self.image_token_id = self.core.config.image_token_id
        self.image_seq_len = self.core.config.perceiver_config.resampler_n_latents
        self._prefix = None  # what was computed once for the current user: (history, its token ids, kv cache, length)

    @classmethod
    def from_pretrained(
        cls,
        base: str = "HuggingFaceM4/idefics2-8b",
        adapter: str = "wenyii/learn-user-pref",
        load_in_4bit: Optional[bool] = None,
        device: Optional[str] = None,
        max_batch: int = 4,
    ) -> "LearnUserPrefScorer":
        """
        fp16 needs ~17 GB of VRAM; on a 16 GB T4 use load_in_4bit (the default when <20 GB is free).
        Their LoRA was trained on an fp16 base, so 4-bit scores differ slightly from the paper's.
        """
        from huggingface_hub import hf_hub_download
        from peft import PeftModel
        from transformers import AutoProcessor, Idefics2ForConditionalGeneration

        from portrait_fk.device import default_device

        device = device or default_device()
        if load_in_4bit is None:
            load_in_4bit = device.startswith("cuda") and torch.cuda.mem_get_info()[1] < 20 * 2**30
        kw = {"torch_dtype": torch.float16 if device.startswith("cuda") else torch.float32, "low_cpu_mem_usage": True}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
            kw["device_map"] = {"": torch.device(device).index or 0}
        processor = AutoProcessor.from_pretrained(
            base, size={"longest_edge": 448, "shortest_edge": 378}, do_image_splitting=False
        )
        model = Idefics2ForConditionalGeneration.from_pretrained(base, **kw)
        if not load_in_4bit:
            model = model.to(device)
        model = PeftModel.from_pretrained(model, adapter).eval()
        tokens = load_preference_tokens(hf_hub_download(adapter, "prompt_pool.pt"))
        return cls(model, processor, tokens, max_batch=max_batch)

    # -- pieces

    def _pixels(self, images):
        imgs = [im.convert("RGB").resize((CONTEXT_SIZE, CONTEXT_SIZE)) for im in images]
        out = self.processor.image_processor([imgs], return_tensors="pt")
        return out["pixel_values"].to(self.device), out["pixel_attention_mask"].to(self.device)

    @torch.no_grad()
    def _image_hidden(self, images) -> torch.Tensor:
        """(num_images, image_seq_len, hidden): same vision path as Idefics2ModelPreferTokens.forward."""
        pv, pam = self._pixels(images)
        n = pv.shape[1]
        pv = pv.view(n, *pv.shape[2:]).to(self.dtype)
        pam = pam.view(n, *pam.shape[2:])
        ps = self.core.config.vision_config.patch_size
        sub = pam.unfold(dimension=1, size=ps, step=ps).unfold(dimension=2, size=ps, step=ps)
        patch_mask = (sub.sum(dim=(-1, -2)) > 0).bool()
        h = self.core.vision_model(pixel_values=pv, patch_attention_mask=patch_mask).last_hidden_state
        return self.core.connector(h, attention_mask=patch_mask.view(n, -1))

    def _embed(self, input_ids, image_hidden) -> torch.Tensor:
        e = self.core.text_model.get_input_embeddings()(input_ids)
        return self.core.inputs_merger(input_ids=input_ids, inputs_embeds=e, image_hidden_states=image_hidden)

    def _with_prompt_tokens(self, embeds):
        if self.prompt_tokens is None:
            return embeds
        return torch.cat([self.prompt_tokens.expand(embeds.shape[0], -1, -1), embeds], dim=1)

    def _p_plus(self, last_hidden) -> torch.Tensor:
        logits = self.lm_head(last_hidden).float()
        return torch.softmax(logits[:, [PLUS_ID, MINUS_ID]], dim=-1)[:, 0]

    def _input_ids(self, history: UserHistory, tgt_prompt: str) -> torch.Tensor:
        text = build_prompt(len(history.liked), history.prompts, tgt_prompt)
        n_img = 2 * len(history.liked) + 1
        # placeholder images: only the token layout is needed here, not pixels
        from PIL import Image

        blank = [Image.new("RGB", (CONTEXT_SIZE, CONTEXT_SIZE))] * n_img
        return self.processor(text=text, images=blank, return_tensors="pt")["input_ids"].to(self.device)

    @staticmethod
    def _context(history: UserHistory):
        ctx = []
        for bad, good in zip(history.disliked, history.liked):
            ctx += [bad, good]
        return ctx

    # -- scoring

    @torch.no_grad()
    def score_uncached(self, images, history: UserHistory, tgt_prompt: str = "") -> List[float]:
        """Reference path: one full forward per image, as in eval.py."""
        ids = self._input_ids(history, tgt_prompt)
        ctx_hidden = self._image_hidden(self._context(history))
        out = []
        for im in images:
            hidden = torch.cat([ctx_hidden, self._image_hidden([im])])
            emb = self._with_prompt_tokens(self._embed(ids, hidden))
            h = self.core.text_model(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], device=self.device),
                                     use_cache=False).last_hidden_state
            out.append(float(self._p_plus(h[:, -1])))
        return out

    @torch.no_grad()
    def _once_per_user(self, history: UserHistory, ids: torch.Tensor):
        """The kv cache of everything before the query image. It is the same for every picture and every prompt."""
        from transformers import DynamicCache

        # the history itself is kept, not its id(): the address of a forgotten one can be given to the next user
        if self._prefix is None or self._prefix[0] is not history or not torch.equal(self._prefix[1], ids):
            embeds = self._with_prompt_tokens(self._embed(ids, self._image_hidden(self._context(history))))
            out = self.core.text_model(inputs_embeds=embeds, past_key_values=DynamicCache(), use_cache=True,
                                       attention_mask=torch.ones(embeds.shape[:2], device=self.device))
            self._prefix = (history, ids, out.past_key_values, embeds.shape[1])
        return self._prefix[2:]

    @torch.no_grad()
    def score(self, images, history: UserHistory, tgt_prompt: str = "") -> List[float]:
        """P('+') per image, reusing the user-context KV cache across images."""
        ids = self._input_ids(history, tgt_prompt)
        split = int((ids[0] == self.image_token_id).nonzero().flatten()[-self.image_seq_len])  # first token of the query image's block
        cache, prefix_len = self._once_per_user(history, ids[:, :split])
        suffix = ids[:, split:]
        out: List[float] = []
        for i in range(0, len(images), self.max_batch):
            chunk = images[i : i + self.max_batch]
            n = len(chunk)
            emb = self._embed(suffix.expand(n, -1), self._image_hidden(chunk))
            kv = copy.deepcopy(cache)
            kv.batch_repeat_interleave(n)
            mask = torch.ones(n, prefix_len + suffix.shape[1], device=self.device)
            h = self.core.text_model(inputs_embeds=emb, past_key_values=kv, attention_mask=mask,
                                     use_cache=True).last_hidden_state
            out += self._p_plus(h[:, -1]).tolist()
        return out


class LearnUserPrefReward:
    """FK reward: 2 * P('+') - 1, in [-1, 1] like the other reward terms."""

    def __init__(self, history: UserHistory, scorer: Optional[LearnUserPrefScorer] = None, use_prompt: bool = True):
        self.history = history
        self.scorer = scorer or LearnUserPrefScorer.from_pretrained()
        self.use_prompt = use_prompt and history.prompts is not None

    def __call__(self, images, prompts=None) -> List[float]:
        tgt = prompts[0] if (self.use_prompt and prompts) else ""
        return [2.0 * p - 1.0 for p in self.scorer.score(list(images), self.history, tgt)]


# ----------------------------------------------------------------------------- the small judge


class TasteDirection:
    """
    How far a picture lies in the direction from the disliked pictures to the liked ones.

    It looks with two pairs of eyes: a CLIP model for whatever is in the picture, and the light meter, because CLIP hardly
    sees light. Each is measured in units of how much this user's pairs differ in it. So both count, and where the pairs
    agree with each other counts more. `see` is any judge or model with .images, by default PickScore, which is loaded anyway.
    """

    def __init__(self, history: UserHistory, see=None, light_meter: bool = True):
        if see is None:
            from . import get

            see = get("PickScore")
        self.eyes = {"taste_rest": see.images, **({"taste_light": light_readings} if light_meter else {})}
        self.directions = {}
        for name, look in self.eyes.items():
            steps = look(history.liked).float() - look(history.disliked).float()
            self.directions[name] = steps.mean(0) / steps.pow(2).sum(1).mean().clamp(min=1e-9)

    def judges(self) -> Dict[str, Callable]:
        """For steering: one judge for each pair of eyes, see SAME_EYES. Their sum is the taste."""
        return {name: lambda images, prompts=None, name=name: (self.eyes[name](images).float() @ self.directions[name]).tolist() for name in self.eyes}

    def __call__(self, images, prompts=None) -> List[float]:
        return [sum(parts) for parts in zip(*(judge(images) for judge in self.judges().values()))]


def light_readings(images) -> torch.Tensor:
    """What the light meter reads: one row per picture, in its units."""
    return torch.tensor([[reading[k] / unit for k, unit in UNITS.items()] for reading in map(read_light, images)])


def light_in_words(history: UserHistory) -> List[str]:
    """What the pairs say about the light this user likes. Only what they clearly agree on, the clearest first."""
    steps = light_readings(history.liked) - light_readings(history.disliked)
    if len(steps) < 4:
        return []  # too few to tell a preference from chance
    clear = (steps.mean(0) / (steps.std(0) / len(steps) ** 0.5).clamp(min=1e-9)).tolist()
    return [WORDS[k][value < 0] for k, value in sorted(zip(UNITS, clear), key=lambda item: -abs(item[1])) if abs(value) > 3]
