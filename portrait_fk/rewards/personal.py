"""
Personalised preference reward.

Primary: "Learning User Preferences for Image Generation Model" (Mo et al.,
arXiv:2508.08220; github.com/Mowenyii/learn-user-pref, MIT licence). The scorer is
Idefics2-8B plus their LoRA and 10 learned "preference tokens". It sees a
user's history as 8 (disliked, liked) image pairs in context, then reads off
P("+") vs P("-") for a query image.

This is a re-implementation of their eval.py scoring path that avoids importing
their train2.py (which needs deepspeed). The only architectural change in their
model class is that it prepends the preference tokens to the LM input
embeddings, which we do directly on the stock HF Idefics2 modules.

Speed-up for FK: the 16-image user context is identical for every particle and
every resampling step, so its KV cache is computed once per user. Each particle
then only runs the query-image suffix (~100 tokens instead of ~1.3k).
tests/test_personal.py checks that cached and uncached scores are equal.

Fallback: `PickScoreUserProxy`, a cheap direction in PickScore space from liked
minus disliked images.
"""

from __future__ import annotations

import copy
import io
import os
import sys
import types
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import torch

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
    def from_benchmark(cls, row: int = 0, split: str = "test", num_pairs: int = 8, df=None) -> "UserHistory":
        """A user from the paper's processed Pick-a-Pic v2 benchmark (HF dataset wenyii/learn-user-pref)."""
        from PIL import Image

        if df is None:
            df = load_benchmark(split)
        r = df.iloc[row]
        opener = lambda b: Image.open(io.BytesIO(b)).convert("RGB")
        return cls(
            liked=[opener(r["reference_list"][i]) for i in range(num_pairs)],
            disliked=[opener(r["reference_list_bad"][i]) for i in range(num_pairs)],
            prompts=[str(r["reference_prompt_list"][i]) for i in range(num_pairs)],
            user_id=str(r["user_id"]) if "user_id" in r else f"{split}:{row}",
        )

    @classmethod
    def from_folders(cls, liked_dir: str, disliked_dir: str, num_pairs: int = 8) -> "UserHistory":
        from PIL import Image

        def load(d):
            fs = sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
            return [Image.open(os.path.join(d, f)).convert("RGB") for f in fs[:num_pairs]]

        liked, disliked = load(liked_dir), load(disliked_dir)
        n = min(len(liked), len(disliked))
        return cls(liked=liked[:n], disliked=disliked[:n], user_id=os.path.basename(liked_dir.rstrip("/\\")))


def load_benchmark(split: str = "test"):
    """Download (once) and unpickle a benchmark split: test ~550 MB, val ~440 MB."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("wenyii/learn-user-pref", f"bench_{split}_w_bad.pkl", repo_type="dataset")
    return pd.read_pickle(path)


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
    prompt_pool.pt is a pickled `prompt_pool.PromptPool` nn.Module. Unpickle it
    against a stand-in class (no need for their repo) and return its (length, 4096) prompt.
    """

    class PromptPool(torch.nn.Module):
        pass

    shim = types.ModuleType("prompt_pool")
    shim.PromptPool = PromptPool
    prev = sys.modules.get("prompt_pool")
    sys.modules["prompt_pool"] = shim
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    finally:
        if prev is None:
            sys.modules.pop("prompt_pool", None)
        else:
            sys.modules["prompt_pool"] = prev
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
        self._prefix = None  # (user key, input_ids template, split, kv cache, prefix length)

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
            kw["device_map"] = {"": 0}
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
    def _build_prefix(self, history: UserHistory, tgt_prompt: str):
        from transformers import DynamicCache

        key = (id(history), tgt_prompt)
        if self._prefix is not None and self._prefix[0] == key:
            return self._prefix
        ids = self._input_ids(history, tgt_prompt)
        img_pos = (ids[0] == self.image_token_id).nonzero().flatten()
        split = int(img_pos[-self.image_seq_len])  # first token of the query image's block
        prefix_emb = self._with_prompt_tokens(self._embed(ids[:, :split], self._image_hidden(self._context(history))))
        out = self.core.text_model(inputs_embeds=prefix_emb, past_key_values=DynamicCache(), use_cache=True,
                                   attention_mask=torch.ones(prefix_emb.shape[:2], device=self.device))
        self._prefix = (key, ids, split, out.past_key_values, prefix_emb.shape[1])
        return self._prefix

    @torch.no_grad()
    def score(self, images, history: UserHistory, tgt_prompt: str = "") -> List[float]:
        """P('+') per image, reusing the user-context KV cache across images."""
        _, ids, split, cache, prefix_len = self._build_prefix(history, tgt_prompt)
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


# ----------------------------------------------------------------------------- cheap fallback


class PickScoreUserProxy:
    """cos(image, mean(liked)) - cos(image, mean(disliked)) in PickScore's image space."""

    def __init__(self, liked_images, disliked_images=(), device: str = None):
        from .quality import PickScore

        self.ps = PickScore(device)
        self.device = self.ps.device
        self.direction = self._mean(liked_images)
        if disliked_images:
            self.direction = self.direction - self._mean(disliked_images)
        self.direction = self.direction / self.direction.norm()

    @torch.no_grad()
    def _embed(self, images) -> torch.Tensor:
        px = self.ps.processor(images=list(images), return_tensors="pt")["pixel_values"].to(self.device, self.ps.dtype)
        e = self.ps.model.get_image_features(pixel_values=px).float()
        return e / e.norm(dim=-1, keepdim=True)

    def _mean(self, images) -> torch.Tensor:
        return self._embed(images).mean(0)

    def __call__(self, images, prompts=None) -> List[float]:
        return ((self._embed(images) @ self.direction) * 5.0).cpu().tolist()
