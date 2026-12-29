"""
Real portraits on a laptop: Stable Diffusion with FaceID, without an NVIDIA GPU.

SD1.5 itself needs more memory than a laptop can spare, so this uses BK-SDM-Tiny (Kim et al. 2023):
SD1.5 with most of its layers removed and the rest retrained to make up for them. The FaceID adapter
was made for SD1.5, but every layer that is left comes from a known SD1.5 layer, so each gets the
adapter weights that were made for its original.

All heavy networks, the steering judges included, run on an Intel graphics chip through OpenVINO, in
half precision. The checks look at previews from TAESD, a tiny picture decoder that is 15 times
faster than the real one. The pipeline, the steering and the report are the same code as on an
NVIDIA GPU.

    bash scripts/setup_laptop.sh                # once
    bash scripts/run_laptop.sh runs/laptop      # the experiment, one night
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import numpy as np
import torch

SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
TINY = "nota-ai/bk-sdm-tiny"
CLIP = "openai/clip-vit-base-patch16"
WIDTH, HEIGHT = 384, 512  # pictures less than 512 high lose the head-and-shoulders framing
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONVERTED = os.path.join(_ROOT, "runs", "openvino")


# ---- FaceID for the small model ----------------------------------------------------------------
def original_layer(name: str) -> str:
    """
    The SD1.5 attention layer that a BK-SDM-Tiny layer comes from. The small model keeps the first of
    two attention blocks on the way down, the first and third of three on the way up, and has neither
    the innermost level nor the middle block.
    """
    side, level, block, rest = re.fullmatch(r"(down|up)_blocks\.(\d)\.attentions\.(\d)\.(.+)", name).groups()
    if side == "up":
        level, block = int(level) + 1, 2 * int(block)
    return f"{side}_blocks.{level}.attentions.{block}.{rest}"


def fit_adapter(state_dict: dict, layers: list, sd15_layers: list) -> dict:
    """
    An SD1.5 FaceID adapter, renumbered for a model with fewer attention layers. The checkpoint calls
    layers by their number, in the order of `unet.attn_processors`.
    """
    new_number = {str(sd15_layers.index(original_layer(name))): str(i) for i, name in enumerate(layers)}
    weights = {}
    for key, value in state_dict["ip_adapter"].items():
        number, rest = key.split(".", 1)
        if number in new_number:
            weights[f"{new_number[number]}.{rest}"] = value
    return {"image_proj": state_dict["image_proj"], "ip_adapter": weights}


# ---- converting the networks, once -------------------------------------------------------------
class _Call(torch.nn.Module):
    """One particular use of a model, as a network with plain tensors in and out."""

    def __init__(self, model, call):
        super().__init__()
        self.model, self.call = model, call

    def forward(self, *inputs):
        return self.call(self.model, *inputs)


def _shapes(width: int, height: int) -> dict:
    """Input shapes per network; one image at a time."""
    latents = (1, 4, height // 8, width // 8)
    return {"unet": [latents, (1,), (1, 77, 768), (1, 1, 1, 512)], "decoder": [latents], "preview": [latents],
            "text": [(1, 77)], "clip": [(1, 3, 224, 224)], "face": [(1, 3, 112, 112)], "detector": [(1, 3, 320, 320)]}


def convert(width: int, height: int, folder: str) -> None:
    """Write the networks for one picture size as OpenVINO files, about 1 GB. Takes a minute or two."""
    import openvino as ov
    from diffusers import AutoencoderTiny, UNet2DConditionModel
    from huggingface_hub import hf_hub_download
    from transformers import CLIPModel

    from portrait_fk.faceid import load_faceid_adapter
    from portrait_fk.rewards.identity import import_insightface
    from portrait_fk.vendor import load_pipeline

    os.makedirs(folder, exist_ok=True)
    half, shapes = torch.float16, _shapes(width, height)

    def save(name, model):
        ov.save_model(model, os.path.join(folder, f"{name}.part.xml"))
        for ending in ("bin", "xml"):  # the .xml comes last, so a finished .xml means that both are complete
            os.replace(os.path.join(folder, f"{name}.part.{ending}"), os.path.join(folder, f"{name}.{ending}"))

    def save_torch(name, model, call):
        whole = ((1,), (1, 77))  # the time step and the words are whole numbers
        example = tuple(torch.full(shape, 500) if shape in whole else torch.randn(shape, dtype=half) for shape in shapes[name])
        with torch.no_grad():
            save(name, ov.convert_model(torch.export.export(_Call(model, call).eval(), example)))

    faces = import_insightface().utils.ensure_available("models", "buffalo_l")
    save("detector", ov.convert_model(os.path.join(faces, "det_10g.onnx")))
    save("face", ov.convert_model(os.path.join(faces, "w600k_r50.onnx")))
    save_torch("clip", CLIPModel.from_pretrained(CLIP, torch_dtype=half), lambda clip, pixels: clip.get_image_features(pixel_values=pixels))
    decode = lambda vae, latents: vae.decode(latents, return_dict=False)[0]
    save_torch("preview", AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=half), decode)

    pipe = load_pipeline(SD15, dtype=half, device="cpu", unet_id=TINY)
    pipe.vae.disable_slicing()
    save_torch("decoder", pipe.vae, decode)
    save_torch("text", pipe.text_encoder, lambda encoder, words: encoder(words)[0])
    with torch.device("meta"):  # only the layer names are needed, not 3.4 GB of weights
        sd15 = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(SD15, subfolder="unet"))
    adapter = torch.load(hf_hub_download("h94/IP-Adapter-FaceID", "ip-adapter-faceid_sd15.bin"), map_location="cpu", weights_only=True)
    # 0.6: what the laptop numbers in the README were measured with
    load_faceid_adapter(pipe, scale=0.6, state_dict=fit_adapter(adapter, list(pipe.unet.attn_processors), list(sd15.attn_processors)))
    save_torch("unet", pipe.unet, lambda unet, latents, t, text, face: unet(
        latents, t, encoder_hidden_states=text, added_cond_kwargs={"image_embeds": [face]}, return_dict=False)[0])


# ---- running them --------------------------------------------------------------------------------
class Net:
    """A converted network on the graphics chip (or the CPU if there is none), for one image at a time."""

    def __init__(self, name: str, folder: str, shapes: list = None):
        import openvino as ov

        self.core = ov.Core()
        self.settings = {"CACHE_DIR": os.path.join(folder, "cache"), "CACHE_MODE": "OPTIMIZE_SIZE"}  # no second copy of the weights
        self.device = "GPU" if "GPU" in self.core.available_devices else "CPU"
        if self.device == "GPU":  # low priority: the screen and other programs go first
            self.settings.update({"INFERENCE_PRECISION_HINT": "f16", "MODEL_PRIORITY": "LOW"})
        self.model = self.core.read_model(os.path.join(folder, f"{name}.xml"))
        self.wants = [i.element_type.to_dtype() for i in self.model.inputs]
        self.ready = {}  # per input size
        if shapes:
            self.prepare(shapes)
            self.model = None  # won't be needed for other sizes

    def prepare(self, shapes) -> None:
        model = self.model.clone()
        model.reshape({i: list(shape) for i, shape in enumerate(shapes)})
        self.ready[tuple(map(tuple, shapes))] = self.core.compile_model(model, self.device, self.settings)

    def numpy(self, *inputs) -> list:
        shapes = tuple(tuple(v.shape) for v in inputs)
        if shapes not in self.ready:
            self.prepare(shapes)
        out = self.ready[shapes]([np.asarray(v).astype(dtype) for v, dtype in zip(inputs, self.wants)])
        return [out[i].astype(np.float32) for i in range(len(out))]

    def __call__(self, *inputs) -> torch.Tensor:
        return torch.from_numpy(self.numpy(*inputs)[0])

    def each(self, images: torch.Tensor) -> torch.Tensor:
        return torch.cat([self(one[None]) for one in images])

    # What insightface expects of an onnxruntime session:
    def _describe(self, ports):
        size = lambda d: "?" if d.is_dynamic else d.get_length()
        return [type("Port", (), {"name": p.any_name, "shape": [size(d) for d in p.partial_shape]}) for p in ports]

    def get_inputs(self):
        return self._describe(self.model.inputs)

    def get_outputs(self):
        return self._describe(self.model.outputs)

    def run(self, names, feed):
        return self.numpy(*feed.values())


def _use_for_judging(clip: Net, detector: Net, face: Net) -> None:
    """Let ClipEncoder and FaceAnalyzer find the converted networks instead of loading their own."""
    from transformers import CLIPProcessor

    from portrait_fk.rewards.identity import FaceAnalyzer, import_insightface
    from portrait_fk.rewards.vibe import ClipEncoder

    insightface = import_insightface()

    class IntelClip:
        dtype = torch.float32

        def get_image_features(self, pixel_values):
            return clip.each(pixel_values)

    ClipEncoder._cache[CLIP] = (IntelClip(), CLIPProcessor.from_pretrained(CLIP))
    app = insightface.app.FaceAnalysis.__new__(insightface.app.FaceAnalysis)
    app.det_model = insightface.model_zoo.retinaface.RetinaFace(session=detector)
    weights = os.path.join(insightface.utils.ensure_available("models", "buffalo_l"), "w600k_r50.onnx")
    recognition = insightface.model_zoo.arcface_onnx.ArcFaceONNX(weights, session=face)
    app.models = {"detection": app.det_model, "recognition": recognition}
    app.prepare(ctx_id=0, det_size=(FaceAnalyzer.DET_SIZES[0],) * 2)
    FaceAnalyzer._cache["buffalo_l"] = app


def prompt_encoder(encode):
    """
    The pipeline's `encode_prompt`, for one text or a list of texts. `encode` turns new texts into numbers;
    the answers are kept, because the text encoder takes a second per text and doesn't stay in memory.
    """
    known = {}

    def encode_prompt(prompt, device, copies, guided, negative_prompt=None, **_):
        prompt = [prompt] if isinstance(prompt, str) else list(prompt)
        negative = list(negative_prompt) if isinstance(negative_prompt, (list, tuple)) else [negative_prompt or ""] * len(prompt)
        new = [text for text in dict.fromkeys(prompt + negative) if text not in known]
        if new:
            known.update(zip(new, encode(new)))
        stack = lambda texts: torch.cat([known[text] for text in texts]).repeat_interleave(copies, dim=0)
        return stack(prompt), stack(negative) if guided else None

    return encode_prompt


def load_laptop_pipeline(width: int = WIDTH, height: int = HEIGHT):
    """The usual FK pipeline, with the converted networks in place of the original ones."""
    from diffusers import AutoencoderKL, AutoencoderTiny, UNet2DConditionModel
    from diffusers.configuration_utils import ConfigMixin, FrozenDict
    from diffusers.models.modeling_utils import ModelMixin

    from portrait_fk.vendor import load_pipeline

    folder, shapes = os.path.join(CONVERTED, f"{width}x{height}"), _shapes(width, height)
    if not all(os.path.exists(os.path.join(folder, f"{name}.xml")) for name in shapes):
        print("Converting the networks for this laptop, once ...", flush=True)
        # in a process of its own, so that the memory it needs is free again before the networks are loaded
        subprocess.run([sys.executable, "-c", f"from portrait_fk.laptop import convert; convert({width}, {height}, {folder!r})"], cwd=_ROOT, check=True)
    nets = {name: Net(name, folder, shapes[name]) for name in ("unet", "decoder", "preview", "clip")}
    _use_for_judging(nets["clip"], Net("detector", folder), Net("face", folder))

    class StandIn(ModelMixin, ConfigMixin):
        """Looks like an original network to the pipeline, but holds no weights."""

        def __init__(self, original, repo: str, subfolder: str, **methods):
            super().__init__()
            with torch.device("meta"):  # builds the original without weights, for its complete configuration
                self._internal_dict = FrozenDict(original.from_config(original.load_config(repo, subfolder=subfolder)).config)
            self.on_cpu = torch.nn.Parameter(torch.zeros(1))  # tells the pipeline its device and number type
            self.__dict__.update(methods)

    def denoise(sample, timestep, encoder_hidden_states, added_cond_kwargs=None, **_):
        n, t = len(sample), torch.tensor([int(timestep)])
        if len(encoder_hidden_states) != n:
            raise ValueError(f"{n} pictures but {len(encoder_hidden_states)} texts")
        faces = added_cond_kwargs["image_embeds"][0] if added_cond_kwargs else torch.zeros(n, 1, 1, 512)  # zeros: nobody in particular
        return (torch.cat([nets["unet"](sample[i:i + 1], t, encoder_hidden_states[i:i + 1], faces[i:i + 1]) for i in range(n)]),)

    unet = StandIn(UNet2DConditionModel, TINY, "unet", forward=denoise)
    vae = StandIn(AutoencoderKL, SD15, "vae", enable_slicing=lambda: None, decode=lambda latents, **_: (nets["decoder"].each(latents),))
    pipe = load_pipeline(SD15, dtype=torch.float32, device="cpu", unet=unet, vae=vae, text_encoder=None)

    def encode(texts):
        encoder = Net("text", folder, shapes["text"])
        return [encoder(pipe.tokenizer(text, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids) for text in texts]

    pipe.encode_prompt = prompt_encoder(encode)
    pipe.preview = nets["preview"].each  # used by the checks, see TracedFKD
    pipe.encode = lambda pictures: AutoencoderTiny.from_pretrained("madebyollin/taesd").encode(pictures).latents  # rarely needed, so not kept
    pipe.size = {"width": width, "height": height}
    return pipe


def wait_for_mains() -> None:
    """
    A long run would empty the battery within the hour, so it pauses while the laptop is unplugged.
    While plugged in, Windows is asked not to fall asleep until this program ends or pauses; the screen may turn off.
    """
    import psutil

    told = False
    while (battery := psutil.sensors_battery()) is not None and not battery.power_plugged:
        if not told:
            print("On battery. Waiting until the laptop is plugged in ...", flush=True)
            _stay_awake(False)
            told = True
        time.sleep(20)
    _stay_awake(True)


def _stay_awake(please: bool) -> None:
    if os.name == "nt":
        import ctypes

        until_changed, no_sleep = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(until_changed | (no_sleep if please else 0))
