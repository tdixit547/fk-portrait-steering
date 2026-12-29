"""
IP-Adapter-FaceID conditioning for SD1.5.

FK steering can only *select* among particles; it can't conjure a specific
identity that no particle resembles. Conditioning the base model on the
reference face makes every particle a plausible match, and the identity reward
then picks/refines among them.
"""

from __future__ import annotations

import torch

from portrait_fk.rewards.identity import FaceAnalyzer


def load_faceid_adapter(pipe, scale: float = 0.6, state_dict=None):
    """Load IP-Adapter-FaceID (or a `state_dict` in the same format, for tests) into the pipeline."""
    from diffusers.utils import USE_PEFT_BACKEND

    if not USE_PEFT_BACKEND:  # diffusers only logs a warning and drops two thirds of the adapter
        raise ImportError("IP-Adapter-FaceID includes LoRA weights that need peft: pip install 'peft>=0.13,<0.15'")
    pipe.load_ip_adapter(
        state_dict or "h94/IP-Adapter-FaceID",
        subfolder=None,
        weight_name="ip-adapter-faceid_sd15.bin",
        image_encoder_folder=None,
    )
    pipe.set_ip_adapter_scale(scale)
    pipe.fuse_lora(components=["unet"])  # the same answers with less work per step
    return pipe


def faceid_embeds(reference_image, pipe=None, model_name: str = "buffalo_l"):
    """Returns the `ip_adapter_image_embeds` list the pipeline expects (neg/pos stacked for CFG)."""
    from portrait_fk.device import default_device, default_dtype

    device = pipe.device if pipe is not None else default_device()
    dtype = pipe.unet.dtype if pipe is not None else default_dtype(str(device))
    emb = FaceAnalyzer(model_name).embed(reference_image)
    if emb is None:
        raise ValueError("No face detected in the reference image.")
    # shape follows the diffusers IP-Adapter-FaceID docs: (2 [neg, pos], 1, 1, 512)
    pos = torch.from_numpy(emb).reshape(1, 1, 1, -1)
    neg = torch.zeros_like(pos)
    return [torch.cat([neg, pos]).to(device=device, dtype=dtype)]
