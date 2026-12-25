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


def load_faceid_adapter(pipe, scale: float = 0.6):
    pipe.load_ip_adapter(
        "h94/IP-Adapter-FaceID",
        subfolder=None,
        weight_name="ip-adapter-faceid_sd15.bin",
        image_encoder_folder=None,
    )
    pipe.set_ip_adapter_scale(scale)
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
