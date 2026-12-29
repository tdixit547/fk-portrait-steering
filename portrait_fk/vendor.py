"""
Glue to the official FK steering code (third_party/Fk-Diffusion-Steering).

We don't edit the vendored files. Instead we:
  1. put `text_to_image/fkd_diffusers` on sys.path (its modules use flat imports),
  2. register our own `rewards` module under that name *before* the pipeline is
     imported, so the vendored rewards.py (hpsv2 / clip / ImageReward imports)
     never loads and `get_reward_function` dispatches to portrait_fk.rewards,
  3. swap the pipeline's `FKD` symbol for `TracedFKD`.
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR_DIR = os.environ.get(
    "FKD_VENDOR_DIR",
    os.path.join(_ROOT, "third_party", "Fk-Diffusion-Steering", "text_to_image", "fkd_diffusers"),
)

_patched = False


def setup() -> None:
    """Make vendored modules importable. Safe to call repeatedly."""
    if not os.path.isdir(VENDOR_DIR):
        raise FileNotFoundError(
            f"Vendored FK steering code not found at {VENDOR_DIR}. Run scripts/setup_vendor.sh "
            "or set FKD_VENDOR_DIR."
        )
    if VENDOR_DIR not in sys.path:
        sys.path.insert(0, VENDOR_DIR)


def patch() -> None:
    """Route the vendored pipelines through our rewards and TracedFKD."""
    global _patched
    if _patched:
        return
    setup()

    from portrait_fk import rewards as our_rewards

    sys.modules["rewards"] = our_rewards  # shadows fkd_diffusers/rewards.py

    from portrait_fk.tracing import TracedFKD
    import fkd_pipeline_sd

    fkd_pipeline_sd.FKD = TracedFKD
    try:
        import fkd_pipeline_sdxl

        fkd_pipeline_sdxl.FKD = TracedFKD
    except ImportError:
        pass
    _patched = True


def load_pipeline(
    model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5", sdxl: bool = False, dtype=None, device=None,
    unet_id: str = None, **networks,
):
    """
    Load an FK-enabled diffusers pipeline with a DDIM scheduler (as in the paper).
    `unet_id` swaps in a distilled SD1.x UNet, e.g. "nota-ai/bk-sdm-tiny" for low-memory
    CPU runs. `networks` are ready-made replacements, e.g. unet=... (see portrait_fk/laptop.py).
    """
    from diffusers import DDIMScheduler

    from portrait_fk.device import default_device, default_dtype

    device = device or default_device()
    patch()
    if sdxl:
        from fkd_pipeline_sdxl import FKDStableDiffusionXL as cls
    else:
        from fkd_pipeline_sd import FKDStableDiffusion as cls

    extra = {} if sdxl else {"safety_checker": None, "requires_safety_checker": False}
    extra.update(networks)
    if unet_id:
        from diffusers import UNet2DConditionModel

        extra["unet"] = UNet2DConditionModel.from_pretrained(
            unet_id, subfolder="unet", variant="fp16", torch_dtype=dtype or default_dtype(device)
        )
    pipe = cls.from_pretrained(model_id, torch_dtype=dtype or default_dtype(device), **extra)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(leave=False)
    pipe.enable_vae_slicing()  # decode particles one at a time; cuts peak memory
    return pipe.to(device)
