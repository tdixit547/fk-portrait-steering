"""FaceID adapter wiring on the tiny SD model, using random weights in the real checkpoint's format."""

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("peft")

from tests.test_integration import TINY_SD, brightness  # noqa: E402

RANK, TOKENS = 4, 4


def random_faceid_state_dict(unet, seed=0):
    """Same keys as ip-adapter-faceid_sd15.bin: LoRA on every attention, IP keys/values on cross-attention."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: 0.3 * torch.randn(*shape, generator=g)
    dim = unet.config.cross_attention_dim
    image_proj = {
        "proj.0.weight": r(1024, 512), "proj.0.bias": r(1024),
        "proj.2.weight": r(dim * TOKENS, 1024), "proj.2.bias": r(dim * TOKENS),
        "norm.weight": torch.ones(dim), "norm.bias": torch.zeros(dim),
    }
    ip = {}
    for i, name in enumerate(unet.attn_processors):
        attn = unet.get_submodule(name.removesuffix(".processor"))
        for part, layer in (("to_q", attn.to_q), ("to_k", attn.to_k), ("to_v", attn.to_v), ("to_out", attn.to_out[0])):
            ip[f"{i}.{part}_lora.down.weight"] = r(RANK, layer.in_features)
            ip[f"{i}.{part}_lora.up.weight"] = r(layer.out_features, RANK)
        if "attn2" in name:
            ip[f"{i}.to_k_ip.weight"] = r(attn.to_k.out_features, dim)
            ip[f"{i}.to_v_ip.weight"] = r(attn.to_v.out_features, dim)
    return {"image_proj": image_proj, "ip_adapter": ip}


def embeds(seed):
    e = torch.nn.functional.normalize(torch.randn(1, 1, 1, 512, generator=torch.Generator().manual_seed(seed)), dim=-1)
    return [torch.cat([torch.zeros_like(e), e])]  # layout produced by faceid_embeds


@pytest.fixture(scope="module")
def pipe():
    from portrait_fk.faceid import load_faceid_adapter
    from portrait_fk.vendor import load_pipeline

    try:
        p = load_pipeline(TINY_SD, device="cpu")
    except OSError as e:
        pytest.skip(str(e))
    return load_faceid_adapter(p, scale=1.0, state_dict=random_faceid_state_dict(p.unet))


def test_lora_weights_are_loaded(pipe):
    assert any("faceid" in k for k in pipe.unet.peft_config)


def test_face_embedding_conditions_every_particle(pipe):
    from portrait_fk.generate import SteerConfig, steer

    cfg = SteerConfig.for_steps(5, num_particles=3)
    run = lambda e: np.stack([np.asarray(i, float) for i in steer(
        pipe, "a photo", brightness, cfg, seed=0, negative_prompt=None, ip_adapter_image_embeds=e)[0]])
    a, again, b = run(embeds(1)), run(embeds(1)), run(embeds(2))
    assert np.array_equal(a, again)
    assert all(np.abs(a[i] - b[i]).max() > 0 for i in range(3))  # a different face changes all images
