"""FaceID adapter wiring on the tiny SD model, using random weights in the real checkpoint's format."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("peft")

from tests.test_integration import brightness, tiny_pipeline  # noqa: E402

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

    p = tiny_pipeline()
    return load_faceid_adapter(p, scale=1.0, state_dict=random_faceid_state_dict(p.unet))


def test_lora_weights_are_loaded_and_merged(pipe):
    """Merged into the UNet's own weights, they give the same answers without costing time at every step."""
    from peft.tuners.tuners_utils import BaseTunerLayer

    assert any("faceid" in k for k in pipe.unet.peft_config)
    layers = [m for m in pipe.unet.modules() if isinstance(m, BaseTunerLayer)]
    assert layers and all(m.merged for m in layers)

    noise, words = torch.randn(1, 4, 16, 16), torch.randn(1, 77, pipe.unet.config.cross_attention_dim)
    with torch.no_grad():
        ask = lambda: pipe.unet(noise, 500, encoder_hidden_states=words, added_cond_kwargs={"image_embeds": [embeds(1)[0][1:]]}, return_dict=False)[0]
        merged = ask()
        pipe.unfuse_lora(components=["unet"])
        apart = ask()
        for m in layers:
            m.enable_adapters(False)
        without = ask()
        for m in layers:
            m.enable_adapters(True)
        pipe.fuse_lora(components=["unet"])
    assert torch.allclose(merged, apart, atol=1e-4) and not torch.allclose(merged, without, atol=1e-2)


def test_face_embedding_conditions_every_particle(pipe):
    from portrait_fk.generate import SteerConfig, steer

    cfg = SteerConfig.for_steps(5, num_particles=3)
    run = lambda e: np.stack([np.asarray(i, float) for i in steer(
        pipe, "a photo", brightness, cfg, seed=0, negative_prompt=None, ip_adapter_image_embeds=e)[0]])
    a, again, b = run(embeds(1)), run(embeds(1)), run(embeds(2))
    assert np.array_equal(a, again)
    assert all(np.abs(a[i] - b[i]).max() > 0 for i in range(3))  # a different face changes all images


def test_a_few_words_about_the_person(tmp_path):
    from portrait_fk.faceid import about, who_is_who

    assert who_is_who(tmp_path) == {}
    (tmp_path / "anna.jpg").touch()
    (tmp_path / "people.json").write_text('{"anna": "a woman with short grey hair"}')
    people = who_is_who(tmp_path)
    assert about("a photo of a person in a jacket", people["anna"]) == "a photo of a woman with short grey hair in a jacket"
    assert about("a photo of a person", people.get("ben")) == "a photo of a person"
    with pytest.raises(ValueError, match="a woman with short grey hair"):  # the words must not get lost silently
        about("a photo of Anna", people["anna"])
    (tmp_path / "people.json").write_text('{"ana": "a woman"}')
    with pytest.raises(ValueError, match="ana"):
        who_is_who(tmp_path)
    with open("configs/prompts.json") as f:
        assert all("a person" in look["prompt"] for look in json.load(f))
