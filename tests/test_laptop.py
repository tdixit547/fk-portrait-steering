"""The laptop version: fitting the FaceID adapter to the smaller model, converted networks, pausing on battery."""

import types

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("peft")

from portrait_fk import laptop  # noqa: E402
from tests.test_faceid import embeds, random_faceid_state_dict  # noqa: E402
from tests.test_integration import tiny_pipeline  # noqa: E402


def unet(levels, blocks, middle):
    """A UNet with the block structure of SD1.5 or BK-SDM-Tiny, but very narrow."""
    from diffusers import UNet2DConditionModel

    cross = 3
    down = ["CrossAttnDownBlock2D"] * cross + ["DownBlock2D"] * (levels - cross)
    up = ["UpBlock2D"] * (levels - cross) + ["CrossAttnUpBlock2D"] * cross
    return UNet2DConditionModel(
        sample_size=16, block_out_channels=(8, 16, 24, 24)[:levels], layers_per_block=blocks, down_block_types=down, up_block_types=up,
        mid_block_type="UNetMidBlock2DCrossAttn" if middle else None, cross_attention_dim=32, attention_head_dim=4, norm_num_groups=4,
    )


def test_every_layer_gets_the_adapter_weights_of_its_original():
    from portrait_fk.faceid import load_faceid_adapter

    big, small = unet(4, 2, True), unet(3, 1, False)
    layers, big_layers = list(small.attn_processors), list(big.attn_processors)
    adapter = random_faceid_state_dict(big)
    fitted = laptop.fit_adapter(adapter, layers, big_layers)["ip_adapter"]
    assert len(layers) == 18 and len(big_layers) == 32  # as in BK-SDM-Tiny and SD1.5
    for i, name in enumerate(layers):
        old = big_layers.index(laptop.original_layer(name))
        parts = {k.split(".", 1)[1] for k in adapter["ip_adapter"] if k.startswith(f"{old}.")}
        assert parts and all(fitted[f"{i}.{part}"] is adapter["ip_adapter"][f"{old}.{part}"] for part in parts)
        # the original does the same job: same width, same kind of attention
        new_layer, old_layer = (net.get_submodule(n.removesuffix(".processor")) for net, n in ((small, name), (big, big_layers[old])))
        assert new_layer.to_q.weight.shape == old_layer.to_q.weight.shape and new_layer.to_k.weight.shape == old_layer.to_k.weight.shape

    pipe = tiny_pipeline()
    pipe.unet = small
    load_faceid_adapter(pipe, state_dict={"image_proj": adapter["image_proj"], "ip_adapter": fitted})
    ask = lambda face: small(torch.ones(2, 4, 16, 16), 500, encoder_hidden_states=torch.ones(2, 77, 32),
                             added_cond_kwargs={"image_embeds": face}, return_dict=False)[0]
    with torch.no_grad():
        assert (ask(embeds(1)) - ask(embeds(2)))[1].abs().max() > 1e-4  # the face matters


def test_a_converted_network_gives_the_same_answers(tmp_path):
    ov = pytest.importorskip("openvino")
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(8, 2, 3, padding=1)).eval()
    x = torch.randn(1, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ov.save_model(ov.convert_model(torch.export.export(net, (x,))), str(tmp_path / "net.xml"))
        want = net(torch.cat([x, 2 * x]))
    converted = laptop.Net("net", str(tmp_path), [(1, 3, 16, 16)])
    assert torch.allclose(converted.each(torch.cat([x, 2 * x])), want, atol=0.02)


def test_a_prompt_may_be_one_text_or_a_list():
    asked = []
    encode = laptop.prompt_encoder(lambda texts: asked.append(texts) or [torch.full((1, 77, 768), float(len(text))) for text in texts])
    good, bad = encode("a portrait", "cpu", 1, True, "blurry")
    assert good.shape == (1, 77, 768) and good[0, 0, 0] == 10 and bad.shape == (1, 77, 768) and bad[0, 0, 0] == 6
    good, bad = encode(["a portrait", "a cat"], "cpu", 2, True)
    assert good[:, 0, 0].tolist() == [10, 10, 5, 5] and bad[:, 0, 0].tolist() == [0, 0, 0, 0]
    assert asked == [["a portrait", "blurry"], ["a cat", ""]]  # every text is encoded once
    assert encode("a portrait", "cpu", 1, False)[1] is None


def test_it_waits_while_unplugged(monkeypatch, capsys):
    import psutil

    states = iter([False, False, True])
    monkeypatch.setattr(psutil, "sensors_battery", lambda: types.SimpleNamespace(power_plugged=next(states)), raising=False)
    naps, awake = [], []
    monkeypatch.setattr(laptop.time, "sleep", naps.append)
    monkeypatch.setattr(laptop, "_stay_awake", awake.append)
    laptop.wait_for_mains()
    assert len(naps) == 2 and capsys.readouterr().out.count("On battery") == 1
    assert awake == [False, True]  # may sleep while it waits, not while it works
    monkeypatch.setattr(psutil, "sensors_battery", lambda: None)  # a desktop computer
    laptop.wait_for_mains()
    assert len(naps) == 2
