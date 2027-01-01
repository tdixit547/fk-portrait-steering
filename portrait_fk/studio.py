"""
Make a portrait of one person: four at once, all in the best light of the four, and the best one is kept.

    python -m portrait_fk.studio me.jpg --look "golden hour"
    python -m portrait_fk.studio me.jpg --light-from sunset.jpg       # any picture as the second parent
    python -m portrait_fk.studio me.jpg --look "neon night" --laptop  # without an NVIDIA GPU
    python -m portrait_fk.studio me.jpg --likes yes/ --dislikes no/   # in your own taste

When the portraits are 60% finished, judges whose WHEN and WHERE were measured in the experiment say which
light is the best, and who should get it. The best portrait is chosen at the end, when every judge can see.
In the tests, this beat keeping the best of the same four (scripts/four_faces.py). Copying the colours of the
best lit one at the end did as well (scripts/colours_afterwards.py).

With --light-from, all four get the light of that picture instead. --likes and --dislikes are two folders
with about 8 pictures each, best in pairs with the same names: this one I like, this one I don't. Your taste
then counts as much as likeness. Saves the best of 4 portraits, the other 3 and their family tree in
runs/studio. All pictures stay on this computer. Only use photos of people who agreed to it.
"""

from __future__ import annotations

import argparse
import json
import os

from portrait_fk.eval.experiment import with_taste
from portrait_fk.generate import SteerConfig, steer
from portrait_fk.parts import PartTable
from portrait_fk.rewards.personal import SAME_EYES
from portrait_fk.trust import TrustTable

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEUTRAL = "a head and shoulders portrait photo of a person looking at the camera, 85mm lens"


def latents_of(picture, pipe):
    """Any picture, cut to the shape of the portraits, the way the image model sees it."""
    import torch
    from PIL import ImageOps

    size = getattr(pipe, "size", None) or dict.fromkeys(("width", "height"), pipe.unet.config.sample_size * pipe.vae_scale_factor)
    pixels = pipe.image_processor.preprocess(ImageOps.fit(picture, (size["width"], size["height"])))
    encode = getattr(pipe, "encode", None) or (lambda x: pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor)
    with torch.no_grad():
        return encode(pixels.to(pipe.device, pipe.unet.dtype))[0]


def personal_taste(args, known: dict):
    """The judges of the user's own taste, and the reward weights with them."""
    from portrait_fk import rewards
    from portrait_fk.rewards.personal import TasteDirection, UserHistory, light_in_words

    history = UserHistory.from_folders(args.likes, args.dislikes)
    print(f"Your taste in light, from {len(history.liked)} pairs: {', '.join(light_in_words(history)) or 'nothing that the pairs agree on'}")
    return TasteDirection(history, rewards.get(known["quality"])).judges(), with_taste(known["weights"], known["trust"]["scale"], known["taste_spread"])


def main(argv=None) -> str:
    with open(os.path.join(_ROOT, "configs", "prompts.json")) as f:
        looks = {look["name"]: look for look in json.load(f)}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", help="one clear face")
    ap.add_argument("--look", choices=looks, help="default: golden hour, or a neutral scene with --light-from")
    ap.add_argument("--light-from", help="any picture: the portrait gets its light, instead of the look's own light")
    ap.add_argument("--person", help='who it is in a few words, e.g. "a woman with short grey hair": the photo passes on the face, but hardly the hair or the age')
    ap.add_argument("--prompt", help="your own scene, instead of the look's")
    ap.add_argument("--likes", help="folder with pictures you like: your own taste gets a vote")
    ap.add_argument("--dislikes", help="folder with as many pictures you don't like")
    ap.add_argument("--laptop", action="store_true", help="the smaller model on an Intel graphics chip")
    ap.add_argument("--calibration", help="calibration.json of your own experiment with the same model; default: what ours measured (configs/)")
    ap.add_argument("--seed", type=int, default=0, help="another number gives other portraits")
    ap.add_argument("--out", help="folder for the results")
    args = ap.parse_args(argv)
    if not (args.look or args.light_from):
        args.look = "golden hour"
    if bool(args.likes) != bool(args.dislikes):
        ap.error("--likes and --dislikes belong together: a taste is the difference between the two")
    known = {}
    for file in (os.path.join(_ROOT, "configs", f"calibration_{'laptop' if args.laptop else 'gpu'}.json"), args.calibration):
        if file:
            with open(file) as f:
                known.update(json.load(f))

    from PIL import Image, ImageOps

    from portrait_fk.faceid import about, faceid_embeds, load_faceid_adapter
    from portrait_fk.rewards.composite import build_portrait_reward

    # phones store some photos lying on their side, with a note about which way is up
    picture = lambda path: ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    face, light = picture(args.photo), picture(args.light_from) if args.light_from else looks[args.look]["light"]
    if args.laptop:
        from portrait_fk.laptop import load_laptop_pipeline

        pipe = load_laptop_pipeline()
    else:
        from portrait_fk.vendor import load_pipeline

        pipe = load_faceid_adapter(load_pipeline())

    stem = lambda path: os.path.splitext(os.path.basename(path))[0]
    out = args.out or os.path.join("runs", "studio", f"{stem(args.photo)}_{(args.look or stem(args.light_from)).replace(' ', '_')}_{args.seed}")
    prompt = about(args.prompt or (looks[args.look]["prompt"] if args.look else NEUTRAL), args.person)
    taste, weights = personal_taste(args, known) if args.likes else (None, known["weights"])
    reward = build_portrait_reward(reference_face=face, light=light, quality=known["quality"], include_personal=taste, weights={**weights, "diversity": 0})
    cfg = SteerConfig.for_steps(known["time_steps"], num_particles=4, **getattr(pipe, "size", {})).keep_faces()
    trust, parts = TrustTable.from_dict(known["trust"]), PartTable(**known["parts"])
    if taste:
        trust, parts = trust.also_for(SAME_EYES), parts.also_for(SAME_EYES)
    images, tracer = steer(pipe, prompt, reward, cfg, seed=args.seed, trust=trust, parts=parts, given_light=latents_of(light, pipe) if args.light_from else None,
                           ip_adapter_image_embeds=faceid_embeds(face, pipe), out_dir=out)
    scores = [final["scores"] for final in tracer.meta["final"]]
    best = max(range(len(images)), key=lambda i: scores[i]["reward"])
    images[best].save(os.path.join(out, "best.png"))
    print(f"{out}/best.png: likeness {scores[best]['reward/identity']:.2f} (1 = the same photo), "
          f"light {scores[best]['reward/lighting']:.2f} (0 = on target)")
    place = os.path.abspath(out)
    print("Family tree: " + (f"python -m http.server, then open http://localhost:8000/viewer/?run=..{place[len(_ROOT):].replace(os.sep, '/')}"
                             if place.startswith(_ROOT + os.sep) else f"open viewer/index.html and choose the folder {place}"))
    return out


if __name__ == "__main__":
    main()
