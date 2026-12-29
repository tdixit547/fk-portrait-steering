"""
How early can the real judges be believed? A CPU check that needs no diffusion model.

Early previews are imitated with the best linear denoiser at SD1.5's noise level for each of
50 DDIM steps, applied at 64x64 (the size of SD's latent grid).

  lighting  one public-domain portrait relit in 40 known ways: light meter vs CLIP text judge
  likeness  20 people from the Olivetti faces, 8 photos each: ArcFace similarity to a 9th photo

    python scripts/check_judges.py lighting    # about 1 minute on a laptop
    python scripts/check_judges.py likeness    # about 2 minutes

The GPU experiment measures the real curves. This only tests the premise cheaply.
"""

import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from portrait_fk.trust import centred, within_run_corr  # noqa: E402

rng = np.random.default_rng(0)
ABAR = np.cumprod(1 - np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2)


def preview(z, spectrum, step):
    """What an ideal linear denoiser shows at this step. z: (..., 64, 64) images with unit variance."""
    a = ABAR[981 - 20 * step]
    noisy = np.sqrt(a) * z + np.sqrt(1 - a) * rng.normal(size=z.shape)
    return np.fft.ifft2(np.sqrt(a) * spectrum / (a * spectrum + 1 - a) * np.fft.fft2(noisy)).real


def pil(images):
    return [Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).convert("RGB") for a in images]


def lighting():
    from skimage import data

    from portrait_fk.rewards.lighting import LightMeter, read_light
    from portrait_fk.rewards.vibe import ClipEncoder

    photo = data.astronaut()[:320, 60:380] / 255.0  # NASA portrait, head and shoulders
    bright, warm, side, gamma = rng.uniform(-1, 1, (4, 40))
    ramp = np.linspace(-1, 1, 320)[None, :, None]
    relit = np.stack([
        np.clip(photo ** (1 + 0.5 * g) * np.array([1 + 0.3 * w, 1, 1 - 0.3 * w]) * np.exp(0.6 * b) * (1 + 0.6 * s * ramp), 0, 1)
        for b, w, s, g in zip(bright, warm, side, gamma)
    ])
    full = pil(relit)
    small = np.stack([np.asarray(im.resize((64, 64), Image.LANCZOS)) / 255.0 for im in full]).transpose(0, 3, 1, 2)
    mean, sd = small.mean(0), 0.25
    f = np.fft.fftfreq(64)
    spectrum = 1 / (f[:, None] ** 2 + f[None] ** 2 + 64.0 ** -2)  # natural images: power falls as 1/f^2
    spectrum *= 64 ** 2 / spectrum.sum()

    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    readings = [read_light(im) for im in full]
    print(f"light meter vs known setting: brightness {corr([r['brightness'] for r in readings], bright):.2f}, "
          f"warmth {corr([r['warmth'] for r in readings], warm):.2f}")

    with open(os.path.join(ROOT, "configs", "prompts.json")) as fh:
        looks = [p for p in json.load(fh) if "neon" not in p["prompt"]]  # neon needs colours this test doesn't vary
    encoder = ClipEncoder("openai/clip-vit-base-patch16")
    texts = encoder.texts([p["vibe"] for p in looks] + ["a portrait photo"])

    def clip(images):
        """The CLIP text judge: closer to the description than to 'a portrait photo'. One row per look."""
        sims = (encoder.images(images) @ texts.T).numpy()
        return (sims[:, :-1] - sims[:, -1:]).T

    meter = lambda images: np.array([LightMeter(p["light"])(images) for p in looks])
    known = [warm, -bright, bright]
    nudged = pil(relit + rng.normal(size=relit.shape) * 0.02)
    final = {"meter": meter(full), "clip": clip(full)}
    again = {"meter": meter(nudged), "clip": clip(nudged)}
    for i, (p, k) in enumerate(zip(looks, known)):
        print(f"{p['vibe'][:34]:36s} CLIP vs known lighting {corr(final['clip'][i], k):+.2f}; same picture with invisible noise: "
              f"meter {corr(final['meter'][i], again['meter'][i]):.2f}, CLIP {corr(final['clip'][i], again['clip'][i]):.2f}")
    print("early vs final score   step: light meter | CLIP, one value per look")
    for step in (5, 10, 15, 25, 35):
        images = pil((preview((small - mean) / sd, spectrum, step) * sd + mean).transpose(0, 2, 3, 1))
        early = {"meter": meter(images), "clip": clip(images)}
        cells = [" ".join(f"{corr(e, f):+.2f}" for e, f in zip(early[j], final[j])) for j in ("meter", "clip")]
        print(f"  {step:2d}: {cells[0]} | {cells[1]}", flush=True)


def likeness():
    import cv2
    from sklearn.datasets import fetch_olivetti_faces

    from portrait_fk.rewards.identity import FaceAnalyzer, import_insightface

    face_align = import_insightface().utils.face_align

    photos = fetch_olivetti_faces().images.reshape(40, 10, 64, 64)[:20, :9]
    mean, sd = photos.mean((0, 1)), photos.std()
    spectrum = (np.abs(np.fft.fft2((photos - mean) / sd)) ** 2).mean((0, 1)) / 64 ** 2
    analyzer = FaceAnalyzer("buffalo_l")

    def enlarge(im):  # bigger, with a border, so that the detector finds the face
        im = cv2.resize((np.clip(im, 0, 1) * 255).astype(np.uint8), (224, 224), interpolation=cv2.INTER_CUBIC)
        return Image.fromarray(cv2.copyMakeBorder(im, 48, 48, 48, 48, cv2.BORDER_REPLICATE)).convert("RGB")

    clean = [[(analyzer.faces(enlarge(im)) or [None])[0] for im in person] for person in photos]
    people = [i for i, faces in enumerate(clean) if all(faces)]
    reference = {i: clean[i][0].normed_embedding for i in people}
    final = [np.array([f.normed_embedding @ reference[i] for f in clean[i][1:]]) for i in people]
    print(f"early vs final ArcFace score, among 8 photos of the same person, {len(people)} people")
    for step in (10, 20, 30, 40):
        blurry = preview((photos[:, 1:] - mean) / sd, spectrum, step) * sd + mean
        early = []
        for i in people:
            # The face position comes from the clean photo, so this measures recognition only, not detection.
            crops = [face_align.norm_crop(np.asarray(enlarge(im)), landmark=f.kps) for im, f in zip(blurry[i], clean[i][1:])]
            e = analyzer.app.models["recognition"].get_feat(crops)
            early.append(e @ reference[i] / np.linalg.norm(e, axis=1))
        x, y = centred(early), centred(final)
        print(f"  step {step}: correlation {within_run_corr(early, final):.2f}, slope {(x * y).sum() / (x * x).sum():.2f}", flush=True)


if __name__ == "__main__":
    {"lighting": lighting, "likeness": likeness}[sys.argv[1]]()
