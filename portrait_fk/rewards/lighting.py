"""
A light meter: lighting and colour read directly from the pixels.

This replaced a CLIP text judge ("warm golden-hour backlight ..."), which turned out not to
measure lighting. On one portrait relit in 40 known ways, CLIP ViT-B/16 agreed with the true
warmth at 0.52 and with the true darkness at -0.11, and changed its mind under invisible noise
(scripts/check_judges.py). Large-scale brightness and colour also survive blur, so this judge
can be believed early.
"""

from __future__ import annotations

from typing import Dict, List, Union

import numpy as np

# What each reading means, and how big a difference counts as "one unit" (CIELAB units).
UNITS = {
    "brightness": 15.0,  # mean lightness, 0 black to 100 white
    "contrast": 8.0,     # spread of lightness across the picture
    "warmth": 10.0,      # mean of b*: positive yellow, negative blue
    "tint": 10.0,        # mean of a*: positive magenta, negative green
    "colour": 12.0,      # mean colourfulness (chroma)
}


def read_light(image, size: int = 128) -> Dict[str, float]:
    from skimage.color import rgb2lab

    lab = rgb2lab(np.asarray(image.convert("RGB").resize((size, size))) / 255.0)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return {"brightness": float(L.mean()), "contrast": float(L.std()), "warmth": float(b.mean()),
            "tint": float(a.mean()), "colour": float(np.hypot(a, b).mean())}


class LightMeter:
    """
    Closeness to a lighting target: 0 = spot on, -1 = one unit off on average.

    The target is either readings to aim for, e.g. {"brightness": 25, "contrast": 25} for a
    low-key look, or a photo whose light should be matched.
    """

    def __init__(self, target: Union[Dict[str, float], "object"]):
        self.target = dict(target) if isinstance(target, dict) else read_light(target)
        unknown = set(self.target) - set(UNITS)
        if unknown or not self.target:
            raise ValueError(f"lighting target needs some of {list(UNITS)}, got {sorted(self.target)}")

    def __call__(self, images, prompts=None) -> List[float]:
        readings = [read_light(im) for im in images]
        return [-float(np.mean([abs(r[k] - t) / UNITS[k] for k, t in self.target.items()])) for r in readings]
