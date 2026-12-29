"""ArcFace identity similarity via insightface."""

from __future__ import annotations

import sys
import types
from typing import List, Optional

import numpy as np


def import_insightface():
    """
    insightface without its 3D mask tool, which nothing here uses. That tool needs a dozen more
    packages and a C++ compiler, and doubles the time and memory for loading the library.
    """
    sys.modules.setdefault("insightface.app.mask_renderer", types.ModuleType("insightface.app.mask_renderer"))
    import insightface.model_zoo.arcface_onnx
    import insightface.model_zoo.retinaface

    return insightface


class FaceAnalyzer:
    """
    Thin wrapper over insightface FaceAnalysis; shared by the reward and IP-Adapter-FaceID.

    insightface's usual detector input of 640 pixels misses faces that fill the picture: of 60
    close-ups it found none, so they would silently score "no likeness". 320 suits portraits.
    The other sizes are tried only if that finds nothing: 256 for very large faces, 640 for small ones.
    """

    DET_SIZES = (320, 256, 640)
    _cache = {}

    def __init__(self, model_name: str = "buffalo_l"):
        if model_name not in FaceAnalyzer._cache:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            app = import_insightface().app.FaceAnalysis(name=model_name, allowed_modules=["detection", "recognition"], providers=providers)
            app.prepare(ctx_id=0, det_size=(self.DET_SIZES[0],) * 2)
            FaceAnalyzer._cache[model_name] = app
        self.app = FaceAnalyzer._cache[model_name]

    def faces(self, pil_image) -> list:
        """insightface's Face objects (bbox, kps, normed_embedding, ...), largest first."""
        bgr = np.asarray(pil_image.convert("RGB"))[:, :, ::-1]
        for size in self.DET_SIZES:
            self.app.det_model.input_size = (size, size)
            found = self.app.get(bgr)
            if found:
                return sorted(found, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        return []

    def embed(self, pil_image) -> Optional[np.ndarray]:
        """L2-normalised 512-d embedding of the largest face, or None if no face is found."""
        found = self.faces(pil_image)
        return found[0].normed_embedding.astype(np.float32) if found else None


class FaceNetAnalyzer:
    """
    MTCNN + InceptionResnetV1 (VGGFace2). Different architecture, training set and
    detector from insightface's ArcFace, so it is used to *evaluate* identity, never to steer.
    Install with `pip install --no-deps facenet-pytorch` (its torch pin is outdated).
    """

    _models = None

    def __init__(self):
        if FaceNetAnalyzer._models is None:
            import torch
            from facenet_pytorch import MTCNN, InceptionResnetV1

            # The package's own weights predate torch's zip format, which torch>=2.6 refuses
            # to load by default. Relax that only while loading these files.
            original = torch.load
            torch.load = lambda *a, **k: original(*a, **{**k, "weights_only": False})
            try:
                FaceNetAnalyzer._models = (
                    MTCNN(image_size=160, device="cpu"),
                    InceptionResnetV1(pretrained="vggface2").eval(),
                )
            finally:
                torch.load = original
        self.mtcnn, self.net = FaceNetAnalyzer._models

    def embed(self, pil_image) -> Optional[np.ndarray]:
        import torch

        face = self.mtcnn(pil_image.convert("RGB"))
        if face is None:
            return None
        with torch.no_grad():
            e = self.net(face.unsqueeze(0))[0].numpy()  # already L2-normalised
        return e.astype(np.float32)


class IdentityReward:
    """
    Cosine similarity between each image's face and a reference face.

    Early in denoising the x0 prediction is a blur with no detectable face; those
    particles get `no_face_score` instead of crashing or getting -inf. Pick it so
    "no face yet" sits below a typical match but doesn't wipe a particle out
    (with lambda~10, a 0.0 vs 0.4 gap is already a ~55x weight ratio).
    """

    def __init__(self, reference_image, model_name: str = "buffalo_l", no_face_score: float = 0.0):
        self.analyzer = FaceNetAnalyzer() if model_name == "facenet" else FaceAnalyzer(model_name)
        ref = self.analyzer.embed(reference_image)
        if ref is None:
            raise ValueError("No face detected in the reference image.")
        self.ref = ref
        self.no_face_score = no_face_score
        self.last_face_found: List[bool] = []

    def __call__(self, images, prompts=None) -> List[float]:
        scores, found = [], []
        for im in images:
            e = self.analyzer.embed(im)
            found.append(e is not None)
            scores.append(self.no_face_score if e is None else float(np.dot(e, self.ref)))
        self.last_face_found = found
        return scores
