from dataclasses import dataclass
from abc import ABC
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import warnings
import logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config

warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

logger = logging.getLogger(__name__)


@dataclass
class Face:
    """One detected face: box (x1, y1, x2, y2), detection score and a normalised embedding."""

    bbox: tuple[float, float, float, float]
    det_score: float
    embedding: np.ndarray


class FaceEncoder(ABC):
    pass


class InsightFaceEncoder(FaceEncoder):
    def __init__(self, model_name, model_dir, det_size, gpu):
        """
        Loads InsightFace (detector + ArcFace embedder)

        Input:
            - model_name, "buffalo_l" (accurate) or "buffalo_s" (cheap (not setup on Nikola yet)).
            - model_dir, folder with the models
            - det_size, detection resizes frames to (det_size, det_size).
            - gpu, GPU index, -1 for CPU.
        """
        # Imported here and not at the top, so the placeholder works without InsightFace installed.
        from insightface.app import FaceAnalysis

        model_path = Path(model_dir) / "models" / model_name
        assert model_path.is_dir(), f"Face model not found: {model_path}"

        self.app = FaceAnalysis(name=model_name, root=str(model_dir), allowed_modules=["detection", "recognition"])
        self.app.prepare(ctx_id=gpu, det_size=(det_size, det_size))

    @property
    def embedding_length(self):
        return 512 # Arcface

    def detect_and_embed(self, frame: Image.Image) -> list[Face]:
        """
        Detects all faces in a frame and embeds them.

        Input:
            - frame, RGB PIL image at full resolution, faces are cropped from it.

        Output:
            - list of Face, possibly empty.
        """
        assert frame.mode == "RGB", f"Expected RGB frame but got {frame.mode}"

        # InsightFace wants BGR (blue green red order)
        frame_bgr = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)

        faces = []
        for detected in self.app.get(frame_bgr):
            assert detected.normed_embedding.shape == (self.embedding_length,), "Wrong embedding length"
            x1, y1, x2, y2 = detected.bbox
            faces.append(Face(
                bbox=(float(x1), float(y1), float(x2), float(y2)),
                det_score=float(detected.det_score),
                embedding=np.asarray(detected.normed_embedding, dtype=np.float32),
            ))

        return faces


class PlaceHolderFaceEncoder(FaceEncoder):
    @property
    def embedding_length(self):
        return 512

    def detect_and_embed(self, frame: Image.Image) -> list[Face]:
        """Finds no faces, for running the pipeline without InsightFace (as a test)."""
        return []


def embed_faces_init() -> FaceEncoder:
    if config["face"]["method"] == "insightface":
        settings = config["face"]["insightface"]
        model = InsightFaceEncoder(settings["model_name"], settings["model_dir"], settings["det_size"], settings["gpu"])
        return model
    else:
        logger.warning("Using placeholder face encoder. No face detector will run")
        model = PlaceHolderFaceEncoder()
        return model
