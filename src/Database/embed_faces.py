from dataclasses import dataclass
from abc import ABC
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import warnings

sys.path.append(str(Path(__file__).resolve().parents[1]))

warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")
from config import config


@dataclass
class Face:
    """One detected face in one frame.

    - bbox: (x1, y1, x2, y2) in pixels based on the frame that was passed in.
    - det_score: detector confidence in [0, 1] TODO: add a threshold for what to keep.
    - embedding: (embedding_length,) float32, L2-normalised (length 1), so cosine similarity is just a dot product.
    """

    bbox: tuple[float, float, float, float]
    det_score: float
    embedding: np.ndarray


class FaceEncoder(ABC):
    """Base class for the face models, every model has embedding_length and detect_and_embed(frame)."""


class InsightFaceEncoder(FaceEncoder):
    def __init__(self, model_name, model_dir, det_size, gpu):
        """
        Loads InsightFace (detector + ArcFace embedder)

        Input:
            - model_name, "buffalo_l" (accurate) or "buffalo_s" (cheap).
            - model_dir, folder with the models
            - det_size, detection uses rezises frames (det_size, det_size).
            - gpu, GPU index, -1 for CPU.
        """
        # Imported here and not at the top, so the placeholder works without InsightFace installed.
        from insightface.app import FaceAnalysis

        # Only load what we use: InsightFace also has age/gender and landmark models.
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
        # InsightFace expects a BGR numpy array (OpenCV order), same conversion as in SBD.py.
        frame_bgr = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)

        faces = []
        for detected in self.app.get(frame_bgr):
            # InsightFace gives numpy types, convert them to plain floats so they can be saved as json.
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
        """
        Test with correct input and output that finds no faces. 
        Basically just a test that runs the pipeline without InsightFace installed.
        """
        return []


def embed_faces_init() -> FaceEncoder:
    if config["face"]["method"] == "insightface":
        settings = config["face"]["insightface"]
        model = InsightFaceEncoder(settings["model_name"], settings["model_dir"], settings["det_size"], settings["gpu"])
        return model
    else:
        model = PlaceHolderFaceEncoder()
        return model
