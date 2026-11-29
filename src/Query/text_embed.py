from PIL import Image
import numpy as np
import torch
import sys
from pathlib import Path
from abc import ABC, abstractmethod

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config

sys.path.append(str(config["model_dir"]))

import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms

from T2VRTraining.Utils.modelloading import Clip4Clip

class TextEncoder(ABC):
    @property
    @abstractmethod
    def embedding_length(self):
        pass

    @abstractmethod
    def encode_query(self, query: str) -> np.ndarray:
        pass

class Clip4ClipTextEncoder(TextEncoder):
    def __init__(self, model_name="PE-Core-T16-384", checkpoint_path=config["scene_embedding"]["clip4clip"]["pretrained_vision_weights"], device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True)

        encoder = pe.CLIP.from_config(
            config["scene_embedding"]["PE"]["model_name"],
            pretrained=True,
            checkpoint_path=config["scene_embedding"]["PE"]["path_to_pretrained_encoder_weights"],
        )

        self.model = Clip4Clip(
            base_encoder_module=encoder,
            preprocess=transforms.get_image_transform(encoder.image_size),
            embedding_dim=encoder.visual.output_dim,
            tokenizer=transforms.get_text_tokenizer(encoder.context_length),
            image_dim=(encoder.image_size, encoder.image_size),
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])

        self.model.to(self.device)
        self.model.eval()

        self.tokenizer = self.model.tokenizer
        self._embedding_length = self.model.embedding_dim

    @property
    def embedding_length(self) -> int:
        return self._embedding_length

    def encode_query(self, query: str) -> np.ndarray:
        tokens = self.tokenizer([query]).to(self.device)

        with torch.inference_mode():
            features = self.model.encode_text(tokens)
            return features[0].float().cpu().numpy()

class PlaceHolderTextEncoder(TextEncoder):

    @property
    def embedding_length(self):
        return 1

    def encode_query(self, query: str) -> np.ndarray:
        """
        Calculates the embedding vector of a string.

        Input:
            - text, string.

        Output:
            - embedding vector of text.
        """
        ret = np.array([0], dtype=np.float32)
        if "human" in query.lower():
            ret[0] = 1
        return ret



def text_embed_init() -> TextEncoder:
    if config["scene_embedding"]["method"] == "clip4clip":
        model = Clip4ClipTextEncoder(config["scene_embedding"]["clip4clip"]["pretrained_model_name"])
        return model
    else:
        model = PlaceHolderTextEncoder() 
        return model
