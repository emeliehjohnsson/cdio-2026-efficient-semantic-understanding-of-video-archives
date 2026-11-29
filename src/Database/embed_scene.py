from PIL import Image
import numpy as np
import torch
import sys
from pathlib import Path
from abc import ABC, abstractmethod

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config

sys.path.append(str(config["model_dir"]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms

from T2VRTraining.Utils.modelloading import Clip4Clip

class VideoEncoder(ABC):
    @property
    @abstractmethod
    def embedding_length(self):
        pass

    @abstractmethod
    def encode_video(self, boundaries: list[tuple[int, int]], video: list[Image.Image]) -> list[np.ndarray]:
        pass

class Clip4ClipVideoEncoder(VideoEncoder):
    def __init__(self, model_name="PE-Core-T16-384", checkpoint_path=config["scene_embedding"]["clip4clip"]["pretrained_vision_weights"], device=None):
        assert Path(checkpoint_path).is_file(), f"Checkpoint not found: {checkpoint_path}"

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
        self.preprocess = self.model.preprocess 
        self._embedding_length = self.model.embedding_dim
        assert self._embedding_length > 0, "Non-positive embedding dimension"
    
    @property
    def embedding_length(self):
        return self._embedding_length

    def encode_video(self, boundaries: list[tuple[int, int]], video: list[Image.Image],) -> list[np.ndarray]:
        fps = float(config["dataset_fps"])
        assert fps > 0, f"dataset_fps must be positive, got {fps}"
        assert len(video) > 0, "encode_video received an empty frame list"

        embeddings = []

        # no grad
        with torch.inference_mode():
            for start, stop in boundaries:
                assert 0 <= start < stop <= len(video), (f"Boundary ({start}, {stop}) is invalid for {len(video)} frames")

                #sample at 1 fps
                indices = np.unique(np.floor(np.arange(start, stop, fps)).astype(np.int64))
                assert len(indices) > 0, f"No frames sampled for boundary ({start}, {stop})"
                assert indices[-1] < len(video), "the sample frame index is out of range"

                max_frames = self.model.max_frames
                if len(indices) > max_frames:
                    sample_positions = np.linspace( 0, len(indices) - 1, num=max_frames).round().astype(np.int64)
                    indices = indices[sample_positions]
                # One batch and GPU transfer per boundary.
                batch = torch.stack([self.preprocess(video[int(i)]) for i in indices ]).to(self.device)

                assert batch.shape[0] == len(indices), "Batch size does not match sampled frames"

                encoded_video = self.model.encode_video(batch.unsqueeze(0))[0]

                assert encoded_video.shape == (self._embedding_length,)

                embeddings.append(encoded_video.cpu().numpy())

        assert len(embeddings) == len(boundaries)
        return embeddings

class PlaceHolderVideoEncoder(VideoEncoder):
    @property
    def embedding_length(self):
        return 1

    def encode_video(self, boundaries: list[tuple[int, int]], video: list[Image.Image]) -> list[np.ndarray]:
        """
        Calculates scene embeddings form ordered list of frames with detected boundaries.

        Input: 
            - boundaries, list of tuples containing start and end frame indexes for boundaries (shot or scene boundaries).
            - frames, ordered list of frames.

        Output:
            - list of scene embeddings, each embedding is an ndarray of length embedding_length of floats.
        """
        scene_embeddings = []
        for scene_boundary in boundaries:
            start, stop = scene_boundary
            assert 0 <= start < stop <= len(video), (f"Boundary ({start}, {stop}) is invalid for {len(video)} frames")

            middle_index = int((scene_boundary[1] + scene_boundary[0]) / 2)
            middle_frame = video[middle_index]
            assert middle_frame.mode == "RGB", (f"Expected RGB frame, got {middle_frame.mode}")

            width, height = middle_frame.size

            left_col_middle_square = int(width / 2)
            top_row_middle_square = int(height / 2)

            tl_pixel = middle_frame.getpixel((left_col_middle_square, top_row_middle_square))
            tr_pixel = middle_frame.getpixel((left_col_middle_square + 1, top_row_middle_square))

            bl_pixel = middle_frame.getpixel((left_col_middle_square, top_row_middle_square + 1))
            br_pixel = middle_frame.getpixel((left_col_middle_square + 1, top_row_middle_square + 1))

            sum_r = tl_pixel[0] + tr_pixel[0] + bl_pixel[0] + br_pixel[0]
            sum_g = tl_pixel[1] + tr_pixel[1] + bl_pixel[1] + br_pixel[1]
            sum_b = tl_pixel[2] + tr_pixel[2] + bl_pixel[2] + br_pixel[2]

            if sum_g * 0.8 > sum_r and sum_g * 0.8 > sum_b:
                scene_embeddings.append(np.array([np.random.uniform(0.5, 0.99)]))
            else:
                scene_embeddings.append(np.array([0]))
        assert len(scene_embeddings) == len(boundaries)
        return scene_embeddings


def embed_scene_init() -> VideoEncoder:
    if config["scene_embedding"]["method"] == "clip4clip":
        model = Clip4ClipVideoEncoder()
        return model
    else:
        model = PlaceHolderVideoEncoder() 
        return model
