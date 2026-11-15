import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config

import torch

sys.path.append(str(config["model_dir"]))

import random
import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms
from PIL import Image
from collections.abc import Callable
from torch.nn import functional as F


class Clip4Clip(torch.nn.Module):
    def __init__(
        self,
        base_encoder_module: torch.nn.Module,
        preprocess: Callable[[Image.Image], torch.Tensor],
        embedding_dim: int,
        tokenizer: Callable[[list[str]], torch.Tensor],
        image_dim: tuple[int, int],
    ) -> None:

        super().__init__()
        head_dim = 64
        if embedding_dim < head_dim or embedding_dim % head_dim != 0:
            raise ValueError("embedding_dim must be a positive multiple of 64")

        self.base_encoder_module = base_encoder_module
        self.preprocess = preprocess
        self.embedding_dim = embedding_dim
        self.tokenizer = tokenizer
        self.image_dim = image_dim

        self.max_frames = config["max_frames_per_clip"]

        if config["clip4clip_settings"]["pooling_method"] == "seqtransf":

            self.position_embeddings = torch.nn.Embedding( config["max_frames_per_clip"], embedding_dim)

            torch.nn.init.normal_(self.position_embeddings.weight, std=0.01)

            self.temporal_transformer = torch.nn.Sequential(*[
                    torch.nn.TransformerEncoderLayer(
                        d_model=embedding_dim,
                        nhead=embedding_dim // head_dim,  # heuristic? not tested
                        dim_feedforward=4 * embedding_dim,
                        dropout=0.0,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    ) for _ in range(4)
                ]
            )

    def forward(
        self,
        x: torch.Tensor,
        captions: list[list[str]]) -> dict[str, torch.Tensor]:

        """Encode each video once and all its captions in one text batch.

        Returns video_embeddings [B,D], text_embeddings [M,D], and
        caption_to_video [M], where M is the total number of captions.
        caption_to_video[j] identifies the positive video row for text row j.
        """
        if x.ndim != 5:
            raise ValueError("Expected videos shaped [B,T,C,H,W]")
        if len(captions) != x.shape[0]:
            raise ValueError("Expected one caption list per video")
        if any(not isinstance(group, list) or not group for group in captions):
            raise ValueError("Each video needs a nonempty list of caption strings")

        flat_captions = []
        owners = []

        for video_index, group in enumerate(captions):
            if any(not isinstance(caption, str) for caption in group):
                raise TypeError("Captions must be strings")
            if config["one_caption_per_video"]:
                selected = [random.choice(group) if self.training else group[0]]
            else:
                selected = group

            flat_captions.extend(selected)
            owners.extend([video_index] * len(selected))

        video_embeddings = self.encode_video(x)
        tokens = self.tokenizer(flat_captions).to(x.device)
        text_embeddings = self.encode_text(tokens)

        return {
            "video_embeddings": video_embeddings,
            "text_embeddings": text_embeddings,
            "caption_to_video": torch.tensor(owners, dtype=torch.long, device=x.device),
        }

    def encode_video(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError("Expected videos shaped [B,T,C,H,W]")

        batch_size, num_frames, channels, height, width = x.shape
        if not 1 <= num_frames <= self.max_frames:
            raise ValueError("Frame count must be between 1 and max_frames_per_clip")

        images = x.reshape(batch_size * num_frames, channels, height, width)
        frame_features = self.base_encoder_module.encode_image(images)
        frame_features = frame_features.reshape(
            batch_size, num_frames, self.embedding_dim
        )

        if config["clip4clip_settings"]["pooling_method"] == "seqtransf":
            frame_features = frame_features.to(
                dtype=self.position_embeddings.weight.dtype
            )
            positions = torch.arange(num_frames, device=x.device)
            temporal_input = frame_features + self.position_embeddings(positions)
            frame_features = (
                frame_features + self.temporal_transformer(temporal_input)
            )

        # Normalize individual frames, average over time, normalize the video, this part is 
        # the same in the seqtransf and mean pooling methods. 
        frame_features = F.normalize(frame_features.float(), dim=-1)
        video_features = frame_features.mean(dim=1)

        return F.normalize(video_features, dim=-1)

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        """Encode tokenized captions into unit vectors [N,D]."""
        text_features = self.base_encoder_module.encode_text(tokens)
        return F.normalize(text_features.float(), dim=-1)

class GradCacheCLIPEncoder(torch.nn.Module):

    def __init__(self, Clip4ClipModel: Clip4Clip) -> None:
        super().__init__()
        self.model = Clip4ClipModel

    def forward(self, videos: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        videos = videos.to(tokens.device)

        video_embedding = self.model.encode_video(videos)
        text_embedding = self.model.encode_text(tokens)

        return torch.cat([video_embedding.float(), text_embedding.float()], dim=-1)




def get_model() -> tuple[Clip4Clip, GradCacheCLIPEncoder]:
    encoder = pe.CLIP.from_config(
        config["PE"]["model_name"],
        pretrained=True,
        checkpoint_path=config["path_to_pretrained_encoder_weights"],
    )

    clip4clipmodel = Clip4Clip(
        base_encoder_module=encoder,
        preprocess=transforms.get_image_transform(encoder.image_size),
        embedding_dim=encoder.visual.output_dim,
        tokenizer=transforms.get_text_tokenizer(encoder.context_length),
        image_dim=(encoder.image_size, encoder.image_size),
    )
    return clip4clipmodel, GradCacheCLIPEncoder(clip4clipmodel)
