import sys
from pathlib import Path
import os
from PIL import Image
import re
import json

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

from config import config
from Utils.read_video_frames import read_video_frames
import torch
import numpy as np
from torchvision.transforms import Normalize
from collections.abc import Callable
from torch.utils.data import Dataset

class VideoDatabase:

    def __init__(self, model_dim: tuple[int, int], transform: Callable[[Image.Image], torch.Tensor],) -> None:
        self.data_base_path = "frames.npy"

        video_root = Path(config["dataset_path_to_videos"])

        self.video_paths = sorted(
            video_root.glob("video*.mp4"),
            key=lambda path: int(path.stem.removeprefix("video")),
        )

        self.num_videos = len(self.video_paths)

        # Map IDs such as "video9" to their actual database row.
        self.video_to_index = {
            path.stem: index
            for index, path in enumerate(self.video_paths)
        }
        self.model_dim = model_dim
        self.num_frames_per_video = config["max_frames_per_clip"]
        self.transform = transform
        self.__build_video_database()
        self.mmap_dataset = np.lib.format.open_memmap( self.data_base_path, mode="r")

    def __read_video_frames(self, file: str) -> np.ndarray:
        frames = [np.asarray( frame.convert("RGB").resize( self.model_dim, resample=Image.Resampling.BILINEAR,),
        dtype=np.uint8,) for frame in read_video_frames(file, raw_frames=True)]

        assert frames, f"No frames decoded from {file}"

        max_frames = config["max_frames_per_clip"]
        total_frames = len(frames)

        if total_frames < max_frames:
            raise ValueError(
                f"{file} has only {total_frames} frames; "
                f"expected at least {max_frames}"
            )

        indices = np.linspace(
            0,
            total_frames - 1,
            num=max_frames,
            dtype=np.int64,
        )

        return np.stack([frames[index] for index in indices], axis=0)

    def __build_video_database(self) -> None:
        width, height = self.model_dim  # PIL uses (width, height)

        mmap_dataset = np.lib.format.open_memmap(
            self.data_base_path,
            mode="w+",
            dtype=np.uint8,
            shape=(self.num_videos, self.num_frames_per_video, height, width, 3)
        )

        for video_index, video_path in enumerate(self.video_paths):
            frames = self.__read_video_frames(str(video_path))
            mmap_dataset[video_index] = frames

            # write to disk
            if (video_index + 1) % 100 == 0:
                mmap_dataset.flush()

        mmap_dataset.flush()

    def get_video(self, video_index: int) -> torch.Tensor:
        frames = self.mmap_dataset[video_index]  # uint8 [T, H, W, 3]

        return torch.stack([self.transform(Image.fromarray(frame)) for frame in frames ])  # float tensor [T, C, H, W]

class T2VRDataset(Dataset):

    def __init__(self, video_db: VideoDatabase, split: list[str]) -> None:
        super().__init__()

        self.video_db = video_db 
        self.split = self.__get_split_indices(split)
        self.captions = self.__get_split_captions(split)

    def __get_split_indices(self, split: list[str]) -> list[int]:
        # assumes suffix == video index
        return [int(re.search(r"\d+$", name).group()) for name in split] # type: ignore

    def __get_split_captions(self, split: list[str]) -> list[list[str]]:
        captions_by_video = {video_id: [] for video_id in split}

        with open(config["dataset_path_to_annotations"], encoding="utf-8") as f:
            annotations = json.load(f)

        for sentence in annotations["sentences"]:
            video_id = sentence["video_id"]

            if video_id in captions_by_video:
                captions_by_video[video_id].append(sentence["caption"])

        for video_id, captions in captions_by_video.items():
            if not captions:
                raise ValueError(f"No captions found for {video_id}")

        return [captions_by_video[video_id] for video_id in split]


    def __len__(self):
        return len(self.split)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | list[str]]:
        video_index = self.split[index]
        return {
            "video": self.video_db.get_video(video_index),
            "captions": self.captions[index].copy()
            }

def collate_t2vr(batch):
    return {
        "video": torch.stack([item["video"] for item in batch]),
        "captions": [item["captions"] for item in batch],
    }