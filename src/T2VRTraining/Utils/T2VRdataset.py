import sys
from pathlib import Path
import os
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

from config import config
from Utils.read_video_frames import read_video_frames
import torch
import numpy as np
from torchvision.transforms import Normalize

class VideoDatabase:

    def __init__(self, model_dim: tuple[int, int], encoder_mean: np.ndarray, encoder_std: np.ndarray) -> None:
        self.data_base_path = "frames.npy"
        self.num_videos = self.__get_num_videos_dataset() 
        self.model_dim = model_dim
        self.num_frames_per_video = config["max_frames_per_clip"]
        self.mmap_dataset = np.lib.format.open_memmap(
            self.data_base_path,
            mode="w+",
            dtype=np.uint8,
            shape=(self.num_videos, self.num_frames_per_video, self.model_dim[0], self.model_dim[1], 3) # last dim RGB
        )
        self.normalize = Normalize(mean=encoder_mean, std=encoder_std)
        self.__build_video_database()

    def __get_num_videos_dataset(self) -> int:
        dataset_path = config["dataset_path_to_training_split"]
        with open(dataset_path, "r") as f:
            cnt = len([line.strip() for line in f])
        return cnt

    def __read_video_frames(self, file: str) -> np.ndarray:
        frames = [np.asarray( frame.resize((self.model_dim[0], self.model_dim[1]), resample=Image.Resampling.BICUBIC),
            dtype=np.uint8,) for frame in read_video_frames(file, raw_frames=True)]
        assert frames, f"No frames decoded from {file}"
        return np.stack(frames, axis=0)

    def __build_video_database(self) -> None:
        video_database_path = config["dataset_path_to_videos"]
        directory = os.listdir(video_database_path)
        for video_index, video_file in enumerate(directory):
            file = os.fsdecode(video_file)
            frames = self.__read_video_frames(file)

            self.mmap_dataset[video_index] = frames

            # flush RAM every 100 videos, change this to estimated ram usage!
            if(video_index + 1) % 100 == 0:
                self.mmap_dataset.flush()

        self.mmap_dataset.flush()

    def get_video(self, video_index: int) -> torch.Tensor:
        video = torch.from_numpy(self.mmap_dataset[video_index].copy())

        video = video.permute(0, 3, 1, 2)
        video = video.float().div_(255)

        video = self.normalize(video)
        return video




def __read_video(video_path: str) -> torch.Tensor:
    """
        returns [T, C, W, H] tensor
    """
    num_frames = config["max_frames_per_clip"]