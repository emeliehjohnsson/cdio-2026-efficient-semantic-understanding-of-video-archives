import sys
from pathlib import Path
import os
from PIL import Image
import json
import shutil
import tempfile

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

from config import config
from Utils.read_video_frames import read_video_frames
import torch
import numpy as np
from torchvision.transforms import Normalize
from collections.abc import Callable
from torch.utils.data import Dataset
import subprocess
from concurrent.futures import ThreadPoolExecutor


class VideoDatabase:

    def __init__(
        self,
        model_dim: tuple[int, int],
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        self.data_base_path = config["npy_database_path"]

        video_root = Path(config["dataset_path_to_videos"])

        self.video_paths = sorted(
            video_root.glob("video*.mp4"),
            key=lambda path: int(path.stem.removeprefix("video")),
        )

        self.num_videos = len(self.video_paths)

        # Map IDs such as "video9" to their actual database row.
        self.video_to_index = {
            path.stem: index for index, path in enumerate(self.video_paths)
        }
        self.model_dim = model_dim
        self.num_frames_per_video = config["max_frames_per_clip"]
        self.transform = transform
        if not Path(self.data_base_path).exists():
            self.__build_video_database()

        self.mmap_dataset = np.load(self.data_base_path, mmap_mode="r")

        width, height = self.model_dim
        expected_shape = (
            self.num_videos,
            self.num_frames_per_video,
            height,
            width,
            3,
        )

        if (
            self.mmap_dataset.shape != expected_shape
            or self.mmap_dataset.dtype != np.uint8
        ):
            raise ValueError(
                f"Incompatible database: expected {expected_shape}, uint8; "
                f"got {self.mmap_dataset.shape}, {self.mmap_dataset.dtype}"
            )

    def __read_video_frames(self, file: str) -> np.ndarray:
        # Read the frame count from container metadata.
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(file),
            ],
            text=True,
        ).strip()

        # Fall back to counting frames if metadata doesn't provide it.
        if not probe.isdigit():
            probe = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_frames",
                    "-show_entries",
                    "stream=nb_read_frames",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(file),
                ],
                text=True,
            ).strip()

        total_frames = int(probe)
        num_frames = self.num_frames_per_video

        if total_frames < num_frames:
            raise ValueError(
                f"{file} has only {total_frames} frames; "
                f"expected at least {num_frames}"
            )

        indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=np.int64)
        select = "+".join(f"eq(n\\,{int(i)})" for i in indices)
        width, height = self.model_dim

        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-noautorotate",
                "-i",
                str(file),
                "-map",
                "0:v:0",
                "-vf",
                f"select={select},scale={width}:{height}:flags=bilinear",
                "-frames:v",
                str(num_frames),
                "-fps_mode",
                "passthrough",
                "-c:v",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
                "-filter_threads",
                "1",
                "-threads",
                "2",
                "-noautorotate",
                "-i",
                str(file),
            ],
            stdout=subprocess.PIPE,
            check=True,
        )

        frames = np.frombuffer(result.stdout, dtype=np.uint8)
        assert frames.size, f"No frames decoded from {file}"

        expected_size = num_frames * height * width * 3
        if frames.size != expected_size:
            raise ValueError(
                f"{file}: expected {expected_size} bytes, got {frames.size}"
            )

        return frames.reshape(num_frames, height, width, 3)

    def __build_video_database(self) -> None:
        width, height = self.model_dim
        num_threads = config["num_threads_database_build"]

        mmap_dataset = np.lib.format.open_memmap(
            self.data_base_path,
            mode="w+",
            dtype=np.uint8,
            shape=(
                self.num_videos,
                self.num_frames_per_video,
                height,
                width,
                3,
            ),
        )

        def build_chunk(worker: int, start: int, end: int) -> None:
            total = end - start
            print(f"[Worker {worker}] Starting: {total} videos", flush=True)

            for completed, video_index in enumerate(range(start, end), start=1):
                frames = self.__read_video_frames(str(self.video_paths[video_index]))
                mmap_dataset[video_index] = frames

                if completed % 10 == 0 or completed == total:
                    print(
                        f"[Worker {worker}] {completed}/{total} "
                        f"({completed / total:.1%})",
                        flush=True,
                    )

            print(f"[Worker {worker}] Done", flush=True)

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(
                    build_chunk,
                    worker,
                    worker * self.num_videos // num_threads,
                    (worker + 1) * self.num_videos // num_threads,
                )
                for worker in range(num_threads)
            ]

            for future in futures:
                future.result()

        print("Flushing database to disk...", flush=True)
        mmap_dataset.flush()
        print("Database complete", flush=True)

    def get_video(self, video_index: int) -> torch.Tensor:
        frames = self.mmap_dataset[video_index]  # uint8 [T, H, W, 3]

        return torch.stack(
            [self.transform(Image.fromarray(frame)) for frame in frames]
        )  # float tensor [T, C, H, W]

    def close(self) -> None:
        mmap_dataset = getattr(self, "mmap_dataset", None)

        if mmap_dataset is not None:
            mmap_dataset.flush()
            mmap_dataset._mmap.close()
            self.mmap_dataset = None

        # Path(self.data_base_path).unlink(missing_ok=True)


class T2VRDataset(Dataset):

    def __init__(self, video_db: VideoDatabase, split: list[str]) -> None:
        super().__init__()

        self.video_db = video_db
        self.split = self.__get_split_indices(split)
        self.captions = self.__get_split_captions(split)

    def __get_split_indices(self, split: list[str]) -> list[int]:
        try:
            return [self.video_db.video_to_index[video_id] for video_id in split]
        except KeyError as error:
            raise ValueError(f"Video ID {error.args[0]!r} is missing from the video database") from error

    def __get_split_captions(self, split: list[str]) -> list[list[str]]:
        captions_by_video = {video_id: [] for video_id in split}

        with open(config["dataset_path_to_annotations"], encoding="utf-8") as f:
            annotations = json.load(f)

        for annotation in annotations["annotations"]:
            video_id = annotation["image_id"]
            if video_id in captions_by_video:
                captions_by_video[video_id].append(annotation["caption"])

        missing = [
            video_id for video_id, captions in captions_by_video.items()
            if not captions
        ]
        if missing:
            raise ValueError(f"No captions found for videos: {missing}")

        return [captions_by_video[video_id] for video_id in split]


    def __len__(self):
        return len(self.split)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | list[str]]:
        video_index = self.split[index]
        return {
            "video": self.video_db.get_video(video_index),
            "captions": self.captions[index].copy(),
        }


def collate_t2vr(batch):
    return {
        "video": torch.stack([item["video"] for item in batch]),
        "captions": [item["captions"] for item in batch],
    }
