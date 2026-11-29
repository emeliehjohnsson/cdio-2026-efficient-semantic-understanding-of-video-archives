"""Draws the saved face boxes on some frames. Easy test for checking face_index_main.py results by eye."""

from pathlib import Path
import sys
import os
import json
from contextlib import closing
from collections import defaultdict

import numpy as np
from PIL import ImageDraw

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from Utils.read_video_frames import read_sampled_video_frames

# Options
MAX_VIDEOS = 5  # how many videos to save frames from
MAX_FRAMES_PER_VIDEO = 3  # how many frames with faces to save per video
OUTPUT_DIR = Path(config["face"]["output_dir"]) / "check"


def __read_face_database__():
    face_dir = Path(config["face"]["output_dir"])
    assert (face_dir / "faces.npy").is_file(), f"No faces.npy in {face_dir}, run face_index_main.py first"
    embeddings = np.load(face_dir / "faces.npy")
    with open(face_dir / "faces_meta.json", "r", encoding="utf-8") as fp:
        metadata = json.load(fp)

    assert len(embeddings) == len(metadata)
    return embeddings, metadata


def draw_faces(metadata: list[dict]):
    """
    Saves frames with face boxes and detection scores drawn on them to OUTPUT_DIR.
    """
    faces_per_frame = defaultdict(list)
    for face in metadata:
        faces_per_frame[(face["video"], face["frame_idx"])].append(face)

    videos = sorted({video for video, _ in faces_per_frame})[:MAX_VIDEOS]
    every_n = config["face"]["sample_every_n_frames"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for video in videos:
        video_path = os.path.join(config["database_path"], video)
        saved = 0

        with closing(read_sampled_video_frames(video_path, every_n)) as frames:
            for frame_idx, frame in frames:
                faces = faces_per_frame.get((video, frame_idx))
                if not faces:
                    continue

                draw = ImageDraw.Draw(frame)
                for face in faces:
                    x1, y1, x2, y2 = face["bbox"]
                    draw.rectangle((x1, y1, x2, y2), outline="lime", width=2)
                    draw.text(
                        (x1, max(y1 - 12, 0)),
                        f"shot {face['shot']} {face['det_score']:.2f}",
                        fill="lime",
                    )

                frame.save(OUTPUT_DIR / f"{Path(video).stem}_frame{frame_idx}.png")
                saved += 1

                if saved >= MAX_FRAMES_PER_VIDEO:
                    break

        print(f"{video}: saved {saved} frames")


def main():
    embeddings, metadata = __read_face_database__()
    print(
        f"{len(metadata)} faces from {len({face['video'] for face in metadata})} videos"
    )
    if len(metadata) == 0:
        return

    draw_faces(metadata)
    print(f"Saved the frames to {OUTPUT_DIR}")

    return


if __name__ == "__main__":
    main()
