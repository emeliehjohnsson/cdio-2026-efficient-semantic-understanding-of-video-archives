"""Detects faces in every n-th frame, links each face to its shot in database.json and saves faces.npy + faces_meta.json."""

from pathlib import Path
import sys
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
import os
import math
import time
import numpy as np
from contextlib import closing
import json
from bisect import bisect_right
from embed_faces import embed_faces_init
from Utils.read_video_frames import read_sampled_video_frames, read_frame_count
import logging

logger = logging.getLogger(__name__)

output_dir = Path(config["face"]["output_dir"])
output_dir.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=output_dir / "face_index.log",
                    level=logging.INFO,
                    format='%(asctime)s %(levelname)s [%(name)s]: %(message)s',
                    filemode='w') # 'a' adds to file, 'w' overwrites


def __write_face_database__(embeddings: list[np.ndarray], metadata: list[dict], embedding_length: int):
    assert len(embeddings) == len(metadata)

    # reshape so no faces gives (0, 512) and not (0,)
    matrix = np.asarray(embeddings, dtype=np.float32).reshape(-1, embedding_length)
    assert matrix.shape[1] == embedding_length, f"Expected {embedding_length} columns, got {matrix.shape}"

    logger.info("Writing %d faces to %s", len(metadata), output_dir)
    np.save(output_dir / "faces.npy", matrix)
    with open(output_dir / "faces_meta.json", "w", encoding="utf-8") as fp:
        json.dump(metadata, fp)


def __read_shots__():
    """
    Reads the shots from database.json (made by database_main.py).

    Output:
        - dict {video: [(start, stop), ...]}
    """
    json_path = config["json_database_path"]
    assert os.path.isfile(json_path), f"No shot database at {json_path}, run database_main.py first"
    with open(json_path, "r", encoding="utf-8") as fp:
        database = json.load(fp)
    return {video: [tuple(shot) for shot in shots] for video, (shots, _) in database.items()}


def __shot_from_frame__(shots, frame_idx):
    """
    Input:
        - shots, list of (start, stop) for one video, sorted.
        - frame_idx, frame index in the original video.

    Output:
        - index of the shot that contains frame_idx.
    """
    starts = [start for start, _ in shots]
    shot = bisect_right(starts, frame_idx) - 1
    assert shot >= 0 and frame_idx <= shots[shot][1], f"Frame {frame_idx} is not in any shot"
    return shot


def main():
    database_path = config["database_path"]
    assert os.path.isdir(database_path), f"Path to database not found: {database_path}"
    directory = os.fsencode(database_path)
    every_n = config["face"]["sample_every_n_frames"]
    logger.info("Run started: %s, every %d frames, videos from %s, debug=%s",
                config["face"]["method"], every_n, database_path, config["debug"])

    face_model = embed_faces_init()

    shots_per_video = __read_shots__()

    min_score = config["face"]["min_det_score"]
    min_size = config["face"]["min_face_size"]
    skipped_faces = 0

    dataset_dir = [os.listdir(directory)[0]]
    if not config["debug"]:
        dataset_dir = os.listdir(directory)

    embeddings = []
    metadata = []
    frames_processed = 0
    start_time = time.perf_counter()

    file_bar = tqdm(total=len(dataset_dir), desc="Total Videos", unit="file", position=0)
    for file in dataset_dir:
        filename = os.fsdecode(file)
        file_bar.set_postfix_str(filename)

        # Faces are linked to shots, so the video must already be in database.json
        if filename not in shots_per_video:
            logger.warning("%s is not in %s, run database_main.py on it first. Skipping it", filename, config["json_database_path"])
            file_bar.update(1)
            continue
        shots = shots_per_video[filename]

        video_path = os.path.join(database_path, filename)

        frame_count = read_frame_count(video_path)
        if frame_count is None:
            logger.warning("Could not read frame count for %s", filename)
            sampled_count = None
        else:
            sampled_count = math.ceil(frame_count / every_n)
        frame_bar = tqdm(total=sampled_count, desc=filename, unit="frame", position=1, leave=False)
        frame_bar.set_postfix(faces=len(metadata))
        with closing(read_sampled_video_frames(video_path, every_n, progress_bar=frame_bar)) as frames:
            for frame_idx, frame in frames:
                for face in face_model.detect_and_embed(frame):
                    # Filter out too small or badly detected faces
                    x1, y1, x2, y2 = face.bbox
                    if face.det_score < min_score or min(x2 - x1, y2 - y1) < min_size:
                        skipped_faces += 1
                        continue
                    embeddings.append(face.embedding)
                    metadata.append({
                        "video": filename,
                        "shot": __shot_from_frame__(shots, frame_idx),
                        "frame_idx": frame_idx,
                        "bbox": list(face.bbox),
                        "det_score": face.det_score,
                    })
                frames_processed += 1
                frame_bar.set_postfix(faces=len(metadata))
        frame_bar.close()
        logger.info("%s: %d faces so far", filename, len(metadata))
        file_bar.update(1)

    logger.info("Skipped %d small or uncertain faces", skipped_faces)
    file_bar.close()

    seconds = time.perf_counter() - start_time
    if frames_processed > 0:
        ms_per_frame = 1000 * seconds / frames_processed
        print(f"{frames_processed} frames in {seconds:.1f} s ({ms_per_frame:.1f} ms per frame)")
        logger.info("Run finished: %d frames, %d faces, %.1f ms per frame", frames_processed, len(metadata), ms_per_frame)
    else:
        logger.warning("No frames were processed")

    __write_face_database__(embeddings, metadata, face_model.embedding_length)
    print(f"Saved {len(metadata)} faces to {config['face']['output_dir']}")

    return


if __name__ == "__main__":
    main()
