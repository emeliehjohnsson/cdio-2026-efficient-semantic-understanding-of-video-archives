"""
Dtect faces in the videos and save one embedding per face.

Reads every sample_every_n_frames-th frame at full resolution and then runs the face model and saves:
    - faces.npy        (#of_faces, embedding_length) float32
    - faces_meta.json  list of #of_faces dicts: {"video", "frame_idx", "bbox", "det_score"}
Matching against people and linking to shots havent been implemented (later TODO)
"""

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
from embed_faces import embed_faces_init
from Utils.read_video_frames import read_sampled_video_frames, read_frame_count


def __write_face_database__(embeddings: list[np.ndarray], metadata: list[dict], embedding_length: int):
    """
    Outputs shape (0, embedding_length) if no faces were found
    """
    assert len(embeddings) == len(metadata)

    output_dir = Path(config["face"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Stack the list into one (#of_faces, embedding_length) matrix.
    # reshape makes (0, embedding_length) instead of (0,).
    matrix = np.asarray(embeddings, dtype=np.float32).reshape(-1, embedding_length)
    np.save(output_dir / "faces.npy", matrix)
    with open(output_dir / "faces_meta.json", "w", encoding="utf-8") as fp:
        json.dump(metadata, fp)


def main():
    database_path = config["database_path"]
    directory = os.fsencode(database_path)
    every_n = config["face"]["sample_every_n_frames"]

    face_model = embed_faces_init()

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

        video_path = os.path.join(database_path, filename)

        # The bar counts sampled frames, therefore total = frame_count / every_n.
        frame_count = read_frame_count(video_path)
        if frame_count is None:
            sampled_count = None
        else:
            sampled_count = math.ceil(frame_count / every_n)
        frame_bar = tqdm(total=sampled_count, desc=filename, unit="frame", position=1, leave=False)
        frame_bar.set_postfix(faces=len(metadata))
        with closing(read_sampled_video_frames(video_path, every_n, progress_bar=frame_bar)) as frames:
            for frame_idx, frame in frames:
                for face in face_model.detect_and_embed(frame):
                    embeddings.append(face.embedding)
                    metadata.append({
                        "video": filename,
                        "frame_idx": frame_idx,
                        "bbox": list(face.bbox),
                        "det_score": face.det_score,
                    })
                frames_processed += 1
                frame_bar.set_postfix(faces=len(metadata))
        frame_bar.close()
        file_bar.update(1)

    file_bar.close()

    seconds = time.perf_counter() - start_time
    if frames_processed > 0:
        ms_per_frame = 1000 * seconds / frames_processed
        print(f"{frames_processed} frames in {seconds:.1f} s ({ms_per_frame:.1f} ms per frame)")

    __write_face_database__(embeddings, metadata, face_model.embedding_length)
    print(f"Saved {len(metadata)} faces to {config['face']['output_dir']}")

    return


if __name__ == "__main__":
    main()
