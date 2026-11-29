import argparse
from pathlib import Path
import sys
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
import os
import numpy as np
from contextlib import closing
from PIL import Image
import json
from SBD.SBD import SBD_init, SBD
from scene_segmentation import scene_segmentation
from embed_scene import embed_scene_init, VideoEncoder
from Utils.read_video_frames import read_video_frame_batches
import logging
from Utils.read_video_frames import read_video_frame_batches, read_frame_count
import time
from time import perf_counter

logger = logging.getLogger(__name__)


logging.basicConfig(
    filename=config["logging_path"],
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s]: %(message)s",
    filemode="w",
)  # 'a' adds to file, 'w' overwrites


def __init_database_element__():
    element = np.empty(1)
    element.fill(-1)
    return element


def __write_database__(database: dict):
    def serialize_numpy(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__}")

    path = config["json_database_path"]  # ok?

    logger.info("Writing database to %s (%d entries)", path, len(database))
    try:
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(database, fp, default=serialize_numpy)
    except (TypeError, OSError):
        logger.exception("Failed to write database to %s", path)
        raise
    logger.info("Wrote database to %s", path)


def __boundary_detection(
    frames: list[Image.Image], SBD_model: SBD
) -> list[tuple[int, int]]:
    assert len(frames) > 0, "No frames in frame"
    start = time.perf_counter()
    shot_index_list = SBD_model.SBD(frames)
    logger.info(
        "SBD found %d shots in %.1fs", len(shot_index_list), perf_counter() - start
    )
    if config["do_semantic_scene_segmentation"]:
        scene_index_list = scene_segmentation(shot_index_list, frames)
        result = scene_index_list
    else:
        result = shot_index_list

    for start, stop in result:
        assert (
            0 <= start < stop <= len(frames)
        ), f"Invalid boundary ({start}, {stop}) for {len(frames)} frames"
    return result


def video_filenames(database_path, split_path=None):
    """Return available video filenames, in split order when a split is supplied."""
    videos = [
        path.name
        for path in Path(database_path).iterdir()
        if not path.name.startswith("._")
        and path.suffix.lower() == ".mp4"
        and path.is_file()
    ]
    if split_path is None:
        return videos

    with split_path.open(encoding="utf-8-sig") as split:
        entries = [line.strip() for line in split if line.strip()]
    if not entries:
        raise ValueError(f"Video split is empty: {split_path}")

    filenames = list(
        dict.fromkeys(
            entry if entry.lower().endswith(".mp4") else f"{entry}.mp4"
            for entry in entries
        )
    )
    video_names = set(videos)
    missing = [name for name in filenames if name not in video_names]
    if missing:
        raise ValueError(
            f"{split_path}: {len(missing)} videos missing from {database_path} "
            f"(first: {', '.join(missing[:5])})"
        )
    return filenames


def main():
    parser = argparse.ArgumentParser(description="Build the scene embedding database.")
    parser.add_argument(
        "--split", type=Path, help="Text file with one video ID or .mp4 filename per line."
    )
    args = parser.parse_args()

    param = {
        "data_dir": Path(Path.cwd()),
        "seed": config["seed"],
        "split": args.split,
    }  # path to current folder
    start = time.perf_counter()
    logger.info("Run started with config: %s", param)

    database_path = config["database_path"]
    assert os.path.isdir(database_path), f"Path to database not found: {database_path}"
    try:
        filenames = video_filenames(database_path, args.split)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not filenames:
        parser.error(f"No MP4 videos found in {database_path}")
    if config["debug"]:
        filenames = filenames[:1]

    np.random.seed(config["seed"])

    database = {}

    scene_embedding_model = embed_scene_init()
    SBD_model = SBD_init()

    file_bar = tqdm(
        total=len(filenames), desc="Total Videos", unit="file", position=0
    )
    for filename in filenames:
        file_bar.set_postfix_str(filename)
        database[filename] = __init_database_element__()

        video_path = os.path.join(database_path, filename)

        scene_index_list = []
        scene_embeddings = []

        frame_bar = tqdm(
            total=read_frame_count(video_path),
            desc=filename,
            unit="frame",
            position=1,
            leave=False,
        )
        frame_bar.set_postfix(stage="decoding", scenes=0)
        with closing(
            read_video_frame_batches(
                video_path, config["video_frame_ram_gb"], progress_bar=frame_bar
            )
        ) as batches:
            for frame_start, frames in batches:
                try:
                    frame_bar.set_postfix(stage="SBD", scenes=len(scene_index_list))
                    boundaries = __boundary_detection(frames, SBD_model)
                    frame_bar.set_postfix(
                        stage="embedding",
                        scenes=len(scene_index_list) + len(boundaries),
                    )
                    embeddings = scene_embedding_model.encode_video(boundaries, frames)
                    assert len(embeddings) == len(
                        boundaries
                    ), f"Embeddings and boundaries have different len"
                    # Modules use batch-local indexes; the database stores original indexes.
                    scene_index_list.extend(
                        (frame_start + start, frame_start + stop)
                        for start, stop in boundaries
                    )
                    scene_embeddings.extend(embeddings)
                    frame_bar.set_postfix(
                        stage="decoding", scenes=len(scene_index_list)
                    )
                finally:
                    # Release this batch before the decoder builds the next one.
                    frames.clear()
        frame_bar.close()
        assert len(scene_index_list) == len(
            scene_embeddings
        ), f"Final check before storing"
        database[filename] = (scene_index_list, scene_embeddings)
        file_bar.update(1)

    file_bar.close()
    __write_database__(database)

    logger.info("Run finished in %.1fs", time.perf_counter() - start)

    return


if __name__ == "__main__":
    main()
