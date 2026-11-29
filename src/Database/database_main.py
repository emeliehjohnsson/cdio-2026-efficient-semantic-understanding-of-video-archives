import argparse
from pathlib import Path
import sys
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
import os
import numpy as np
from contextlib import closing
from tempfile import TemporaryDirectory
from PIL import Image
import json
from SBD.SBD import SBD_init, SBD
from scene_segmentation import scene_segmentation
from embed_scene import embed_scene_init, VideoEncoder
from Utils.concatenate_videos import concatenate_videos
from Utils.database_utils import convert_database, database_paths
from Utils.video_splits import (
    cached_source_ranges, file_stamp, lock_split, read_split, split_output_paths,
)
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


def __write_database__(database: dict, path):
    def serialize_numpy(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__}")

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

    # Detectors return inclusive ends. Encoding, storage and export use exclusive stops.
    result = [(start, end + 1) for start, end in result]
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

    filenames = [filename for _, filename in read_split(split_path).values()]
    video_names = set(videos)
    missing = [name for name in filenames if name not in video_names]
    if missing:
        raise ValueError(
            f"{split_path}: {len(missing)} videos missing from {database_path} "
            f"(first: {', '.join(missing[:5])})"
        )
    return filenames


def index_video(video_path, scene_embedding_model, sbd_model):
    scenes = []
    embeddings = []
    frame_count = 0
    with tqdm(total=read_frame_count(video_path), desc="decoding", unit="frame", leave=False) as progress:
        with closing(read_video_frame_batches(
            video_path, config["video_frame_ram_gb"], progress_bar=progress
        )) as batches:
            for frame_start, frames in batches:
                try:
                    progress.set_postfix(stage="SBD", scenes=len(scenes))
                    boundaries = __boundary_detection(frames, sbd_model)
                    progress.set_postfix(stage="embedding", scenes=len(scenes) + len(boundaries))
                    batch_embeddings = scene_embedding_model.encode_video(boundaries, frames)
                    assert len(batch_embeddings) == len(boundaries), "Embeddings and boundaries differ"
                    scenes.extend((frame_start + start, frame_start + stop) for start, stop in boundaries)
                    embeddings.extend(batch_embeddings)
                    frame_count = frame_start + len(frames)
                finally:
                    frames.clear()
    return scenes, embeddings, frame_count


def build_split(split_path, filenames, scene_embedding_model, sbd_model):
    video_path, database_path = split_output_paths(config, split_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    original_dir = Path(config["database_path"])
    source_paths = [original_dir / filename for filename in filenames]
    source_ids = [source.stem for source in source_paths]
    fps = config["dataset_fps"]
    timing = config["concatenated_split_timing"]
    inputs = {
        "sources": [[str(source.resolve()), file_stamp(source)] for source in source_paths],
        "fps": fps,
        "timing": timing,
    }
    manifest_path = video_path.with_suffix(".sources.json")
    matrix_path, index_path = database_paths(database_path)

    with (
        lock_split(manifest_path, exclusive=True),
        TemporaryDirectory(dir=video_path.parent) as video_dir,
        TemporaryDirectory(dir=database_path.parent) as database_dir,
    ):
        source_videos = cached_source_ranges(video_path, manifest_path, index_path, inputs, source_ids)
        if source_videos is None:
            index_input = Path(video_dir) / video_path.name
            with tqdm(source_paths, desc="Concatenating", unit="video") as progress:
                source_videos = concatenate_videos(progress, index_input, fps, timing=timing)
        else:
            index_input = video_path
            if not manifest_path.exists():
                logger.info("Using the configured timing mode for this legacy split's manifest")
            logger.info("Reusing concatenated split video %s", video_path)
            print(f"Reusing concatenated split video {video_path}", flush=True)

        scenes, embeddings, frame_count = index_video(index_input, scene_embedding_model, sbd_model)
        if frame_count != source_videos[-1][2]:
            raise ValueError(f"Decoded {frame_count} frames but expected {source_videos[-1][2]}")

        staged_manifest = Path(video_dir) / manifest_path.name
        with staged_manifest.open("w", encoding="utf-8") as file:
            json.dump({
                "inputs": inputs,
                "video": file_stamp(index_input),
                "source_videos": source_videos,
            }, file, separators=(",", ":"))

        staged_database = Path(database_dir) / database_path.name
        __write_database__({video_path.name: (scenes, embeddings, source_videos)}, staged_database)
        staged_matrix, staged_index = convert_database(staged_database)

        with lock_split(database_path, exclusive=True):
            # Publish the index last so an interrupted replacement cannot expose mixed files.
            index_path.unlink(missing_ok=True)
            if index_input != video_path:
                index_input.replace(video_path)
            staged_manifest.replace(manifest_path)
            staged_database.replace(database_path)
            staged_matrix.replace(matrix_path)
            staged_index.replace(index_path)

    logger.info("Built split video %s and database %s", video_path, database_path)


def main():
    parser = argparse.ArgumentParser(description="Build the scene embedding database.")
    parser.add_argument(
        "--use_split",
        action="store_true",
        help='Concatenate and index the videos in config["query_test"]["split_path"].',
    )
    args = parser.parse_args()

    split_path = None
    if args.use_split:
        split_path = config.get("query_test", {}).get("split_path")
        if not split_path:
            parser.error('--use_split requires config["query_test"]["split_path"].')
        if config.get("concatenated_split_timing") not in ("frames", "playback_speed"):
            parser.error('Set concatenated_split_timing to "frames" or "playback_speed" in src/config.py.')

    param = {
        "data_dir": Path(Path.cwd()),
        "seed": config["seed"],
        "split": split_path,
    }  # path to current folder
    start = time.perf_counter()
    logger.info("Run started with config: %s", param)

    database_path = config["database_path"]
    assert os.path.isdir(database_path), f"Path to database not found: {database_path}"
    try:
        filenames = video_filenames(database_path, split_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not filenames:
        parser.error(f"No MP4 videos found in {database_path}")
    if config["debug"] and split_path is None:
        filenames = filenames[:1]

    np.random.seed(config["seed"])

    scene_embedding_model = embed_scene_init()
    sbd_model = SBD_init()
    if split_path is not None:
        build_split(split_path, filenames, scene_embedding_model, sbd_model)
    else:
        database = {}
        with tqdm(total=len(filenames), desc="Total Videos", unit="file") as progress:
            for filename in filenames:
                progress.set_postfix_str(filename)
                scenes, embeddings, _ = index_video(
                    Path(database_path) / filename, scene_embedding_model, sbd_model
                )
                database[filename] = (scenes, embeddings)
                progress.update(1)
        __write_database__(database, config["json_database_path"])

    logger.info("Run finished in %.1fs", time.perf_counter() - start)

    return


if __name__ == "__main__":
    main()
