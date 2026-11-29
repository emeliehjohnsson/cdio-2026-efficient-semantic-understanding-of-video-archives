from pathlib import Path
import sys
import json
import os
import numpy as np
import subprocess
from itertools import chain
from contextlib import closing
from PIL import Image, ImageDraw
from text_embed import text_embed_init, TextEncoder
from coarse_search import coarse_search
from bisect import bisect_right
from fine_search import fine_search
import logging
import math
import tempfile
from fractions import Fraction
from time import perf_counter

from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from Utils.read_video_frames import read_video_frame_batches, read_video_metadata

from Utils.database_utils import read_database


logger = logging.getLogger(__name__)


logging.basicConfig(filename=config["logging_path"],
                     level=logging.INFO,
                     format='%(asctime)s %(levelname)s [%(name)s]: %(message)s',
                     filemode='w') # 'a' adds to file, 'w' overwrites

def read_search_database(database_path=None, *, include_sources=False):
    if database_path is None:
        database_path = config["json_database_path"]
    logger.info("Reading database for %s", database_path)

    started_at = perf_counter()
    stacked_embeddings, data, ranges = read_database(database_path, include_sources=include_sources)
    logger.info(
        "Loaded %d embeddings from %d videos in %.1fs",
        len(stacked_embeddings),
        len(data),
        perf_counter() - started_at,
    )
    return stacked_embeddings, data, ranges


def rank_matches(stacked_embeddings, text_embedding, ranges, *, num_candidates=None):
    """Return (filename, local scene index, score) in descending score order."""
    if num_candidates is None:
        num_candidates = config["num_candidates_coarse_search"]
    if num_candidates <= 0:
        raise ValueError("num_candidates_coarse_search must be positive")
    started_at = perf_counter()

    top_candidates, top_scores = coarse_search(
        stacked_embeddings, text_embedding, min(num_candidates, len(stacked_embeddings))
    )

    if len(top_candidates) != len(top_scores):
        raise ValueError("Each candidate must have a corresponding similarity score")

    logger.info(
        "Coarse search found %d candidates in %.1fs",
        len(top_candidates),
        perf_counter() - started_at,
    )

    started_at = perf_counter()
    ranked_matches = []

    for candidate, score in zip(top_candidates, top_scores):
        global_index = int(candidate)
        i = bisect_right(ranges, (global_index, float("inf"), "")) - 1
        if i < 0 or global_index >= ranges[i][1]:
            raise IndexError(f"Candidate index {global_index} is outside ranges")

        start, _, filename = ranges[i]
        ranked_matches.append((filename, global_index - start, float(score)))

    logger.info(
        "Mapped %d global indices to video scenes in %.1fs",
        len(ranked_matches),
        perf_counter() - started_at,
    )

    for filename, scene_idx, score in ranked_matches:
        logger.info("candidate from %s, scene %d, similarity score %.4f\n", filename,
                    scene_idx, score)

    return ranked_matches


def main():
    dataset_path = config["database_path"]
    assert os.path.isdir(dataset_path), f"Path to database not found: {dataset_path}"

    textencoder = text_embed_init()
    stacked_embeddings, data, ranges = read_search_database()

    query = input(f"{config['query_message']}: ")
    assert len(query) > 0, "Query must not be empty"
    print(f"your query: {query}")

    text_embedding = textencoder.encode_query(query)
    ranked_matches = rank_matches(stacked_embeddings, text_embedding, ranges)

    start_at = perf_counter()
    output_path = Path.cwd() / "debug_all_matches.mp4"
    num_clips = export_matches(dataset_path, data, ranked_matches, output_path)
    if num_clips:
        print(f"Saved {num_clips} matched scenes to: {output_path}")
    else:
        print("No matched frames to export.")
    logger.info("Exporting matches took %.1fs", perf_counter() - start_at)

    return 0


def __matched_frames__(dataset_path, data, ranked_matches, use_fine_search=False):
    """Yield (PIL frame, FPS, score), seeking directly to each scene.

    Assumes constant FPS and zero-based, inclusive scene boundaries.
    Normal export streams individual frames.
    Fine search uses RAM-bounded batches.
    """
    metadata_cache = {}

    for filename, scene_idx, score in ranked_matches:
        video_path = str(Path(dataset_path) / filename)

        if filename not in metadata_cache:
            fps = float(read_video_metadata(video_path).fps)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid FPS for {filename}: {fps}")

            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "json",
                    video_path,
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            stream = json.loads(result.stdout)["streams"][0]
            width = int(stream["width"])
            height = int(stream["height"])
            metadata_cache[filename] = fps, width, height

        fps, width, height = metadata_cache[filename]
        start, stop = map(int, data[filename][0][scene_idx])
        assert 0 <= start <= stop, f"{filename}: invalid scene bounds {start}-{stop}"

        if start < 0 or stop < start:
            raise ValueError(f"Invalid scene bounds for {filename}: {start}, {stop}")

        frame_count = stop - start
        frame_bytes = width * height * 3

        # Stream single frames unless fine_search needs a batch.
        batch_size = 1
        if use_fine_search:
            ram_bytes = float(config["video_frame_ram_gb"]) * 1024**3
            if not math.isfinite(ram_bytes) or ram_bytes <= 0:
                raise ValueError("video_frame_ram_gb must be positive")

            # Conservative allowance for PIL storage and temporary copies.
            # This is an estimate, not a hard process-wide RAM limit.
            batch_size = max(
                1,
                min(frame_count, int(ram_bytes // (frame_bytes * 4))),
            )

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-ss",
            f"{start / fps:.12f}",
            "-noautorotate",
            "-i",
            video_path,
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-frames:v",
            str(frame_count),
            "-vsync",
            "0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]

        # Store stderr separately so a full stderr pipe cannot block decoding.
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=errors,
            )

            try:
                frames_read = 0

                while frames_read < frame_count:
                    frames = []

                    try:
                        wanted = min(batch_size, frame_count - frames_read)

                        for _ in range(wanted):
                            raw = process.stdout.read(frame_bytes)

                            if len(raw) != frame_bytes:
                                return_code = process.wait()
                                errors.seek(0)
                                detail = errors.read().decode(errors="replace")
                                raise RuntimeError(
                                    f"Decoding {filename} stopped after "
                                    f"{frames_read}/{frame_count} frames "
                                    f"(exit {return_code}).\n{detail}"
                                )

                            frames.append(Image.frombytes("RGB", (width, height), raw))
                            del raw
                            frames_read += 1

                        indexes = (
                            fine_search(frames)
                            if use_fine_search
                            else range(len(frames))
                        )

                        for index in indexes:
                            index = int(index)
                            if not 0 <= index < len(frames):
                                raise IndexError(
                                    "fine_search returned an invalid "
                                    f"frame index: {index}"
                                )
                            yield frames[index], fps, score

                    finally:
                        frames.clear()

                return_code = process.wait()
                if return_code:
                    errors.seek(0)
                    raise RuntimeError(
                        f"FFmpeg decoding failed for {filename}:\n"
                        + errors.read().decode(errors="replace")
                    )

            finally:
                if process.poll() is None:
                    process.kill()
                process.stdout.close()
                process.wait()


def export_matches(dataset_path, data, ranked_matches, output_path):
    output_fps = config["dataset_fps"]
    width, height = 1280, 720
    dataset_path = Path(dataset_path).resolve()

    fps_by_video = {}
    jobs = []

    for rank, (filename, scene_idx, score) in enumerate(ranked_matches):
        start, stop = map(int, data[filename][0][scene_idx])
        if not 0 <= start <= stop:
            raise ValueError(f"{filename}: invalid scene bounds {start}-{stop}")
        if start == stop:
            continue

        video_path = dataset_path / filename
        if filename not in fps_by_video:
            fps = float(read_video_metadata(str(video_path)).fps)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid FPS for {filename}: {fps}")
            fps_by_video[filename] = fps

        jobs.append((rank, video_path, start, stop, fps_by_video[filename], score))

    if not jobs:
        return 0

    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        workdir = Path(temp_dir)

        def encode_scene(job):
            rank, video_path, start, stop, fps, score = job
            label = f"scene_{rank:06d}.txt"
            clip = f"scene_{rank:06d}.mp4"
            (workdir / label).write_text(f"Similarity: {score:.4f}", encoding="utf-8")

            filters = (
                f"trim=end_frame={stop - start},setpts=PTS-STARTPTS,"
                f"fps={output_fps},"
                f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
                "force_divisible_by=2,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                f"drawtext=textfile={label}:x=7:y=7:fontsize=18:"
                "fontcolor=white:box=1:boxcolor=black:boxborderw=5"
            )

            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-nostdin", "-filter_threads", "1",
                    "-ss", f"{start / fps:.12f}", "-noautorotate",
                    "-threads:v", "1", "-i", str(video_path),
                    "-map", "0:v:0", "-an", "-vf", filters,
                    "-c:v", "libx264", "-threads:v", "1",
                    "-preset", "ultrafast", "-crf", "18",
                    "-pix_fmt", "yuv420p", clip,
                ],
                cwd=workdir,
                check=True,
            )
            return clip

        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            clips = list(pool.map(encode_scene, jobs))

        (workdir / "clips.txt").write_text(
            "".join(f"file '{clip}'\n" for clip in clips),
            encoding="utf-8",
        )
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-nostdin",
                "-f", "concat", "-i", "clips.txt",
                "-c", "copy", "joined.mp4",
            ],
            cwd=workdir,
            check=True,
        )
        (workdir / "joined.mp4").replace(output_path)

    return len(clips)


if __name__ == "__main__":
    main()
