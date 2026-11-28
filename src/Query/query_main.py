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

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from Utils.read_video_frames import read_video_frame_batches, read_video_metadata

logger = logging.getLogger(__name__)


logging.basicConfig(filename=config["logging_path"],
                     level=logging.INFO,
                     format='%(asctime)s %(levelname)s [%(name)s]: %(message)s',
                     filemode='w') # 'a' adds to file, 'w' overwrites



def __read_database__():
    logger.info(f"Reading database from {config["json_database_path"]}")

    database_path = config["json_database_path"]
    assert os.path.isfile(database_path), f"Database file not found: {database_path}"
    with open(database_path, "r") as fp:
        data = json.load(fp)

    assert len(data) > 0, f"Database is empty: {database_path}"
    return data


def __filename_from_index__(index: int, ranges: tuple[int, int, str]) -> str:
    i = bisect_right(ranges, (index, float("inf"), "")) - 1

    if i >= 0:
        start, end, filename = ranges[i]
        if start <= index < end:
            return filename

    return None


def main():
    dataset_path = config["database_path"]
    assert os.path.isdir(dataset_path), f"Path to database not found: {dataset_path}"
    directory = os.fsencode(dataset_path)

    textencoder = text_embed_init()
    data = __read_database__()

    query = input(f"{config["query_message"]}: ")
    assert len(query) > 0, "Query must not be empty"
    print(f"your query: {query}")

    text_embedding = textencoder.encode_query(query)

    started_at = perf_counter()
    stacked_embeddings = None
    embedding_blocks = []
    ranges = []
    offset = 0


    data_dir = [os.listdir(directory)[1]]
    if not config["debug"]:
        data_dir = os.listdir(directory)

    for file in data_dir:
        filename = os.fsdecode(file)
        if filename.startswith("._") or not filename.lower().endswith(".mp4"):
            continue

        assert filename in data, f"{filename} was not found in the database"

        embeddings = np.asarray(data[filename][1], dtype=np.float32)
        if len(embeddings) == 0:
            continue

        end = offset + len(embeddings)
        embedding_blocks.append(embeddings)
        ranges.append((offset, end, filename))
        offset = end

    if not embedding_blocks:
        logger.info("No scene embeddings to search")
        return

    stacked_embeddings = np.concatenate(embedding_blocks, axis=0)
    logger.info(
        "Stacked %d embeddings from %d videos in %.1fs",
        offset,
        len(ranges),
        perf_counter() - started_at,
    )

    started_at = perf_counter()

    top_candidates, top_scores = coarse_search(
        stacked_embeddings, text_embedding, config["num_candidates_coarse_search"]
    )

    if len(top_candidates) != len(top_scores):
        raise ValueError("Each candidate must have a corresponding similarity score")

    logger.info(
        "Coarse search found %d candidates in %.1fs",
        len(top_candidates),
        perf_counter() - started_at,
    )

    started_at = perf_counter()
    video_offsets = {filename: start for start, end, filename in ranges}
    ranked_matches = []

    for candidate, score in zip(top_candidates, top_scores):
        global_index = int(candidate)
        filename = __filename_from_index__(global_index, ranges)

        if filename is None:
            raise IndexError(f"Candidate index {global_index} is outside ranges")

        scene_idx = global_index - video_offsets[filename]
        ranked_matches.append((filename, scene_idx, float(score)))

    logger.info(
        "Mapped %d global indices to video scenes in %.1fs",
        len(ranked_matches),
        perf_counter() - started_at,
    )

    ranked_matches.sort(key=lambda match: match[2], reverse=True)

    for filename, scene_idx, score in ranked_matches:
        logger.info("candidate from %s, scene %d, similarity score %.4f\n", filename,
                    scene_idx, score)

    start_at = perf_counter()
    __export_matches__(dataset_path, data, ranked_matches)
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


def __export_matches__(dataset_path, data, ranked_matches):
    """Stream ranked scenes into one MP4 without buffering whole videos."""
    with closing(__matched_frames__(dataset_path, data, ranked_matches)) as matches:
        first_match = next(matches, None)
        if first_match is None:
            print("No matched frames to export.")
            return

        first_frame, _, _ = first_match
        output_fps = config["dataset_fps"]
        width, height = first_frame.size
        output_path = Path.cwd() / "debug_all_matches.mp4"

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(output_fps),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]

        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        previous_label = None
        label_image = None
        frame_count = 0

        output_position = Fraction(0)
        half_frame = Fraction(1, 2)

        try:
            for frame, source_fps, score in chain((first_match,), matches):
                source_rate = Fraction(str(source_fps)).limit_denominator(100_000)
                output_position += output_fps / source_rate
                target_count = int(output_position + half_frame)
                copies = target_count - frame_count

                if copies == 0:
                    continue

                if frame.size != (width, height):
                    frame = frame.resize((width, height), Image.Resampling.BILINEAR)

                if frame.mode != "RGB":
                    frame = frame.convert("RGB")

                # Render the label once per score, rather than every frame.
                label = f"Similarity: {score:.4f}"
                if label != previous_label:
                    probe = ImageDraw.Draw(frame)
                    left, top, right, bottom = probe.textbbox((0, 0), label)

                    label_image = Image.new(
                        "RGB",
                        (right - left + 10, bottom - top + 10),
                        "black",
                    )
                    ImageDraw.Draw(label_image).text(
                        (5 - left, 5 - top),
                        label,
                        fill="white",
                    )
                    previous_label = label

                frame.paste(label_image, (7, 7))
                process.stdin.write(frame.tobytes())
                frame_count += 1

            process.stdin.close()
            return_code = process.wait()

            if return_code:
                raise subprocess.CalledProcessError(return_code, command)

        finally:
            # Kill before closing the pipe on failure, avoiding a blocked
            # flush if the encoder is no longer consuming input.
            if process.poll() is None:
                logger.info("process.poll() is None")
                process.kill()
            try:
                if not process.stdin.closed:
                    process.stdin.close()
            finally:
                process.wait()

        print(f"Saved {frame_count} frames to: {output_path}")


if __name__ == "__main__":
    main()
