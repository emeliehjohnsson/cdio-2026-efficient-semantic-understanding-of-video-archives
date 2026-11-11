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

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from Utils.read_video_frames import read_video_frame_batches, read_video_metadata

def __read_database__():
    database_path = config["json_database_path"]

    with open(database_path, "r") as fp:
        data = json.load(fp)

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
    directory = os.fsencode(dataset_path)

    query = input(f"{config['query_message']}: ")
    print(f"your query: {query}")
    textencoder = text_embed_init()

    text_embedding = textencoder.encode_query(query)

    data = __read_database__()

    stacked_embeddings = None
    ranges = []


    for file in os.listdir(directory):

        filename = os.fsdecode(file)

        video_embedding = data[filename][1]
        video_embedding = np.asarray([np.array(x, dtype=np.float32) for x in video_embedding], dtype=np.float32)

        start = 0 if stacked_embeddings is None else len(stacked_embeddings)

        end = start + len(video_embedding)

        if stacked_embeddings is None:
            stacked_embeddings = video_embedding
        else:
            stacked_embeddings = np.concatenate((stacked_embeddings, video_embedding), axis=0)
        ranges.append((start, end, filename))


    top_candidates, top_scores = coarse_search(stacked_embeddings, text_embedding, config["num_candidates_coarse_search"])

    if len(top_candidates) != len(top_scores):
        raise ValueError("Each candidate must have a corresponding similarity score")

    video_offsets = {filename: start for start, end, filename in ranges}

    ranked_matches = []

    for candidate, score in zip(top_candidates, top_scores):
        global_index = int(candidate)
        filename = __filename_from_index__(global_index, ranges)

        if filename is None:
            raise IndexError(f"Candidate index {global_index} is outside ranges")

        scene_idx = global_index - video_offsets[filename]
        ranked_matches.append((filename, scene_idx, float(score)))

    ranked_matches.sort(key=lambda match: match[2], reverse=True)

    for filename, scene_idx, score in ranked_matches:
        print(f"candidate from {filename}, scene {scene_idx}, " f"similarity {score:.4f}")

    __export_matches__(dataset_path, data, ranked_matches)

    return 0


def __matched_frames__( dataset_path, data, ranked_matches, use_fine_search=False):
    """Yield (frame, source FPS, similarity) in descending similarity order.

    Scene frame bounds are inclusive.
    """
    metadata_cache = {}

    for filename, scene_idx, score in ranked_matches:
        video_path = os.path.join(dataset_path, filename)

        if filename not in metadata_cache:
            metadata_cache[filename] = read_video_metadata(video_path)

        metadata = metadata_cache[filename]
        start, stop = map(int, data[filename][0][scene_idx])

        with closing(read_video_frame_batches( video_path, config["video_frame_ram_gb"], metadata)) as batches:
            for frame_start, frames in batches:
                try:
                    batch_stop = frame_start + len(frames) - 1

                    overlap_start = max(start, frame_start)
                    overlap_stop = min(stop, batch_stop)

                    if overlap_start <= overlap_stop:
                        local_start = overlap_start - frame_start
                        local_stop = overlap_stop - frame_start

                        if use_fine_search:
                            local_matches = fine_search(
                                frames[local_start:local_stop + 1]
                            )
                            frame_indexes = (
                                local_start + int(index)
                                for index in local_matches
                            )
                        else:
                            frame_indexes = range(
                                local_start, local_stop + 1
                            )

                        for index in frame_indexes:
                            yield frames[index], metadata.fps, score
                finally:
                    frames.clear()

                if batch_stop >= stop:
                    break


def __export_matches__(dataset_path, data, ranked_matches):
    """Export scenes in similarity order, with similarity labels."""
    with closing(__matched_frames__(dataset_path, data, ranked_matches)) as matches:
        first_match = next(matches, None)
        if first_match is None:
            print("No matched frames to export.")
            return

        first_frame, fps, _ = first_match
        width, height = first_frame.size
        output_path = Path.cwd() / "debug_all_matches.mp4"

        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-video_size", f"{width}x{height}",
            "-framerate", str(fps),
            "-i", "pipe:0", "-an",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(output_path),
        ]

        process = subprocess.Popen(command, stdin=subprocess.PIPE)

        try:
            for frame, _, score in chain((first_match,), matches):
                if frame.size != (width, height):
                    frame = frame.resize(
                        (width, height), Image.Resampling.BILINEAR
                    )

                # Convert to a separate image before drawing the label.
                frame = frame.convert("RGB")
                draw = ImageDraw.Draw(frame)

                label = f"Similarity: {score:.4f}"
                text_position = (12, 12)
                left, top, right, bottom = draw.textbbox(text_position, label)

                draw.rectangle((left - 5, top - 5, right + 5, bottom + 5), fill="black",)
                draw.text(text_position, label, fill="white")

                process.stdin.write(frame.tobytes())

            process.stdin.close()
            return_code = process.wait()

            if return_code != 0:
                raise subprocess.CalledProcessError(return_code, command)
        finally:
            if not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                process.kill()
            process.wait()

        print(f"Saved all matches to: {output_path}")

if __name__ == "__main__":
    main()
