from pathlib import Path
import sys
import json
import os
import numpy as np
import subprocess
from itertools import chain
from contextlib import closing
from PIL import Image
from text_embed import text_embed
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

    query = input(f"{config["query_message"]}: ")
    print(f"your query: {query}")
    text_embedding = text_embed(query)
    print(f"text embedding = {text_embedding}")

    data = __read_database__()

    print(f"read {data}")
    stacked_embeddings = None
    ranges = []

    for file in os.listdir(directory):

        filename = os.fsdecode(file)

        video_embedding = data[filename][1]
        print(f"video embedding for {filename} = {video_embedding}")
        video_embedding = np.asarray([np.array(x, dtype=np.float32) for x in video_embedding], dtype=np.float32)

        start = 0 if stacked_embeddings is None else len(stacked_embeddings)

        end = start + len(video_embedding)

        if stacked_embeddings is None:
            stacked_embeddings = video_embedding
        else:
            stacked_embeddings = np.concatenate(
                (stacked_embeddings, video_embedding),
                axis=0
            )
        ranges.append((start, end, filename))


    print(f"stacked embeddings = {stacked_embeddings}")
    print(f"ranges = {ranges}")
    print(f"index 5 is in video {__filename_from_index__(5, ranges)}")
    print(f"index 12 is in video {__filename_from_index__(12, ranges)}")

    top_candidates = coarse_search(stacked_embeddings, text_embedding, config["num_candidates_coarse_search"])

    print(f"top candidates: {top_candidates}")

    video_offsets = {filename: start for start, end, filename in ranges}

    top_candidate_dict = {}

    for candidate in top_candidates:
        global_index = int(candidate)
        filename = __filename_from_index__(global_index, ranges)

        if filename is None:
            raise IndexError(f"Candidate index {global_index} is outside ranges")

        local_index = global_index - video_offsets[filename]

        top_candidate_dict.setdefault(filename, []).append(local_index)

        print( f"candidate {global_index}, " f"from {filename}, local scene {local_index}")

    __export_matches__(dataset_path, data, top_candidate_dict)
    return 0


def __matched_frames__(dataset_path, data, top_candidate_dict):
    """Yield (processed RGB frame, source FPS) for matches, keeping one batch in RAM.

    Candidate scene ranges and reported match indexes are inclusive and relative
    to the original video. Scenes crossing batches are searched in consecutive
    pieces; fine_search currently evaluates each frame independently.
    """
    for filename in os.listdir(dataset_path):
        if filename not in top_candidate_dict:
            continue

        video_path = os.path.join(dataset_path, filename)
        metadata = read_video_metadata(video_path)
        scene_index_list = data[filename][0]
        candidates = sorted(
            (int(index) for index in top_candidate_dict[filename]),
            key=lambda index: scene_index_list[index][0],
        )
        video_matches = {index: [] for index in candidates}

        with closing(read_video_frame_batches(
            video_path, config["video_frame_ram_gb"], metadata
        )) as batches:
            for frame_start, frames in batches:
                try:
                    batch_stop = frame_start + len(frames) - 1
                    for scene_idx in candidates:
                        start, stop = map(int, scene_index_list[scene_idx])
                        overlap_start = max(start, frame_start)
                        overlap_stop = min(stop, batch_stop)
                        if overlap_start > overlap_stop:
                            continue

                        local_start = overlap_start - frame_start
                        local_stop = overlap_stop - frame_start
                        local_matches = fine_search(frames[local_start:local_stop + 1])
                        original_matches = [overlap_start + int(i) for i in local_matches]
                        video_matches[scene_idx].extend(original_matches)
                        for frame_idx in original_matches:
                            yield frames[frame_idx - frame_start], metadata.fps
                finally:
                    frames.clear()

        for scene_idx, matches in video_matches.items():
            start, stop = scene_index_list[scene_idx]
            print(
                f"video {filename}, scene {scene_idx} "
                f"(frames {start}–{stop}), matched original frames: {matches}"
            )
        print(f"video matches for {filename}: {video_matches}")


def __export_matches__(dataset_path, data, top_candidate_dict):
    """Stream matches into a debug MP4 using the first matching video's size/FPS."""
    with closing(__matched_frames__(dataset_path, data, top_candidate_dict)) as matches:
        first_match = next(matches, None)
        if first_match is None:
            print("No matched frames to export.")
            return

        first_frame, fps = first_match
        width, height = first_frame.size
        output_path = Path.cwd() / "debug_all_matches.mp4"
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps),
            "-i", "pipe:0", "-an",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(output_path),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for frame, _ in chain((first_match,), matches):
                # Only the combined debug export needs a common resolution.
                if frame.size != (width, height):
                    frame = frame.resize((width, height), Image.Resampling.LANCZOS)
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
