from pathlib import Path
import sys
import json
import os
import numpy as np
import tempfile
import subprocess
from PIL import Image
from text_embed import text_embed
from coarse_search import coarse_search
from bisect import bisect_right
from fine_search import fine_search

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config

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

def __read_video_frames__(video_path):
    # Get the dimensions of the first video stream.
    result = subprocess.run([
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json",
        str(video_path),
    ], capture_output=True, text=True, check=True)

    stream = json.loads(result.stdout)["streams"][0]
    width = stream["width"]
    height = stream["height"]
    frame_size = width * height * 3

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-noautorotate",
        "-i", str(video_path),
        "-map", "0:v:0",
        "-fps_mode", "passthrough",
        "-c:v", "rawvideo",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "pipe:1",
    ]

    # Leave stderr inherited so errors are visible and cannot fill a pipe.
    process = subprocess.Popen(command, stdout=subprocess.PIPE)

    try:
        while True:
            # Pipe reads can be partial: collect exactly one frame.
            data = bytearray()
            while len(data) < frame_size:
                chunk = process.stdout.read(frame_size - len(data))
                if not chunk:
                    break
                data.extend(chunk)

            if not data:
                break

            if len(data) != frame_size:
                raise RuntimeError("FFmpeg returned an incomplete frame")

            yield Image.frombytes("RGB", (width, height), bytes(data))

        return_code = process.wait()

        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)

    finally:
        process.stdout.close()
        if process.poll() is None:
            process.kill()
        process.wait()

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

    all_matched_frames = []

    for file in os.listdir(directory):
        filename = os.fsdecode(file)

        if filename not in top_candidate_dict:
            continue

        video_path = os.path.join(dataset_path, filename)
        scene_index_list = data[filename][0]
        frames = list(__read_video_frames__(video_path))
        candidates = top_candidate_dict[filename]

        video_matches = {}

        for scene_idx in candidates:
            scene_idx = int(scene_idx)
            start, stop = map(int, scene_index_list[scene_idx])

            scene_frames = frames[start:stop + 1]
            local_matches = fine_search(scene_frames)

            original_matches = [
                start + int(frame_idx)
                for frame_idx in local_matches
            ]

            video_matches[scene_idx] = original_matches

            print(
                f"video {filename}, scene {scene_idx} "
                f"(frames {start}–{stop}), "
                f"matched original frames: {original_matches}"
            )

            all_matched_frames.extend(
                    frames[frame_idx].convert("RGB")
                    for frame_idx in original_matches
                    )

            print(f"video matches for {filename}: {video_matches}")

    if all_matched_frames:
        # Use one resolution for the entire output video.
        width, height = all_matched_frames[0].size
        output_path = Path.cwd() / "debug_all_matches.mp4"

        command = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                "-y",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "-video_size", f"{width}x{height}",
                "-framerate", "30",
                "-i", "pipe:0",
                "-an",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                str(output_path),
                ]

        process = subprocess.Popen(command, stdin=subprocess.PIPE)

        try:
            for frame in all_matched_frames:
                if frame.size != (width, height):
                    frame = frame.resize(
                            (width, height),
                            Image.Resampling.LANCZOS,
                            )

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
    else:
        print("No matched frames to export.")



    return 0


if __name__ == "__main__":
    main()
