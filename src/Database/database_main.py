from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config  import config
import os
import numpy as np
import subprocess
import tempfile
from pathlib import Path
from PIL import Image
import json
from SBD import shot_boundary_detection
from scene_segmentation import scene_segmentation
from embed_scene import embed_scene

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

    with open(config["json_database_path"], "w", encoding="utf-8") as fp:
        json.dump(database, fp, default=serialize_numpy)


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

def __boundary_detection(frames: list[Image.Image]) -> list[tuple[int, int]]:
    shot_index_list = shot_boundary_detection(frames)
    if config["do_semantic_scene_segmentation"]:
        scene_index_list = scene_segmentation(shot_index_list, frames)
        return scene_index_list
    return shot_index_list

def main():
    database_path = config["database_path"]
    directory = os.fsencode(database_path)

    np.random.seed(config["seed"])

    database = {}

    for file in os.listdir(directory):
        filename = os.fsdecode(file)
        database[filename] = __init_database_element__()

        video_path = os.path.join(database_path, filename)

        frames = list(__read_video_frames__(video_path))

        scene_index_list = __boundary_detection(frames)
        scene_embeddings = embed_scene(scene_index_list, frames)
        database[filename] = (scene_index_list, scene_embeddings)

    print(f"database = {database}")

    __write_database__(database)

    return


if __name__ == "__main__":
    main()
