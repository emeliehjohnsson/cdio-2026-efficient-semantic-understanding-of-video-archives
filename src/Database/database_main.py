from pathlib import Path
import sys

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

    with open(config["json_database_path"], "w+", encoding="utf-8") as fp:
        json.dump(database, fp, default=serialize_numpy)


def __boundary_detection(frames: list[Image.Image], SBD_model: SBD) -> list[tuple[int, int]]:
    shot_index_list = SBD_model.SBD(frames)
    if config["do_semantic_scene_segmentation"]:
        scene_index_list = scene_segmentation(shot_index_list, frames)
        return scene_index_list
    return shot_index_list

def main():
    database_path = config["database_path"]
    directory = os.fsencode(database_path)

    np.random.seed(config["seed"])

    database = {}

    scene_embedding_model = embed_scene_init()
    SBD_model = SBD_init()

    dataset_dir = [os.listdir(directory)[0]]
    if not config["debug"]:
        dataset_dir = os.listdir(directory)
        
    for file in dataset_dir:
        filename = os.fsdecode(file)
        database[filename] = __init_database_element__()

        video_path = os.path.join(database_path, filename)

        scene_index_list = []
        scene_embeddings = []
        with closing(read_video_frame_batches( video_path, config["video_frame_ram_gb"])) as batches:
            for frame_start, frames in batches:
                try:
                    boundaries = __boundary_detection(frames, SBD_model)
                    embeddings = scene_embedding_model.encode_video(boundaries, frames)
                    # Modules use batch-local indexes; the database stores original indexes.
                    scene_index_list.extend(
                        (frame_start + start, frame_start + stop)
                        for start, stop in boundaries
                    )
                    scene_embeddings.extend(embeddings)
                finally:
                    # Release this batch before the decoder builds the next one.
                    frames.clear()
        database[filename] = (scene_index_list, scene_embeddings)

    __write_database__(database)

    return


if __name__ == "__main__":
    main()
