from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from PIL import Image
from scenedetect import ContentDetector, FrameTimecode
import cv2
import numpy as np

"""
    This could be implemented using some interface thingy but this is simpler. 
    abstract interface thing would use some class SBD that has:

    @abstractmethod 
    def SBD(self, frames: list[Image.Image]) -> list[tuple[int, int]]:
        pass

    but this is just makes it more confusing for this simple use case, this might be added
    if a NN SBD is added, see embed_query for inspiration.
"""

def __placeholder_SBD(frames: list[Image.Image]) -> list[tuple[int, int]]:
    """
    Performs shot boundary detection in an ordered list of input frames, ie. splits into physical cuts / transitions,
    this is done by just setting every 30 frames to one shot.

    Input:
        - frames, ordered list of frames.

    Output: 
        - list of tuples containing start and end frame of shots.

    """
    shots = [(start, min(start + 29, len(frames) - 1))
             for start in range(0, len(frames), 30)]

    return shots

def __naive_SBD(frames: list[Image.Image]) -> list[tuple[int, int]]:
    """
    Performs shot boundary detection in an ordered list of input frames, ie. splits into physical cuts / transitions,
    this is done by just setting every config["SBD"]["naive"]["interval"]s to a separate shot.

    Input:
        - frames, ordered list of frames.

    Output: 
        - list of tuples containing start and end frame of shots.

    """
    samplerate = config["SBD"]["naive"]["interval"]
    fps = (config["dataset_fps"])
    offset = samplerate * fps
    shots = [(start, min(start + offset, len(frames) - 1)) for start in range(0, len(frames), offset)]

    return shots


def __pyscene_SBD(frames: list[Image.Image]) -> list[tuple[int, int]]:
    """
    Performs shot boundary detection in an ordered list of input frames, ie. splits into physical cuts / transitions.
    it is done using the pyscenedetect library

    Input:
        - frames, ordered list of frames.

    Output:
        - list of tuples containing inclusive start and end frame indexes of shots.

    """

    if not frames:
        return []

    # Each batch restarts frame indexes at zero, so detector state must restart too.
    detector = ContentDetector(
        threshold=config["SBD"]["pyscene"]["threshold"],
        min_scene_len=config["SBD"]["pyscene"]["min_scene_len"])

    last_timecode = None
    cuts = []

    # mp4s are already decoded into images, process frame by frame.
    for i, frame in enumerate(frames):
        np_frame = cv2.cvtColor(np.asarray(frame.convert("RGB")), cv2.COLOR_RGB2BGR)

        last_timecode = FrameTimecode(i, fps=config["dataset_fps"])
        cuts.extend(detector.process_frame(last_timecode, np_frame))

    if last_timecode is not None:
        cuts.extend(detector.post_process(last_timecode))

    if config["debug"]:
        print(f"cuts = {cuts}")

    cut_indices = sorted({cut.get_frames() for cut in cuts if 0 < cut.get_frames() < len(frames)})

    boundaries = [0, *cut_indices, len(frames)]

    ret = [(start, stop - 1) for start, stop in zip(boundaries[:-1], boundaries[1:])]

    return ret


def shot_boundary_detection(frames: list[Image.Image], method: str) -> list[tuple[int, int]]:
    if method == "placeholder":
        return __placeholder_SBD(frames)
    elif method == "pyscene":
        return __pyscene_SBD(frames)
    else:
        return __pyscene_SBD(frames)
