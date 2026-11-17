from pathlib import Path
import sys
from abc import ABC, abstractmethod

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from PIL import Image
from scenedetect import ContentDetector, FrameTimecode
import cv2
import numpy as np
import logging
from tqdm import tqdm
from time import perf_counter

logger = logging.getLogger(__name__)


class SBD(ABC):
    @abstractmethod
    def SBD(self, frames: list[Image.Image]) -> list[tuple[int, int]]:
        pass


class NaiveSBD(SBD):

    def SBD(self, frames: list[Image.Image]) -> list[tuple[int, int]]:
        """
        Performs shot boundary detection in an ordered list of input frames, ie. splits into physical cuts / transitions,
        this is done by just setting every 30 frames to one shot.

        Input:
            - frames, ordered list of frames.

        Output: 
            - list of tuples containing start and end frame of shots.

        """
        n = len(frames)
        assert n > 0, "naive SBD received an empty frame list"
        shots = [(start, min(start + 29, len(frames) - 1))
                for start in range(0, len(frames), 30)]
        logger.debug("Naive SBD: %d frames split into %d shots of up to 30 frames", len(frames), len(shots))

        return shots


class PysceneSBD(SBD):

    def SBD(self, frames: list[Image.Image]) -> list[tuple[int, int]]:
        
        """
        Performs shot boundary detection in an ordered list of input frames, ie. splits into physical cuts / transitions.
        it is done using the pyscenedetect library

        Input:
            - frames, ordered list of frames.

        Output:
            - list of tuples containing inclusive start and end frame indexes of shots.

        """

        if not frames:
            logger.warning("Func pyscene received no frames, return empty shots")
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
            #print(f"cuts = {cuts}")
            # tqdm.write prints above any active progress bars so that the print doesn't destroy the progress bars.
            tqdm.write(f"cuts = {cuts}")

        cut_indices = sorted({cut.get_frames() for cut in cuts if 0 < cut.get_frames() < len(frames)})
        assert all(isinstance(c, int) for c in cut_indices), "Cut indices must be ints"

        boundaries = [0, *cut_indices, len(frames)]

        ret = [(start, stop - 1) for start, stop in zip(boundaries[:-1], boundaries[1:])]
        logger.info("Pyscene: %d shots, shot length: min:%d mean:%.1f max:%d frames", len(ret), min(lengths), np.mean(lengths), max(lengths))

        return ret

def SBD_init() -> SBD:
    if config["SBD"]["method"] == "placeholder":
        SBD_model = NaiveSBD()
        logger.info("SBD finished with %d shots in %.1fsec", len(shots), perf_counter() - start)
        return SBD_model
    else:
        SBD_model = PysceneSBD()
        logger.warning("Unknown SBD method %r, using pyscene instead", method)
        logger.info("SBD finished with %d shots in %.1fsec", len(shots), perf_counter() - start)
        return SBD_model
