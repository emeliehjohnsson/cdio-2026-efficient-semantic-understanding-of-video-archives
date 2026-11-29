from pathlib import Path
import sys
from abc import ABC, abstractmethod

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import config
from PIL import Image
from scenedetect import ContentDetector, FrameTimecode, AdaptiveDetector
import cv2
import numpy as np
import logging
from tqdm import tqdm
import torch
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
            min_scene_len=config["SBD"]["pyscene"]["min_scene_len"],
        )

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
        # stop - 1 so the end is inclusive like the other SBD methods
        return [(start, stop - 1) for start, stop in zip(boundaries[:-1], boundaries[1:])]

from functools import lru_cache

@lru_cache(maxsize=1)
def _load_transnetv2():
   
    from transnetv2_pytorch import TransNetV2

    cfg = config["SBD"]["transnetv2"]
    device = cfg["device"]
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    model = TransNetV2()
    model.load_state_dict(torch.load(cfg["weights"], map_location="cpu", weights_only=True))
    model.eval().to(device)
    return model


class TransNetV2SBD(SBD):
    def SBD(self, frames: list[Image.Image]) -> list[tuple[int, int]]:
        """
        Shot boundary detection with TransNet V2. Returns inclusive (start, end)
        frame indexes of shots.
        """
        if not frames:
            return []

        cfg = config["SBD"]["transnetv2"]
        model = _load_transnetv2()

        # TransNet V2 expects 48x27 RGB uint8 input, shape (N, 27, 48, 3).
        small = np.stack([
            np.asarray(f.convert("RGB").resize((48, 27), Image.BILINEAR), dtype=np.uint8)
            for f in frames
        ])

        device = next(model.parameters()).device
        small_t = torch.from_numpy(small).to(device)   # (N, 27, 48, 3) uint8

        single_frame_pred, _ = model.predict_frames(small_t)
        if hasattr(single_frame_pred, "detach"):
            single_frame_pred = single_frame_pred.detach().cpu().numpy()
        single_frame_pred = np.asarray(single_frame_pred).reshape(-1)
        binary = (single_frame_pred > cfg["threshold"]).astype(np.uint8)

        scenes = []
        t, t_prev, start = -1, 0, 0
        for i, t in enumerate(binary):
            if t_prev == 1 and t == 0:
                start = i
            if t_prev == 0 and t == 1 and i != 0:
                scenes.append([start, i])
            t_prev = t
        if t == 0:
            scenes.append([start, len(binary) - 1])

        if not scenes:
            return [(0, len(binary) - 1)]

        if cfg.get("fill_gaps", True):
            for k in range(len(scenes) - 1):
                scenes[k][1] = scenes[k + 1][0] - 1
            scenes[0][0] = 0
            scenes[-1][1] = len(binary) - 1

        # A transition ending on the last frame leaves a one frame shot (start == end),
        # which the rest of the pipeline rejects, so merge it into the previous shot.
        ret = []
        for s, e in scenes:
            if e <= s and ret:
                ret[-1] = (ret[-1][0], int(e))
            else:
                ret.append((int(s), int(e)))

        if config["debug"]:
            tqdm.write(f"transnetv2 scenes = {ret}")

        return ret
    

class PysceneIntensitySBD(SBD):
    def SBD(self, frames: list[Image.Image]) -> list[tuple[int, int]]:
        """
        Shot boundary detection using PySceneDetect, scoring only the
        intensity (luma) change between consecutive frames.
        """

        assert isinstance(frames, (list, tuple)), (f"frames must be a list of PIL images, got {type(frames).__name__}")

        if not frames:
            logger.warning("PysceneIntensitySBD called with no frames: returning []")
            return []

        assert all(isinstance(f, Image.Image) for f in frames), ("all frames must be Image.Image")
        cfg = config["SBD"]["pyscene_intensity"]
        resize = cfg["resize"]

        logger.info(
            "Starting intensity SBD on %d frames (adaptive=%s, resize=%s, min_scene_len=%s)",
            len(frames),
            cfg["adaptive"],
            resize,
            cfg["min_scene_len"],
        )

        if cfg["adaptive"]:
            logger.debug("Using AdaptiveDetector (adaptive_threshold=%s, window_width=%s, min_content_val=%s)", cfg["adaptive_threshold"], cfg["window_width"], cfg["min_content_val"],)
            detector = AdaptiveDetector(
                adaptive_threshold=cfg["adaptive_threshold"],
                min_scene_len=cfg["min_scene_len"],
                window_width=cfg["window_width"],
                min_content_val=cfg["min_content_val"],
                luma_only=True,
            )
        else:
            logger.debug("Using fault (threshold=%s)", cfg["threshold"])
            detector = ContentDetector(
                threshold=cfg["threshold"],
                min_scene_len=cfg["min_scene_len"],
                luma_only=True,
            )

        cuts = []
        last_timecode = None

        for i, frame in enumerate(frames):
            # Manual frame feeding means no automatic downscaling, so do it here.
            small = frame.convert("RGB").resize(resize, Image.BILINEAR)
            np_frame = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2BGR)

            last_timecode = FrameTimecode(i, fps=config["dataset_fps"])
            cuts.extend(detector.process_frame(last_timecode, np_frame))

        assert last_timecode is not None, "no frames were processed"
        cuts.extend(detector.post_process(last_timecode))

        cut_indices = sorted(
            {c.get_frames() for c in cuts if 0 < c.get_frames() < len(frames)}
        )

        if config["debug"]:
            print(f"pyscene intensity cuts = {cut_indices}")

        boundaries = [0, *cut_indices, len(frames)]
        # stop - 1 so the end is inclusive like the other SBD methods
        return [(start, stop - 1) for start, stop in zip(boundaries[:-1], boundaries[1:])]

def SBD_init() -> SBD:
    method = config["SBD"]["method"]
    logger.info("Using SBD method %r", method)
    if method == "placeholder":
        return NaiveSBD()
    elif method == "pyscene":
        return PysceneSBD()
    elif method == "pyscene_intensity":
        return PysceneIntensitySBD()
    elif method == "transnetv2":
        return TransNetV2SBD()
    else:
        logger.warning("Unknown SBD method %r, using pyscene instead", method)
        return PysceneSBD()
