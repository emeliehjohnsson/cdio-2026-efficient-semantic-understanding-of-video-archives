import numpy as np
from PIL import Image

def fine_search(video_frames: list[Image.Image]) -> list[int]:
    """
    Performs frame by frame search, current implementation does not use the query (will change)

    Input: 
        - video_frames, ordered list of frames to do fine search in.

    Output:
        - list of indexes of matching frames.
    """
    if not video_frames:
        print("No video frames provided.")
        return []

    frames = np.asarray([
        np.asarray(frame.convert("RGB")) for frame in video_frames
    ])

    height, width = frames.shape[1:3]
    x, y = width // 2, height // 2

    center = frames[:, y:y+2, x:x+2, :]

    sum_r = center[..., 0].sum(axis=(1, 2))
    sum_g = center[..., 1].sum(axis=(1, 2))
    sum_b = center[..., 2].sum(axis=(1, 2))

    mask = (sum_g * 0.8 > sum_r) & (sum_g * 0.8 > sum_b)
    matches = np.flatnonzero(mask).tolist()

    return matches
