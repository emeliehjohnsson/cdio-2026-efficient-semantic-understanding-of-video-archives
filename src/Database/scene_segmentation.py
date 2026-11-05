from PIL import Image

def scene_segmentation(shot_boundaries: list[tuple[int, int]], frames: list[Image.Image]) -> list[tuple[int, int]]:
    """
    Semantic scene segmentation. Currently optional and by default not used, if added after SBD is improved it must be adjusted,
    right now it is hardcoded for the naive SBD.

    Input:
        - shot_boundaries: list of tuples of (start, end) frame indexes for shot boundaries.
        - frames: ordered list of frames from a video.

    Output:
        - scene segmentation: list of tuples of (start, end) frame indexes for scene boundaries, frames in a scene share semantic meaning.
    """
    scenes = [(start, min(start + 44, len(frames) - 1))
              for start in range(0, len(frames), 45)]

    print(f"Detected {len(scenes)} scenes")

    return scenes

