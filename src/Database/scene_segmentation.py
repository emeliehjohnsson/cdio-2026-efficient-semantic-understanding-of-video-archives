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
    scenes = []
    i = 0
    while i < len(frames) - 45:
        scenes.append((i, i + 44))
        i = i + 45

    if (len(frames) % 45) != 0:
        scenes.append((i, len(frames) - 1))

    print(f"first shot = {scenes[0]}, second shot = {scenes[1]}, second to last shot = {scenes[-2]}, last shot = {scenes[-1]}")

    return scenes

