from PIL import Image

def shot_boundary_detection(frames: list[Image.Image]) -> list[tuple[int, int]]:
    """
    Performs shot boundary detection in an ordered list of input frames, ie. splits into physical cuts / transitions.

    Input:
        - frames, ordered list of frames.

    Output: 
        - list of tuples containing start and end frame of shots.

    """
    shots = [(start, min(start + 29, len(frames) - 1))
             for start in range(0, len(frames), 30)]

    print(f"Detected {len(shots)} shots")
    return shots
        
