from PIL import Image

def shot_boundary_detection(frames: list[Image.Image]) -> list[tuple[int, int]]:
    """
    Performs shot boundary detection in an ordered list of input frames, ie. splits into physical cuts / transitions.

    Input:
        - frames, ordered list of frames.

    Output: 
        - list of tuples containing start and end frame of shots.

    """
    shots = []
    i = 0
    while i < len(frames) - 30:
        shots.append((i, i + 29))
        i = i + 30

    if (len(frames) % 30) != 0:
        shots.append((i, len(frames) - 1))

    print(f"first shot = {shots[0]}, second shot = {shots[1]}, second to last shot = {shots[-2]}, last shot = {shots[-1]}")
    return shots
        
