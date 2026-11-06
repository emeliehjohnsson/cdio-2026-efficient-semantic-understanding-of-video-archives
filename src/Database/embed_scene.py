from PIL import Image
import numpy as np

def embed_scene(boundaries: list[tuple[int, int]], frames: list[Image.Image]) -> list[np.ndarray]:
    """
    Calculates scene embeddings form ordered list of frames with detected boundaries.

    Input: 
        - boundaries, list of tuples containing start and end frame indexes for boundaries (shot or scene boundaries).
        - frames, ordered list of frames.

    Output:
        - list of scene embeddings, each embedding is an ndarray of length embedding_length of floats.
    """
    scene_embeddings = []
    for scene_boundary in boundaries:
        middle_index = int((scene_boundary[1] + scene_boundary[0]) / 2)
        middle_frame = frames[middle_index]
        width, height = middle_frame.size

        left_col_middle_square = int(width / 2)
        top_row_middle_square = int(height / 2)

        tl_pixel = middle_frame.getpixel((left_col_middle_square, top_row_middle_square))
        tr_pixel = middle_frame.getpixel((left_col_middle_square + 1, top_row_middle_square))

        bl_pixel = middle_frame.getpixel((left_col_middle_square, top_row_middle_square + 1))
        br_pixel = middle_frame.getpixel((left_col_middle_square + 1, top_row_middle_square + 1))

        sum_r = tl_pixel[0] + tr_pixel[0] + bl_pixel[0] + br_pixel[0]
        sum_g = tl_pixel[1] + tr_pixel[1] + bl_pixel[1] + br_pixel[1]
        sum_b = tl_pixel[2] + tr_pixel[2] + bl_pixel[2] + br_pixel[2]

        if sum_g * 0.8 > sum_r and sum_g * 0.8 > sum_b:
            scene_embeddings.append(np.array([np.random.uniform(0.5, 0.99)]))
        else:
            scene_embeddings.append(np.array([0]))
        
    return scene_embeddings
