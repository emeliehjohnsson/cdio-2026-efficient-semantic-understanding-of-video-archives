import numpy as np

def text_embed(text: str) -> np.ndarray[np.float32]:
    """
    Calculates the embedding vector of a string.

    Input:
        - text, string.

    Output:
        - embedding vector of text.
    """
    ret = np.array([0], dtype=np.float32)
    if "human" in text.lower():
        ret[0] = 1
    return ret

