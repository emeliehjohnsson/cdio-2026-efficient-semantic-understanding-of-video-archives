import numpy as np

def coarse_search(video_embedding: np.ndarray[np.ndarray[np.float32]], text_embedding: np.ndarray[np.float32],
                  num_candidates: int) -> np.ndarray[int]:
    """
    Searches the databaese of scene embeddings by cosine similarity, returns the top num_candidates matches.

    Input: 
        - video_embedding, matrix (N, embedding_len) embeddings for N boundaries in a video.
        - text_embedding, matrix (1, embedding_len) text embedding of a query.
        - num_candidates, the top num_candidates to return.
    Output:
        - top_candidates, the indexes of top candidates. 

    """
    cosine_sim = video_embedding @ text_embedding.transpose()
    print(f"cosine sim = {cosine_sim}")
    ind = np.argpartition(cosine_sim, -num_candidates)[-num_candidates:]
    top_candidates = ind[np.argsort(cosine_sim[ind])][::-1]
    return top_candidates
