# Face detection plan

Upload some photos of a person together with a name and get back the shots (in a database) where that person appears. Later also combine it with text search if time allows for it, e.g. "Anna on a beach".

## Why a separate face model and not the PE that exists

To find a *specific* person we need a model trained to tell people apart. Face recognition models like ArcFace are trained exactly for that. The same person gives similar embeddings even with different light, angle or age and this also seems to work for people the model has never seen. This means that no training is needed and adding a person later only means storing a few embeddings.

We will use **InsightFace** because it does all steps in one call (find the face, align it, embed it). The ArcFace model is a standard baseline that's easy to cite and it has a cheap and an bigger and more accurate model (`buffalo_s` / `buffalo_l`). 

## What have been done

Detecting faces (#80) and linking them to shots (#76) is done. For each video:

1. `face_index_main.py` reads the shots of the video from `database.json` (made by `database_main.py`). Videos that are not in `database.json` are skipped.
2. `read_sampled_video_frames` decodes every `sample_every_n_frames`-th frame with ffmpeg, at **full resolution** compared to the normal pipeline that squashes frames to 256x256 (too small to detect/embed faces).
3. `InsightFaceEncoder.detect_and_embed` finds all faces in the frame and returns a box, a confidence score and a 512 number embedding for each face. Basically does everything.
4. Faces with a score below `min_det_score` or a box side shorter than `min_face_size` pixels are thrown away.
5. Each kept face gets the index of the shot its frame is in.
6. Everything is saved to `config["face"]["output_dir"]`:
   - `faces.npy`: one row of 512 numbers per face
   - `faces_meta.json`: per face, which video, which shot, which frame, the box and the score

We take every n-th frame (1 fps) and not a few frames per shot, so faces in long shots aren't missed. Shots shorter than `sample_every_n_frames` can get no sampled frame and then have no faces.

**The `shot` value is the position in the shot list in `database.json`.** If `database_main.py` is rerun (for example with another SBD method) the shots change, so `face_index_main.py` has to be rerun too.

We have **not** matched faces to a person yet (#77).

The expensive parts seems like decoding the video and running the detector over the whole frame so embedding a face should be cheap afterwards we find something. 

**Note that the detector and the embedder can still be changed separately.** InsightFace finds faces on a downscaled copy of the frame (`det_size`) but crops them from the full resolution frame before embedding. If we later want a cheaper detector or another embedder the it should just be a config/model change and then a rerun. Just remember that embeddings from different models can't be compared so we will have to seperate the outputs if we want to compare them by re-running (and also readd all people if we have that figured out)

## What I need to test

- Does InsightFace install and run on Nikola, and on the GPU?
- Does it find the faces in our videos? 
- How long does a frame take to process?
- Do two faces of the same person have a higher similarity than two different people? Kind of important if this is usable at all but shouldn't be a problem.

If InsightFace doesn't work then a fallback could be OpenCV's YuNet + SFace (worse but also smaller).

## How to run it

1. Pull the branch and rebuild the container (new requirements)
2. The model is already on Nikola in `/datasets/models/insightface/models/buffalo_l/`.
3. Copy the `face` section from `config_nikola.py.example` into your `config.py`. Set `gpu` to a GPU that is free (check available gpus bu typing `nvidia-smi`).
4. Point `database_path` at videos with people (e.g. `/datasets/dataset/MSRVTT/videos/all`). `debug: True` only reads the first video.
5. Run `python src/Database/database_main.py` so the shots for those videos are in `database.json`.
6. Run `python src/Database/face_index_main.py`. Saves `faces.npy` and `faces_meta.json` to `DB/faces/`.
7. Run `python src/Database/face_test.py`. Saves some frames with the face boxes, shot index and score drawn to `DB/faces/check/`.

## Open questions for later

- **Thresholds:** `min_det_score` 0.6 and `min_face_size` 20 are first guesses, check them when evaluating (#79).
- **Frame indexes:** the indexes should match the shot database since both count frames the same way with ffmpeg. Check in `face_test.py` that the drawn shot index fits the shot in the video.