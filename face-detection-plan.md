# Face detection plan

Upload some photos of a person together with a name and get back the shots (in a database) where that person appears. Later also combine it with text search if time allows for it, e.g. "Anna on a beach".

## Why a separate face model and not the PE that exists

To find a *specific* person we need a model trained to tell people apart. Face recognition models like ArcFace are trained exactly for that. The same person gives similar embeddings even with different light, angle or age and this also seems to work for people the model has never seen. This means that no training is needed and adding a person later only means storing a few embeddings.

We will use **InsightFace** because it does all steps in one call (find the face, align it, embed it). The ArcFace model is a standard baseline that's easy to cite and it has a cheap and an bigger and more accurate model (`buffalo_s` / `buffalo_l`). 

## The issues added by me

| Step | Issue | What | Status |
|---|---|---|---|
| 1 | #80 | Detect faces and save embeddings for a few videos | in progress |
| 2 | #74 | Choose test videos with recurring people (since BBC Planet Earth has almost no people) | to do |
| 3 | #76 | Link faces to the shots in our shot database, settings and dependencies in place | later |
| 4 | #77 | Add a person from photos + name, and search for the shots where they appear | later |
| 5 | #78 | Combine person and text search | later, if time |
| 6 | #79 | Evaluate: precision/recall per person, time per frame, storage | later |

## What this branch does

For each video:

1. `read_sampled_video_frames` decodes every `sample_every_n_frames`-th frame with ffmpeg, at **full resolution** compared to the normal pipeline that squashes frames to 256x256 (too small to detect/embed faces).
2. `InsightFaceEncoder.detect_and_embed` finds all faces in the frame and returns a box, a confidence score and a 512 number embedding for each face. Basically does everything. 
3. `face_index_main.py` saves everything to `config["face"]["output_dir"]`:
   - `faces.npy`: one row of 512 numbers per face
   - `faces_meta.json`: per face, which video, which frame, the box and the score

We have **Not** linked faces to shots yet, filtered out/removed small or uncertain faces and we have also not matched faces to a persons.

The expensive parts seems like decoding the video and running the detector over the whole frame so embedding a face should be cheap afterwards we find something. 

**Note that the detector and the embedder can still be changed separately.** InsightFace finds faces on a downscaled copy of the frame (`det_size`) but crops them from the full resolution frame before embedding. If we later want a cheaper detector or another embedder the it should just be a config/model change and then a rerun. Just remember that embeddings from different models can't be compared so we will have to seperate the outputs if we want to compare them by re-running (and also readd all people if we have that figured out)

## What I need to test

- Does InsightFace install and run on Nikola, and on the GPU?
- Does it find the faces in our videos? 
- How long does a frame take to process?
- Do two faces of the same person have a higher similarity than two different people? Kind of important if this is usable at all but shouldn't be a problem.

If InsightFace doesn't work then a fallback could be OpenCV's YuNet + SFace (worse but also smaller).

## How to run it

1. On Nikola in the container: `pip install insightface onnxruntime-gpu`
2. Put the model in the models folder once (like the PE-Core weights). On Nikola, outside the container, since `/datasets` is read-only inside it:
   ```sh
   mkdir -p ~/data/cdio2026/models/insightface/models/buffalo_l
   cd ~/data/cdio2026/models/insightface/models/buffalo_l
   wget https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
   unzip buffalo_l.zip && rm buffalo_l.zip
   ```
   The `.onnx` files should end up directly in `buffalo_l/` (if the zip makes an extra `buffalo_l/` folder, move the files up). Inside the container this is `/datasets/models/insightface`, which is `model_dir` in the config.
3. Update config if not done to the new example. 
4. We need to point `database_path` at videos with people (e.g. `/datasets/dataset/MSRVTT/videos/all`?). Keeping `debug: True` only reads the first video.
5. Run `python3 src/Database/face_index_main.py`
6. Check the output: `faces.npy` should hopefully have shape `(#of_faces, 512)` and as many rows as `faces_meta.json` has entries, if not I need to bugfix.

`"method": "placeholder"` runs the pipeline without InsightFace.

## Open questions for later

- **Frames per shot vs every n-th frame:** now we take every n-th frame of the video. When linking to shots (which is issue #76) it may be better to take a few frames per shot instead but we have to ensure that no faces are missed.
- **Filtering:** Decide on which minimum face size and detection score to keep (its a TODO in `embed_faces.py`).
- **Frame indexes:** the indexes should match the shot database since both count frames the same way with ffmpeg, but this also have to be tested when linking faces to shots.
- **Dependencies:** add `insightface` and `onnxruntime-gpu` to `requirements_docker.txt`. Hopefully that should work. 
