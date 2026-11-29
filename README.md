# CDIO 2026 - Efficient Semantic Understanding of Video Archives

Text search in video archives: write a query such as "a dog running on a beach" and get back the shots in the archive that match it. Videos are indexed once, so a search does not have to process the videos again.

## How it works

**Indexing** (`src/Database/database_main.py`), once per archive:

1. `Utils/read_video_frames.py` decodes each video in RAM-sized batches and resizes frames to 256x256.
2. `Database/SBD/SBD.py` splits each batch into shots (shot boundary detection). Methods: `placeholder` (fixed 30 frames), `pyscene`, `pyscene_intensity` and `transnetv2`, chosen with `config["SBD"]["method"]`.
3. `Database/embed_scene.py` embeds each shot with a PE-Core video encoder (pretrained or our fine-tuned checkpoint).
4. Shots and embeddings are saved to `config["json_database_path"]`.

**Search** (`src/Query/query_main.py`):

1. `Query/text_embed.py` embeds the query with the matching PE-Core text encoder.
2. `Query/coarse_search.py` ranks all shots by similarity to the query.
3. The top `num_candidates_coarse_search` shots are printed and written to `debug_all_matches.mp4`.

**Other parts**

- `src/T2VRTraining/`: fine-tuning of the text-to-video retrieval model on MSR-VTT (`Train/train_main.py`) and R@1/5/10 evaluation (`Train/test_pretrained.py`).
- `src/Database/SBD/SBD_test.py`: SBD evaluation on BBC (see below).
- `src/Database/face_index_main.py` (in progress): face index for searching for a person, see `face-detection-plan.md`.
- `Query/fine_search.py` and `Database/scene_segmentation.py` are placeholders.

## Running

1. Set up the environment, either the dev container in `.devcontainer/` (see `docker_guide.txt`) or `python3 -m pip install -r requirements.txt`. FFmpeg and ffprobe must be on `PATH`.
2. Copy `src/config.py.example` (or `src/config_nikola.py.example` on Nikola) to `src/config.py` and fill in the paths. With `"debug": True` only the first video is processed.
3. Build the database: `python3 src/Database/database_main.py`
4. Search: `python3 src/Query/query_main.py`

Rebuild the database after changing the SBD method or the embedding model. `database_main.py` overwrites the whole database file.

See `CONTRIBUTING.md`, `GIT_WORKFLOW.md` and `SCRUM.md` for how we work.

## Video processing batches

Set `video_frame_ram_gb` in `src/config.py` to choose the raw RGB image budget
per processing batch (decimal GB). The frame count is calculated once per video
using the dimensions after resizing:
`floor(GB * 1_000_000_000 / (processed_width * processed_height * 3))`.
For example, 1 GB holds 5,086 RGB frames at 256×256 pixels. A budget smaller than
one processed frame is rejected. Allow extra RAM for decoding one original frame,
Pillow storage, Python objects, FFmpeg and processing modules; this setting is not
a cap on total process memory.

Both mains use `src/Utils/read_video_frames.py`. Frames are decoded sequentially
with no sampling or FPS conversion. If either dimension exceeds 256 pixels, each
frame is resized to exactly 256×256 with OpenCV's bilinear `INTER_LINEAR`
interpolation; this changes the aspect ratio for nonsquare images. Frames already
within 256×256 keep their original dimensions. Batches contain
a fixed number of frames per video, except for the shorter final batch. Processing
does not write extracted images or split video files to disk. The database stores
inclusive frame indexes relative to the original video and one embedding per
detected scene. Each batch is segmented independently, so a batch edge also splits
any shot/scene crossing it. Rebuild the database to apply a different batch budget.

FPS comes from the first video stream's metadata. If unavailable, it is estimated
by counting frames decoded from the first second in a separate decoder pass.
This is an estimate for variable-rate or subsecond clips and does not affect which
frames are processed. Query fine search handles scenes crossing batch boundaries
and streams matches into the debug MP4, using the first matching video's FPS and
resolution for the combined output.

Install the Python dependencies, including OpenCV, in your environment with
`python3 -m pip install -r requirements.txt`. FFmpeg and ffprobe must be on `PATH`,
as before. Run the existing regression checks with:

```sh
python3 -m unittest discover -s tests -v
```

## Database building

After setting up the config properly with correct paths, run database_main.py.
Note that for a long dataset this can take some time (MSRVTT ~ 3 hours), after this
is done run from Utils database_utils.py, this will reformat the .json database file
into a separete .npy and .index.json. .npy stores all the embeddings stacked and
.index.json is used to index video file names to the correct rows in the .npy file.

After a database is built query_main.py can be ran, if everything went right in the 
database building this should work without any issues, make sure to configure 
max_num_candidates_coarse_search to match the max number of videos that should
be output.

## Split retrieval evaluation

Set `config["query_test"]["split_path"]` and `config["query_test"]["annotations_path"]`
in `src/config.py`. The split lists one video ID per line, and each caption in the
annotations JSON references a video through `image_id`. Both commands read the
split path from the config.

Set `config["concatenated_split_timing"]` to `"frames"` to keep every source
frame or `"playback_speed"` to resample clips to `dataset_fps` at their original
speed. Both options produce a constant-rate MP4.

```sh
python3 src/Database/database_main.py --use_split
python3 src/Query/query_test.py
```

The build saves `<dataset_name>_<split stem>.mp4` in `concatenated_splits_dir` and
adds the split stem to the names of the database files. In the dev container,
`/concatenated_splits` is backed by `~/data/cdio2026/dataset/concatenated_splits`
on the host. Create that host directory before opening the container.

The build reuses the combined MP4 when its ordered clips and concatenation
settings match the saved `.sources.json` file. It still reruns SBD and embedding.
For an older build, the builder can recover clip ranges from the existing
database index and uses the configured timing mode when saving the manifest.

SBD processes the combined video in RAM-sized batches. Shots can span multiple
source videos within a batch. The database records the frame range of each
source video in the combined MP4. For each caption, the evaluator ranks shots by
embedding similarity and scores each shot by the fraction of its frames from the
caption's source video. The evaluator shows a progress bar and prints one JSON
summary with the mean best overlap across captions within the top 1, 5, and 10 shots. Set
`config["query_test"]["export_dir"]` to export the ranked shots as MP4s.

## SBD dataset evaluation

Run `python3 src/Database/SBD/SBD_test.py` after installing the requirements.
No CLI options are needed. Edit `DATASET_PATH`, `MAX_VIDEOS`, `SBD_METHOD` and
`RAM_GB` at the top of that file. Paths are relative to the project root unless
absolute. By default, the evaluator uses the folder above `config["database_path"]`
(when that points at `Videos/`), all videos, and the SBD method and RAM budget from
`config.py`. The detector uses its configured settings without a threshold sweep.

The dataset must contain `Videos/` and `SBDLabels/`. Label files contain BBC-style
zero-based inclusive `start end` frame pairs, one shot per line. Videos match labels
by filename stem, or by BBC numeric ID (`bbc_01.mp4` matches
`01_From_Pole_to_Pole.txt`). The first shot is excluded; each later shot's start is
a reference boundary, including starts following gaps in the labels.

Evaluation imports the existing SBD module and uses the same shared decoder,
resizing and RAM-sized batches as database processing. Forced batch starts are
excluded from detected cuts. Since SBD restarts per batch, true cuts exactly at
batch edges can be missed. Predictions and references are matched one-to-one
within ±1 frame. Counts are summed across videos before calculating
precision, recall and `F1 = 2 * P * R / (P + R)`; zero denominators yield zero.

The script prints precision, recall and F1 at a fixed ±1-frame matching tolerance.
Each video is decoded once and the existing SBD function runs once per batch.
