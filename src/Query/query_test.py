"""Evaluate shot retrieval on the concatenated video for the configured split."""

import json
import sys
from pathlib import Path

from tqdm import tqdm

OVERLAP_RANKS = (1, 5, 10)


def read_queries(split_videos, annotations_path):
    try:
        with Path(annotations_path).open(encoding="utf-8-sig") as annotations_file:
            dataset = json.load(annotations_file)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SystemExit(f"Could not read annotations from {annotations_path}: {error}") from error
    if not isinstance(dataset, dict) or not isinstance(dataset.get("annotations"), list):
        raise SystemExit(f"Expected an annotations list in {annotations_path}")

    captions_by_video = {video_id: [] for video_id in split_videos}
    for annotation in dataset["annotations"]:
        video_id = annotation["image_id"]
        if video_id in captions_by_video:
            caption = annotation["caption"].strip()
            if caption:
                captions_by_video[video_id].append((annotation["id"], caption))

    queries = [
        (line_number, video_id, annotation_id, caption)
        for video_id, (line_number, _) in split_videos.items()
        for annotation_id, caption in captions_by_video[video_id]
    ]
    if not queries:
        raise SystemExit(f"No captions in {annotations_path} match the split")
    return queries


def shot_overlap(start, stop, source_start, source_stop):
    """Fraction of a shot's frames from the caption's source video."""
    matching_frames = max(0, min(stop, source_stop) - max(start, source_start))
    return matching_frames / (stop - start)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config import config
    from Utils.video_splits import lock_split, read_split, split_output_paths

    settings = config["query_test"]
    split_path = settings.get("split_path")
    annotations_path = settings.get("annotations_path")
    if not split_path or not annotations_path:
        raise SystemExit('Set "split_path" and "annotations_path" under config["query_test"].')
    try:
        split_videos = read_split(split_path)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not read split {split_path}: {error}") from error
    queries = read_queries(split_videos, annotations_path)
    video_path, database_path = split_output_paths(config, split_path)
    build_instruction = "Build the split first with database_main.py --use_split"
    if not database_path.parent.is_dir():
        raise SystemExit(build_instruction)

    with lock_split(database_path):
        if not video_path.is_file():
            raise SystemExit(build_instruction)
        evaluate_split(config, settings, split_videos, queries, video_path, database_path)


def evaluate_split(config, settings, split_videos, queries, video_path, database_path):
    from query_main import (
        export_matches,
        rank_matches,
        read_search_database,
        text_embed_init,
    )

    export_dir = settings.get("export_dir")
    if export_dir is not None:
        export_dir = Path(export_dir).resolve()
        export_dir.mkdir(parents=True, exist_ok=True)

    try:
        stacked_embeddings, data, ranges = read_search_database(database_path, include_sources=True)
    except FileNotFoundError as error:
        raise SystemExit("Build the split first with database_main.py --use_split") from error
    if set(data) != {video_path.name}:
        raise SystemExit(f"Expected only {video_path.name} in {database_path}")
    scenes, _, sources = data[video_path.name]
    if not sources or [video_id for video_id, _, _ in sources] != list(split_videos):
        raise SystemExit(f"Source videos in {database_path} differ from the configured split. Rebuild the split.")
    source_ranges = {video_id: (start, stop) for video_id, start, stop in sources}

    textencoder = text_embed_init()
    overlap_totals = dict.fromkeys(OVERLAP_RANKS, 0.0)
    max_rank = max(OVERLAP_RANKS)
    num_candidates = max(config["num_candidates_coarse_search"], max_rank)

    with tqdm(queries, desc="Evaluating queries", unit="query") as progress:
        for query_number, (_, video_id, _, query) in enumerate(progress, start=1):
            embedding = textencoder.encode_query(query)
            ranked_matches = rank_matches(
                stacked_embeddings, embedding, ranges, num_candidates=num_candidates
            )

            source_start, source_stop = source_ranges[video_id]
            overlaps = []
            for _, scene_index, _ in ranked_matches[:max_rank]:
                start, stop = scenes[scene_index]
                overlaps.append(shot_overlap(start, stop, source_start, source_stop))
            for k in OVERLAP_RANKS:
                overlap_totals[k] += max(overlaps[:k], default=0.0)

            if export_dir is not None:
                output_path = export_dir / f"query_{query_number:06d}.mp4"
                export_matches(video_path.parent, data, ranked_matches, output_path)

    summary = {
        "type": "summary",
        "query_count": len(queries),
        "mean_best_overlap_at_k": {k: total / len(queries) for k, total in overlap_totals.items()},
    }
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
