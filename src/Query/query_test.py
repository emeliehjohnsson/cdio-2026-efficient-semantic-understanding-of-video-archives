"""Search the scene database with captions from the configured video split."""

import json
import sys
from pathlib import Path


def read_queries(split_path, annotations_path):
    split_lines = {}
    try:
        with Path(split_path).open(encoding="utf-8-sig") as split_file:
            for line_number, line in enumerate(split_file, start=1):
                video_id = line.strip()
                if video_id.lower().endswith(".mp4"):
                    video_id = video_id[:-4]
                if video_id:
                    split_lines.setdefault(video_id, line_number)
    except (OSError, UnicodeError) as error:
        raise SystemExit(f"Could not read split {split_path}: {error}") from error
    if not split_lines:
        raise SystemExit(f"No video IDs found in {split_path}")

    try:
        with Path(annotations_path).open(encoding="utf-8-sig") as annotations_file:
            dataset = json.load(annotations_file)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SystemExit(f"Could not read annotations from {annotations_path}: {error}") from error
    if not isinstance(dataset, dict) or not isinstance(dataset.get("annotations"), list):
        raise SystemExit(f"Expected an annotations list in {annotations_path}")

    captions_by_video = {video_id: [] for video_id in split_lines}
    for annotation in dataset["annotations"]:
        video_id = annotation["image_id"]
        if video_id in captions_by_video:
            caption = annotation["caption"].strip()
            if caption:
                captions_by_video[video_id].append((annotation["id"], caption))

    queries = [
        (line_number, video_id, annotation_id, caption)
        for video_id, line_number in split_lines.items()
        for annotation_id, caption in captions_by_video[video_id]
    ]
    if not queries:
        raise SystemExit(f"No captions in {annotations_path} match the IDs in {split_path}")
    return queries


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config import config

    settings = config["query_test"]
    split_path = settings.get("split_path")
    annotations_path = settings.get("annotations_path")
    if not split_path or not annotations_path:
        raise SystemExit('Set "split_path" and "annotations_path" under config["query_test"].')
    queries = read_queries(split_path, annotations_path)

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

    stacked_embeddings, data, ranges = read_search_database()
    textencoder = text_embed_init()

    for query_number, (line_number, video_id, annotation_id, query) in enumerate(
        queries, start=1
    ):
        embedding = textencoder.encode_query(query)
        ranked_matches = rank_matches(stacked_embeddings, embedding, ranges)

        matches = []
        for filename, scene_index, score in ranked_matches:
            start, stop = data[filename][0][scene_index]
            matches.append(
                {
                    "filename": filename,
                    "scene_index": scene_index,
                    "start_frame": start,
                    "stop_frame_exclusive": stop,
                    "score": score,
                }
            )

        result = {
            "line_number": line_number,
            "video_id": video_id,
            "annotation_id": annotation_id,
            "query": query,
            "matches": matches,
        }
        if export_dir is not None:
            output_path = export_dir / f"query_{query_number:06d}.mp4"
            if export_matches(config["database_path"], data, ranked_matches, output_path):
                result["video_export"] = str(output_path)

        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
