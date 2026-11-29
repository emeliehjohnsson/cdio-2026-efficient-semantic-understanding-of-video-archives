"""Convert a scene embedding database to a NumPy matrix and a JSON index.

Run this module with the legacy JSON path, or call convert_database with
config["json_database_path"]. Rebuild while the query program is stopped.
"""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np


def database_paths(json_database_path):
    """Derive the two output paths from the existing config value."""
    source = Path(json_database_path)
    return source.with_suffix(".embeddings.npy"), source.with_suffix(".index.json")


def convert_database(json_database_path):
    """Convert scene bounds, embeddings and optional source video ranges."""

    source = Path(json_database_path)
    matrix_path, index_path = database_paths(source)
    with source.open(encoding="utf-8") as fp:
        legacy_data = json.load(fp)

    videos = {}
    row_count = 0
    embedding_dim = None
    for filename, entry in legacy_data.items():
        scenes, rows, *source_ranges = entry
        if len(scenes) != len(rows):
            raise ValueError(f"{filename}: scene and embedding counts differ")
        if rows and embedding_dim is None:
            embedding_dim = len(rows[0])

        end = row_count + len(rows)
        videos[filename] = {"start": row_count, "stop": end, "scenes": scenes}
        if source_ranges:
            source_videos, = source_ranges
            videos[filename]["source_videos"] = source_videos
        row_count = end

    if row_count == 0 or not embedding_dim:
        raise ValueError(f"Database contains no usable embeddings: {source}")

    # Stage both outputs before publishing either. Convert one video's rows
    # at a time so conversion does not allocate a second full matrix in RAM.
    with TemporaryDirectory(dir=source.parent) as temp_dir:
        temp = Path(temp_dir)
        temp_matrix = temp / matrix_path.name
        temp_index = temp / index_path.name
        matrix = np.lib.format.open_memmap(
            temp_matrix, mode="w+", dtype=np.float32, shape=(row_count, embedding_dim)
        )
        for filename, entry in legacy_data.items():
            rows = entry[1]
            if not rows:
                continue
            embeddings = np.asarray(rows, dtype=np.float32)
            if embeddings.shape != (len(rows), embedding_dim):
                raise ValueError(
                    f"{filename}: expected {(len(rows), embedding_dim)}, "
                    f"got {embeddings.shape}"
                )
            video = videos[filename]
            matrix[video["start"]:video["stop"]] = embeddings

        matrix.flush()
        del matrix
        with temp_index.open("w", encoding="utf-8") as fp:
            json.dump({"version": 1, "videos": videos}, fp, separators=(",", ":"))

        temp_matrix.replace(matrix_path)
        temp_index.replace(index_path)

    return matrix_path, index_path


def read_database(json_database_path, *, mmap_mode=None, include_sources=False):
    """Return (matrix, legacy-compatible video data, global row ranges)."""
    matrix_path, index_path = database_paths(json_database_path)
    with index_path.open(encoding="utf-8") as fp:
        index = json.load(fp)
    if index["version"] != 1:
        raise ValueError(f"Unsupported database index version in {index_path}")

    matrix = np.load(matrix_path, mmap_mode=mmap_mode, allow_pickle=False)
    if matrix.ndim != 2 or matrix.dtype != np.float32 or not matrix.size:
        raise ValueError(f"Expected a nonempty float32 matrix in {matrix_path}")

    data = {}
    ranges = []
    offset = 0
    for filename, video in index["videos"].items():
        start, stop, scenes = video["start"], video["stop"], video["scenes"]
        if start != offset or not start <= stop <= len(matrix) or len(scenes) != stop - start:
            raise ValueError(f"Invalid row offsets for {filename} in {index_path}")

        # Keep data[filename][0][scene_idx] usable by the exporter.
        # The embedding slice is a view into the shared matrix.
        data[filename] = (scenes, matrix[start:stop])
        if include_sources:
            data[filename] += (video.get("source_videos"),)
        if start < stop:
            ranges.append((start, stop, filename))
        offset = stop

    if offset != len(matrix):
        raise ValueError(f"Row offsets in {index_path} do not cover {matrix_path}")

    return matrix, data, ranges


def main():
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import config

    json_database_path = config["json_database_path"]
    matrix_path, index_path = convert_database(json_database_path)

    print(f"Wrote {matrix_path}")
    print(f"Wrote {index_path}")


if __name__ == "__main__":
    main()
