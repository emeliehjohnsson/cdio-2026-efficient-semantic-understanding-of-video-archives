"""Read split files and locate the corresponding video and scene database."""

from contextlib import contextmanager
from pathlib import Path
from subprocess import CalledProcessError
import fcntl
import json
import math


def read_split(split_path):
    """Return video IDs mapped to their first line number and MP4 filename."""
    videos = {}
    with Path(split_path).open(encoding="utf-8-sig") as split_file:
        for line_number, line in enumerate(split_file, start=1):
            entry = line.strip()
            if not entry:
                continue
            filename = entry if entry.lower().endswith(".mp4") else f"{entry}.mp4"
            videos.setdefault(Path(filename).stem, (line_number, filename))
    if not videos:
        raise ValueError(f"No video IDs found in {split_path}")
    return videos


def split_output_paths(config, split_path):
    split_name = Path(split_path).stem
    video_dir = Path(config.get("concatenated_splits_dir", "/concatenated_splits"))
    video_path = video_dir / f"{config['dataset_name']}_{split_name}.mp4"
    database = Path(config["json_database_path"])
    database_path = database.with_name(f"{database.stem}_{split_name}{database.suffix}")
    return video_path, database_path


def file_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def cached_source_ranges(video_path, manifest_path, index_path, inputs, source_ids):
    """Return contiguous ranges only when the cached video matches the split."""
    try:
        video_stamp = file_stamp(video_path)
        if video_stamp[0] == 0:
            return None
        if manifest_path.exists():
            with manifest_path.open(encoding="utf-8") as file:
                manifest = json.load(file)
            if manifest["inputs"] != inputs or manifest["video"] != video_stamp:
                return None
            ranges = manifest["source_videos"]
        else:
            # Older builds saved the ordered ranges only in the database index.
            if video_stamp[1] > index_path.stat().st_mtime_ns:
                return None
            if any(stamp[1] > video_stamp[1] for _, stamp in inputs["sources"]):
                return None
            with index_path.open(encoding="utf-8") as file:
                index = json.load(file)
            ranges = index["videos"][video_path.name]["source_videos"]
            from Utils.read_video_frames import read_video_metadata

            actual_fps = read_video_metadata(video_path).fps
            if not math.isclose(actual_fps, inputs["fps"], rel_tol=1e-4):
                return None

        if len(ranges) != len(source_ids):
            return None
        offset = 0
        for expected_id, (video_id, start, stop) in zip(source_ids, ranges):
            if (
                video_id != expected_id
                or type(start) is not int
                or start != offset
                or type(stop) is not int
                or stop <= start
            ):
                return None
            offset = stop
    except (OSError, ValueError, TypeError, KeyError, CalledProcessError):
        return None

    return ranges


@contextmanager
def lock_split(database_path, *, exclusive=False):
    """Keep the split video and index from being replaced during evaluation."""
    with database_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
