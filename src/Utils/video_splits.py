"""Read split files and locate the corresponding video and scene database."""

from contextlib import contextmanager
from pathlib import Path
import fcntl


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


@contextmanager
def lock_split(database_path, *, exclusive=False):
    """Keep the split video and index from being replaced during evaluation."""
    with database_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
