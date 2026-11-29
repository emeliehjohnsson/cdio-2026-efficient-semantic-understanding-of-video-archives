"""Evaluate the existing SBD module against BBC-format shot labels.

Run this file directly. Edit the options below; no CLI arguments are needed.
"""

"""
pyscene_intensity for bbc01:
Dataset scores at ±1 frame tolerance:
Precision: 0.948320
Recall:    0.826577
F1 score:  0.883273
FA:        20
FN:        77


Transnetv2 for bbc01: 
Dataset scores at ±1 frame tolerance:
Precision: 0.981352
Recall:    0.948198
F1 score:  0.964490
FA:        8
FN:        23


"""


from contextlib import closing, redirect_stdout
from dataclasses import dataclass
import io
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config import config
from Database.SBD.SBD import SBD_init
from Utils.read_video_frames import read_video_frame_batches

# Evaluation options. Relative paths are resolved from the project root.
# None: use config["database_path"], or the folder above it if it points at Videos/.
DATASET_PATH = None
# Number of videos to evaluate, None evaluates all of them.
MAX_VIDEOS = None
SBD_METHOD = config["SBD"]["method"]
RAM_GB = config["video_frame_ram_gb"]

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".m4v",
    ".webm",
    ".mpg",
    ".mpeg",
    ".wmv",
    ".ts",
    ".mts",
    ".m2ts",
}


@dataclass
class DetectionCounts:
    """One-to-one boundary matching counts and derived precision, recall and F1."""

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> float:
        total = self.true_positives + self.false_positives
        return self.true_positives / total if total else 0.0

    @property
    def recall(self) -> float:
        total = self.true_positives + self.false_negatives
        return self.true_positives / total if total else 0.0

    @property
    def f1(self) -> float:
        precision, recall = self.precision, self.recall
        return (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

    def add(self, counts: "DetectionCounts") -> None:
        """Accumulate counts from another video before calculating dataset scores."""
        self.true_positives += counts.true_positives
        self.false_positives += counts.false_positives
        self.false_negatives += counts.false_negatives


def read_shot_labels(label_path: str | Path) -> list[tuple[int, int]]:
    """Read BBC whitespace-separated, zero-based inclusive (start, end) shot pairs."""
    shots = []
    with Path(label_path).open(encoding="utf-8-sig") as labels:
        for line_number, line in enumerate(labels, 1):
            if not line.strip():
                continue
            try:
                start, end = map(int, line.split())
            except ValueError as error:
                raise ValueError(
                    f"{label_path}:{line_number}: expected two integer frame indexes"
                ) from error
            if start < 0 or end < start or (shots and start <= shots[-1][1]):
                raise ValueError(
                    f"{label_path}:{line_number}: invalid or overlapping shot range"
                )
            shots.append((start, end))
    if not shots:
        raise ValueError(f"No shot labels found in {label_path}")
    return shots


def _bbc_id(stem: str) -> int | None:
    """Match the shared ID in bbc_01.mp4 and 01_From_Pole_to_Pole.txt."""
    match = re.match(r"(?:bbc[_-])?(\d+)(?:[_-]|$)", stem, re.IGNORECASE)
    return int(match.group(1)) if match else None


def pair_videos_and_labels(dataset_path: str | Path) -> list[tuple[Path, Path]]:
    """Pair videos with same-stem labels, or the BBC numeric ID; reject ambiguity."""
    dataset_path = Path(dataset_path)
    video_dir, label_dir = dataset_path / "Videos", dataset_path / "SBDLabels"
    if not video_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset must contain Videos/ and SBDLabels/: {dataset_path}"
        )
    videos = sorted(
        path
        for path in video_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    labels = sorted(
        path
        for path in label_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".txt"
    )
    if not videos:
        raise ValueError(f"No videos found in {video_dir}")

    pairs = []
    used_labels = set()
    for video in videos:
        matches = [
            label for label in labels if label.stem.casefold() == video.stem.casefold()
        ]
        if not matches:
            video_id = _bbc_id(video.stem)
            matches = [
                label
                for label in labels
                if video_id is not None and _bbc_id(label.stem) == video_id
            ]
        if len(matches) != 1 or matches[0] in used_labels:
            raise ValueError(
                f"Expected one unique label file for {video.name}, found {matches}"
            )
        pairs.append((video, matches[0]))
        used_labels.add(matches[0])
    return pairs


def detect_video_cuts(video_path: str | Path) -> tuple[list[int], int]:
    """Return video-relative cut indexes and frame count using the existing SBD.

    Each batch is passed to the existing SBD function. Local shot starts become
    video-relative cut indexes. Local frame zero is excluded: a forced RAM-batch
    start is not a detected cut. Real cuts exactly at batch edges can be missed
    because the existing detector restarts independently for each batch.
    """
    cuts = []
    frame_count = 0
    with closing(read_video_frame_batches(video_path, RAM_GB)) as batches:
        for frame_start, frames in batches:
            try:
                print(
                    f"  Frames {frame_start}–{frame_start + len(frames) - 1}: detecting shots",
                    flush=True,
                )
                # Keep the evaluator output free of the detector's cut-list debug prints.
                with redirect_stdout(io.StringIO()):
                    SBD_model = SBD_init()
                    shots = SBD_model.SBD(frames)
                cuts.extend(frame_start + start for start, _ in shots if start > 0)
                frame_count = frame_start + len(frames)
            finally:
                frames.clear()
    return cuts, frame_count


def match_cuts(
    predicted: list[int], reference: list[int], tolerance: int = 1
) -> DetectionCounts:
    """Maximize one-to-one matches with abs(predicted - reference) <= tolerance.

    Ordered greedy matching is sufficient for this fixed symmetric tolerance.
    Extra detections near an already matched reference remain false positives.
    """
    if not isinstance(tolerance, int) or tolerance < 0:
        raise ValueError("Frame tolerances must be nonnegative integers")
    predicted, reference = sorted(predicted), sorted(reference)
    i = j = matches = 0
    while i < len(predicted) and j < len(reference):
        if predicted[i] < reference[j] - tolerance:
            i += 1
        elif predicted[i] > reference[j] + tolerance:
            j += 1
        else:
            matches += 1
            i += 1
            j += 1
    return DetectionCounts(matches, len(predicted) - matches, len(reference) - matches)


def evaluate_dataset(dataset_path: str | Path) -> DetectionCounts:
    """Aggregate TP/FP/FN across videos and score with ±1-frame matching tolerance.

    Every labeled shot start after the first is a reference boundary, including
    starts following gaps in the labels. Video start/end are not reference cuts.
    Undefined precision/recall (zero denominator) and F1 are reported as zero.
    """
    totals = DetectionCounts()
    pairs = pair_videos_and_labels(dataset_path)
    if MAX_VIDEOS is not None:
        pairs = pairs[:MAX_VIDEOS]
    for index, (video, labels) in enumerate(pairs, 1):
        shots = read_shot_labels(labels)
        reference = [start for start, _ in shots[1:]]
        print(
            f"[{index}/{len(pairs)}] {video.name} (labels: {labels.name})", flush=True
        )
        predicted, frame_count = detect_video_cuts(video)
        if shots[-1][1] >= frame_count:
            raise ValueError(
                f"{labels.name} references frame {shots[-1][1]}, but {video.name} "
                f"decoded only {frame_count} frames"
            )
        print(
            f"  {frame_count} frames; {len(predicted)} detections / {len(reference)} reference cuts"
        )
        totals.add(match_cuts(predicted, reference))
    return totals


def main() -> None:
    """Print dataset precision, recall and F1 at ±1-frame matching tolerance."""
    if DATASET_PATH is None:
        dataset_path = Path(config["database_path"])
        if dataset_path.name == "Videos":
            dataset_path = dataset_path.parent
    else:
        dataset_path = Path(DATASET_PATH)
        if not dataset_path.is_absolute():
            dataset_path = PROJECT_ROOT / dataset_path
    print(
        f"Dataset: {dataset_path}\nSBD method: {SBD_METHOD}; batch budget: {RAM_GB} GB"
    )
    scores = evaluate_dataset(dataset_path)
    print("\nDataset scores at ±1 frame tolerance:")
    print(f"Precision: {scores.precision:.6f}")
    print(f"Recall:    {scores.recall:.6f}")
    print(f"F1 score:  {scores.f1:.6f}")
    print(f"FA:        {scores.false_positives}")
    print(f"FN:        {scores.false_negatives}")


if __name__ == "__main__":
    main()
