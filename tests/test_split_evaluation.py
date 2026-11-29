"""Regression checks for split frame provenance and graded retrieval."""

from contextlib import closing
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from Query.query_test import read_queries, shot_overlap
from Utils.database_utils import convert_database, read_database
from Utils.read_video_frames import read_video_frames
from Utils.video_splits import read_split


class SplitEvaluationTests(unittest.TestCase):
    def test_fraction_uses_shot_length_across_three_source_videos(self):
        self.assertEqual(shot_overlap(0, 10, 0, 6), 0.6)
        self.assertEqual(shot_overlap(0, 10, 6, 9), 0.3)
        self.assertEqual(shot_overlap(0, 10, 9, 10), 0.1)
        self.assertEqual(shot_overlap(5, 11, 6, 9), 0.5)
        self.assertEqual(shot_overlap(6, 7, 6, 9), 1.0)
        self.assertEqual(shot_overlap(6, 7, 0, 6), 0.0)

    def test_captions_follow_split_order_and_source_ranges_survive_conversion(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            split = root / "train.txt"
            split.write_text("video02\n\nvideo03.mp4\n", encoding="utf-8")
            annotations = root / "annotations.json"
            annotations.write_text(json.dumps({"annotations": [
                {"image_id": "video03", "id": 0, "caption": "Third video"},
                {"image_id": "video02", "id": 1, "caption": "Second video"},
                {"image_id": "video01", "id": 2, "caption": "Outside the split"},
                {"image_id": "video02", "id": 3, "caption": "Another caption"},
            ]}), encoding="utf-8")
            self.assertEqual(read_queries(read_split(split), annotations), [
                (1, "video02", 1, "Second video"),
                (1, "video02", 3, "Another caption"),
                (3, "video03", 0, "Third video"),
            ])

            sources = [["video02", 0, 6], ["video03", 6, 10]]
            database = root / "database_train.json"
            database.write_text(json.dumps({
                "MSRVTT_train.mp4": [[[0, 10]], [[1.0]], sources],
                "legacy.mp4": [[[0, 1]], [[0.0]]],
            }), encoding="utf-8")
            convert_database(database)
            _, old_data, _ = read_database(database)
            _, new_data, _ = read_database(database, include_sources=True)
            self.assertEqual(len(old_data["MSRVTT_train.mp4"]), 2)
            self.assertEqual(new_data["MSRVTT_train.mp4"][2], sources)
            self.assertIsNone(new_data["legacy.mp4"][2])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_concatenated_frames_follow_the_recorded_source_ranges(self):
        from Utils.concatenate_videos import concatenate_videos

        with TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for index, (color, size, count, fps) in enumerate([
                ("red", "16x12", 6, 30), ("green", "24x24", 3, 15), ("blue", "32x24", 1, 30),
            ]):
                video = root / f"video0{index}.mp4"
                subprocess.run([
                    "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi",
                    "-i", f"color={color}:s={size}:r={fps}", "-frames:v", str(count),
                    "-c:v", "libx264", str(video),
                ], check=True)
                sources.append(video)
            for timing, green_count in [("frames", 3), ("playback_speed", 6)]:
                with self.subTest(timing=timing):
                    combined = root / f"{timing}.mp4"
                    end_green = 6 + green_count
                    self.assertEqual(concatenate_videos(sources, combined, 30, timing=timing), [
                        ("video00", 0, 6), ("video01", 6, end_green),
                        ("video02", end_green, end_green + 1),
                    ])
                    with closing(read_video_frames(combined)) as frames:
                        pixels = [frame.getpixel((0, 0)) for frame in frames]
                    self.assertEqual(
                        [rgb.index(max(rgb)) for rgb in pixels], [0] * 6 + [1] * green_count + [2]
                    )
