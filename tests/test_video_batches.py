"""Regression checks for video decoding, frame batching and decoder cleanup."""

from contextlib import closing
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from Utils.read_video_frames import (
    VideoMetadata, frames_per_batch, read_video_frame_batches,
    read_video_frames, read_video_metadata,
)


class BatchSizeTests(unittest.TestCase):
    def test_rgb_budget_and_invalid_budgets(self):
        metadata = VideoMetadata(500, 500, 25)
        self.assertEqual(frames_per_batch(metadata, 1), 5086)
        for budget in (0, -1, float("inf"), float("nan"), 0.000001):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                frames_per_batch(metadata, budget)

    def test_partial_pipe_reads_and_decoder_errors(self):
        class PartialPipe(io.BytesIO):
            def read(self, size):
                return super().read(min(size, 5))

        metadata = VideoMetadata(2, 2, 25)
        for payload, return_code, error in (
            (bytes(range(24)), 0, None),
            (bytes(range(13)), 0, RuntimeError),
            (b"", 2, subprocess.CalledProcessError),
        ):
            process = Mock(stdout=PartialPipe(payload))
            process.wait.return_value = return_code
            process.poll.return_value = return_code
            with self.subTest(error=error), patch(
                "Utils.read_video_frames.subprocess.Popen", return_value=process
            ):
                if error:
                    with self.assertRaises(error):
                        list(read_video_frames("unused.mp4", metadata))
                else:
                    frames = list(read_video_frames("unused.mp4", metadata))
                    self.assertEqual(b"".join(frame.tobytes() for frame in frames), payload)
                self.assertTrue(process.stdout.closed)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class VideoIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.path = cls.root / "sample.mkv"
        cls.width, cls.height, cls.count, cls.fps = 16, 12, 95, 25
        cls.frame_bytes = cls.width * cls.height * 3
        # Encode a unique color in each frame to verify order and indexes.
        cls.pixels = [bytes((i, (i * 3) % 256, (i * 7) % 256)) * (cls.width * cls.height)
                      for i in range(cls.count)]
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x12",
            "-r", str(cls.fps), "-i", "pipe:0", "-c:v", "ffv1", str(cls.path),
        ], input=b"".join(cls.pixels), check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def budget(self, count):
        return count * self.frame_bytes / 1_000_000_000

    def test_batches_preserve_every_pixel_order_size_and_final_partial_batch(self):
        metadata = read_video_metadata(self.path)
        self.assertEqual(metadata, VideoMetadata(self.width, self.height, self.fps))
        starts, sizes, decoded = [], [], []
        with closing(read_video_frame_batches(self.path, self.budget(30))) as batches:
            for start, frames in batches:
                starts.append(start)
                sizes.append(len(frames))
                for frame in frames:
                    self.assertEqual(frame.size, (self.width, self.height))
                    self.assertEqual(frame.mode, "RGB")
                    decoded.append(frame.tobytes())
                frames.clear()
        self.assertEqual(starts, [0, 30, 60, 90])
        self.assertEqual(sizes, [30, 30, 30, 5])
        self.assertEqual(decoded, self.pixels)

    def test_mp4_and_one_frame_batches(self):
        mp4 = self.root / "sample.mp4"
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(self.path), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4),
        ], check=True)
        reference = subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(mp4), "-map", "0:v:0",
            "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ], capture_output=True, check=True).stdout
        decoded = bytearray()
        with closing(read_video_frame_batches(mp4, self.budget(1))) as batches:
            for start, frames in batches:
                self.assertEqual(start, len(decoded) // self.frame_bytes)
                self.assertEqual(len(frames), 1)
                decoded.extend(frames[0].tobytes())
                frames.clear()
        self.assertEqual(decoded, reference)
        self.assertEqual(len(decoded), self.count * self.frame_bytes)

    def test_missing_fps_metadata_decodes_one_second(self):
        real_run = subprocess.run

        def missing_fps(command, **kwargs):
            if command[0] == "ffprobe":
                return subprocess.CompletedProcess(command, 0, json.dumps({"streams": [{
                    "width": self.width, "height": self.height,
                    "avg_frame_rate": "0/0", "r_frame_rate": "N/A",
                }]}))
            self.assertIn("-t", command)
            return real_run(command, **kwargs)

        with patch("Utils.read_video_frames.subprocess.run", side_effect=missing_fps):
            metadata = read_video_metadata(self.path)
        self.assertEqual(metadata.fps, self.fps)
        # Estimating FPS must not consume frames from the processing reader.
        with closing(read_video_frames(self.path, metadata)) as frames:
            self.assertEqual(sum(1 for _ in frames), self.count)

    def test_variable_frame_rate_keeps_every_frame(self):
        output = self.root / "variable_rate.mkv"
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(self.path), "-vf", "setpts=if(lt(N\\,40)\\,N\\,40+2*(N-40))/(25*TB)",
            "-fps_mode", "passthrough", "-c:v", "ffv1", str(output),
        ], check=True)
        decoded = []
        with closing(read_video_frame_batches(output, self.budget(17))) as batches:
            for _, frames in batches:
                decoded.extend(frame.tobytes() for frame in frames)
                frames.clear()
        self.assertEqual(decoded, self.pixels)

    def test_reader_releases_ffmpeg_when_closed_early(self):
        real_popen = subprocess.Popen
        processes = []

        def capture_process(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            processes.append(process)
            return process

        with patch("Utils.read_video_frames.subprocess.Popen", side_effect=capture_process):
            reader = read_video_frames(self.path, VideoMetadata(16, 12, 25))
            next(reader)
            reader.close()
            process = processes[0]
            self.assertIsNotNone(process.poll())
            self.assertTrue(process.stdout.closed)

if __name__ == "__main__":
    unittest.main()
