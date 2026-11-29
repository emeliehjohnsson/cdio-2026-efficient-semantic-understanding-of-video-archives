"""Stream RGB video frames, resize large images and group them by a RAM budget."""

from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import subprocess

import cv2
import numpy as np
from PIL import Image

import logging
import time
from time import perf_counter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoMetadata:
    """Original dimensions in pixels and frames per second of the first video stream."""

    width: int
    height: int
    fps: float

    @property
    def frame_size_bytes(self):
        """Return the original decoded RGB24 frame size in bytes."""
        return self.width * self.height * 3

    @property
    def processed_size(self):
        """Return 256x256 if either original dimension exceeds 256; otherwise keep size."""
        if self.width > 256 or self.height > 256:
            return (256, 256)
        return (self.width, self.height)

    @property
    def processed_frame_size_bytes(self):
        """Return the packed RGB size retained per frame after resizing."""
        width, height = self.processed_size
        return width * height * 3


def _estimate_fps(video_path):
    """Count decoded frames in the first second when stream FPS is unavailable."""
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-noautorotate", "-i", str(video_path), "-map", "0:v:0",
        "-t", "1", "-an", "-sn", "-dn", "-fps_mode", "passthrough",
        "-progress", "pipe:1", "-nostats", "-f", "null", "-",
    ], capture_output=True, text=True, check=True)
    counts = [
        int(line.split("=", 1)[1])
        for line in result.stdout.splitlines()
        if line.startswith("frame=")
    ]
    if not counts or counts[-1] <= 0:
        raise ValueError(f"Cannot estimate FPS: no frames decoded from {video_path}")
    return float(counts[-1])


def read_video_metadata(video_path):
    """Probe original dimensions/FPS, estimating FPS by decoding one second if needed."""
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate",
        "-of", "json", str(video_path),
    ], capture_output=True, text=True, check=True)
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {video_path}")
    stream = streams[0]
    width, height = int(stream.get("width", 0)), int(stream.get("height", 0))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid video dimensions in {video_path}: {width}x{height}")

    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            fps = float(Fraction(str(stream.get(key))))
        except (ValueError, ZeroDivisionError):
            continue
        if math.isfinite(fps) and fps > 0:
            break
    else:
        fps = _estimate_fps(video_path)
    return VideoMetadata(width, height, fps)


def frames_per_batch(metadata, ram_gb):
    """Budget batches using processed RGB dimensions; require room for one frame.

    This budgets packed RGB pixels, not total process memory. Leave extra RAM for
    one original decoded frame, Pillow storage, Python objects, FFmpeg and modules.
    """
    if not math.isfinite(ram_gb) or ram_gb <= 0:
        raise ValueError("Video frame RAM budget must be a positive, finite number of GB")
    count = int(ram_gb * 1_000_000_000) // metadata.processed_frame_size_bytes
    if count < 1:
        width, height = metadata.processed_size
        raise ValueError(
            f"Video frame RAM budget is too small for one {width}x{height} "
            f"RGB frame ({metadata.processed_frame_size_bytes} bytes)"
        )
    return count


def read_video_frames(video_path, metadata=None, raw_frames=False):
    """Yield every frame as an RGB PIL image, in decoder order.

    Images wider or taller than 256 pixels are resized to exactly 256x256 using
    OpenCV's bilinear INTER_LINEAR interpolation. Smaller images keep their size.
    No FPS conversion is applied. Close the iterator if stopping early to release
    the decoder process. Metadata may be supplied to avoid probing twice.
    """
    if metadata is None:
        metadata = read_video_metadata(video_path)
    frame_size = metadata.frame_size_bytes
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-noautorotate", "-i", str(video_path), "-map", "0:v:0",
        "-fps_mode", "passthrough", "-c:v", "rawvideo", "-pix_fmt", "rgb24",
        "-f", "rawvideo", "pipe:1",
    ]
    # Inherit stderr so diagnostics cannot fill a second pipe and deadlock decoding.
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    logger.info("Starting command: %s", command)
    try:
        while True:
            data = bytearray()
            while len(data) < frame_size:
                chunk = process.stdout.read(frame_size - len(data))
                if not chunk:
                    logger.debug("Chunk not found: %s", chunk)
                    break
                data.extend(chunk)
            if not data:
                logger.debug("Data not found: %s", data)
                break
            if len(data) != frame_size:
                raise RuntimeError("FFmpeg returned an incomplete frame")
            if raw_frames:
                frame = Image.frombytes("RGB", (metadata.width, metadata.height), bytes(data))
            else:
                if metadata.processed_size != (metadata.width, metadata.height):
                    pixels = np.frombuffer(data, dtype=np.uint8).reshape(
                        metadata.height, metadata.width, 3
                    )
                    pixels = cv2.resize(
                        pixels, metadata.processed_size, interpolation=cv2.INTER_LINEAR
                    )
                    frame = Image.fromarray(pixels)
                    del pixels
                else:
                    frame = Image.frombytes("RGB", (metadata.width, metadata.height), bytes(data))
            del data, chunk
            yield frame
            del frame

        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)
    finally:
        if process.poll() is None:
            process.kill()
        process.stdout.close()
        process.wait()
        logger.info("Command succeeded: %s", command)


def read_video_frame_batches(video_path, ram_gb, metadata=None, progress_bar=None):
    """Yield (zero-based start index, frames) for consecutive RAM-sized batches.

    Batch size is fixed per video; the last batch may be shorter. Every frame is
    included exactly once. Consume and release each list before requesting the next
    batch (the mains clear it), rather than collecting the batches into a list.
    When a progress bar is given via tqdm it is updated per decoded frame.
    """
    if metadata is None:
        metadata = read_video_metadata(video_path)
    batch_size = frames_per_batch(metadata, ram_gb)
    start = 0
    frames = []
    with closing(read_video_frames(video_path, metadata)) as reader:
        for frame in reader:
            frames.append(frame)
            if progress_bar is not None:
                progress_bar.update(1)
            if len(frames) == batch_size:
                yield start, frames
                start += batch_size
                frames = []
        if frames:
            yield start, frames

def read_frame_count(video_path):
    """
    Return the number of video packets (which is basically frames), or None if unknown.
    """
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-count_packets", "-show_entries", "stream=nb_read_packets",
        "-of", "csv=p=0", str(video_path),
    ], capture_output=True, text=True)
    try:
        count = int(result.stdout.strip())
    except ValueError:
        return None
    return count if count > 0 else None


def read_sampled_video_frames(video_path, every_n, metadata=None, progress_bar=None):
    """Yield (frame index, RGB PIL image) for frames 0, every_n, 2*every_n, ... at original size.

    Frame indexes are counted the same way as in read_video_frames so they should match the indexes in the database.
    """
    if every_n < 1:
        raise ValueError("every_n must be 1 or more")
    if metadata is None:
        metadata = read_video_metadata(video_path)
    frame_size = metadata.frame_size_bytes

    # ffmpeg needs "\," so the comma isn't read as the start of a new filter.
    keep_every_n_filter = rf"select=not(mod(n\,{every_n}))"

    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-noautorotate", "-i", str(video_path), "-map", "0:v:0",
        "-vf", keep_every_n_filter,
        "-fps_mode", "passthrough", "-c:v", "rawvideo", "-pix_fmt", "rgb24",
        "-f", "rawvideo", "pipe:1",
    ]
    # Inherit stderr so diagnostics cannot fill a second pipe and deadlock decoding.
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    logger.info("Starting command: %s", command)
    try:
        # Index of the frame in the original video (not in the sampled frames).
        frame_index = 0
        while True:
            data = bytearray()
            while len(data) < frame_size:
                chunk = process.stdout.read(frame_size - len(data))
                if not chunk:
                    break
                data.extend(chunk)
            if not data:
                break
            if len(data) != frame_size:
                raise RuntimeError("FFmpeg returned an incomplete frame")
            frame = Image.frombytes("RGB", (metadata.width, metadata.height), bytes(data))
            del data, chunk
            if progress_bar is not None:
                progress_bar.update(1)
            yield frame_index, frame
            del frame
            # ffmpeg skips frames due to the sampling, so step by every_n
            frame_index += every_n

        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)
        logger.info("Command succeeded: %s", command)
    finally:
        if process.poll() is None:
            process.kill()
        process.stdout.close()
        process.wait()

