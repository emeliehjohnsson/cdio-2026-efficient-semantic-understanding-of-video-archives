"""Build one MP4 and record where each source video appears in it."""

from fractions import Fraction
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def _encode_clip(source, output, frame_filter):
    progress = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-xerror",
            "-noautorotate", "-i", str(source), "-map", "0:v:0", "-an",
            "-vf", f"scale=256:256:flags=bilinear,setsar=1,{frame_filter}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-bf", "0", "-fps_mode", "passthrough", "-nostats", "-progress", "pipe:1",
            str(output),
        ],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout
    counts = [int(line.partition("=")[2]) for line in progress.splitlines() if line.startswith("frame=")]
    if not counts or counts[-1] <= 0:
        raise ValueError(f"No frames encoded from {source}")
    return counts[-1]


def concatenate_videos(sources, output_path, fps, *, timing):
    """Join the source videos and return their half-open intervals in output frames."""
    fps = Fraction(str(fps)).limit_denominator()
    if fps <= 0:
        raise ValueError("dataset_fps must be positive")
    if timing == "frames":
        frame_filter = f"settb={1 / fps},setpts=N,fps={fps}"
    elif timing == "playback_speed":
        frame_filter = f"setpts=PTS-STARTPTS,fps={fps}:eof_action=pass"
    else:
        raise ValueError('Set concatenated_split_timing to "frames" or "playback_speed" in src/config.py')

    source_ranges = []
    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        workdir = Path(temp_dir)
        manifest = workdir / "clips.ffconcat"
        start_frame = 0
        start_us = 0
        with manifest.open("w", encoding="utf-8") as listing:
            listing.write("ffconcat version 1.0\n")
            for index, source in enumerate(sources):
                clip = workdir / f"clip_{index:06d}.mp4"
                stop_frame = start_frame + _encode_clip(source, clip, frame_filter)
                source_ranges.append((source.stem, start_frame, stop_frame))
                # Round cumulative times to FFmpeg's microsecond time base so rounding
                # at each join does not accumulate across a long split.
                stop_us = round(stop_frame * 1_000_000 / fps)
                seconds, microseconds = divmod(stop_us - start_us, 1_000_000)
                listing.write(f"file {clip.name}\nduration {seconds}.{microseconds:06d}\n")
                start_frame, start_us = stop_frame, stop_us

        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-nostdin", "-xerror",
                "-f", "concat", "-i", str(manifest), "-map", "0:v:0", "-c:v", "copy",
                str(output_path),
            ],
            check=True,
        )
    return source_ranges
