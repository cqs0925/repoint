"""Encode trajectory PNG frames as a verified browser-compatible MP4."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from typing import Sequence

from PIL import Image


def find_ffmpeg() -> Path:
    """Find a system, explicitly configured, or workspace-local FFmpeg."""
    configured = os.environ.get("IMAGEIO_FFMPEG_EXE")
    candidates = [Path(configured)] if configured else []
    system = shutil.which("ffmpeg")
    if system:
        candidates.append(Path(system))
    try:
        import imageio_ffmpeg

        candidates.append(Path(imageio_ffmpeg.get_ffmpeg_exe()))
    except ImportError:
        pass
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    raise RuntimeError(
        "FFmpeg is unavailable. Install imageio-ffmpeg in the environment or "
        "set IMAGEIO_FFMPEG_EXE."
    )


def _verify_mp4(
    ffmpeg: Path, path: Path, size: tuple[int, int], fps: int, frame_count: int
) -> dict:
    """Decode every encoded frame and check its dimensions and timestamps."""
    probe = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    video_lines = [line for line in probe.stderr.splitlines() if "Video:" in line]
    if len(video_lines) != 1:
        raise RuntimeError(f"MP4 must contain exactly one video stream: {probe.stderr}")
    stream = video_lines[0]
    if "Video: h264" not in stream or "yuv420p" not in stream:
        raise RuntimeError(f"Unexpected MP4 video format: {stream}")
    decode = subprocess.run(
        [
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-map", "0:v:0", "-an", "-threads", "2", "-f", "framemd5", "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if decode.returncode:
        raise RuntimeError(f"MP4 decoding failed: {decode.stderr}")
    dimensions = re.search(r"^#dimensions 0:\s*(\d+)x(\d+)$", decode.stdout, re.M)
    time_base = re.search(r"^#tb 0:\s*(\d+)/(\d+)$", decode.stdout, re.M)
    if dimensions is None or tuple(map(int, dimensions.groups())) != size:
        raise RuntimeError("Decoded MP4 dimensions differ from the input PNGs")
    if time_base is None or Fraction(*map(int, time_base.groups())) != Fraction(1, fps):
        raise RuntimeError("Decoded MP4 frame rate differs from the requested frame rate")
    rows = [line.split(",") for line in decode.stdout.splitlines() if line and not line.startswith("#")]
    if len(rows) != frame_count:
        raise RuntimeError(f"MP4 frame count {len(rows)} differs from expected {frame_count}")
    for index, row in enumerate(rows):
        if len(row) != 6 or tuple(map(int, row[:4])) != (0, index, index, 1):
            raise RuntimeError(f"MP4 timestamp mismatch at frame {index}")
    return {
        "codec": "h264",
        "pixel_format": "yuv420p",
        "width": size[0],
        "height": size[1],
        "image_size_px": list(size),
        "fps": fps,
        "frame_count": frame_count,
        "encoded_frame_count": frame_count,
        "duration_ms": frame_count * 1000 // fps,
        "duration_seconds": frame_count / fps,
        "all_frames_decoded": True,
    }


def encode_mp4(
    frame_paths: Sequence[str | Path],
    durations_ms: Sequence[int],
    output: str | Path,
    *,
    fps: int = 25,
) -> dict:
    """Repeat PNG frames to preserve durations exactly, then atomically save MP4.

    At 25 fps, durations must be multiples of 40 ms. For 51 bridge states,
    ``[800] + [120] * 49 + [800]`` encodes 187 frames lasting 7.48 seconds.
    Original PNGs are never modified; a failed encode leaves the old MP4 intact.
    """
    paths = [Path(path) for path in frame_paths]
    durations = list(durations_ms)
    if not paths or len(paths) != len(durations):
        raise ValueError("Provide one positive duration for every input frame")
    if not isinstance(fps, int) or fps <= 0 or 1000 % fps:
        raise ValueError("fps must be a positive integer divisor of 1000")
    tick_ms = 1000 // fps
    if any(not isinstance(duration, int) or duration <= 0 or duration % tick_ms for duration in durations):
        raise ValueError(f"Every duration must be a positive multiple of {tick_ms} ms")
    repetitions = [duration // tick_ms for duration in durations]
    with Image.open(paths[0]) as image:
        size = image.size
    if size[0] % 2 or size[1] % 2:
        raise ValueError("H.264 yuv420p requires even PNG dimensions")
    # Check all inputs before starting an encoder or changing the output file.
    for path in paths:
        with Image.open(path) as image:
            if image.size != size:
                raise ValueError(f"PNG dimensions differ: {path}")
            image.load()
    ffmpeg = find_ffmpeg()
    output = Path(output)
    if output.suffix.lower() != ".mp4":
        raise ValueError("The output must have an .mp4 extension")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{output.stem}.", suffix=".mp4", dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    process = None
    try:
        process = subprocess.Popen(
            [
                str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
                f"{size[0]}x{size[1]}", "-framerate", str(fps), "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-threads", "2", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert process.stdin is not None
        write_error = None
        try:
            for path, repeat in zip(paths, repetitions):
                with Image.open(path) as image:
                    pixels = image.convert("RGB").tobytes()
                for _ in range(repeat):
                    process.stdin.write(pixels)
        except (OSError, ValueError) as error:
            write_error = error
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass
            process.stdin = None
        _, stderr = process.communicate()
        if process.returncode or write_error is not None:
            raise RuntimeError(f"MP4 encoding failed: {stderr.decode(errors='replace')}") from write_error
        result = _verify_mp4(ffmpeg, temporary, size, fps, sum(repetitions))
        result.update({
            "format": "mp4",
            "unique_frame_count": len(paths),
            "frame_durations_ms": durations,
            "sha256": hashlib.sha256(temporary.read_bytes()).hexdigest(),
            "ffmpeg": str(ffmpeg),
        })
        os.replace(temporary, output)
        return result
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.communicate()
        temporary.unlink(missing_ok=True)
