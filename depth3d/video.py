"""Video decode/encode helpers built on imageio + a bundled ffmpeg binary.

No system ffmpeg required: imageio-ffmpeg ships a static binary we reuse for muxing.
"""
from __future__ import annotations

import subprocess
from typing import Iterator

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np


def ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def video_info(path: str) -> tuple[float, int]:
    """Return (fps, frame_count). frame_count may be an estimate for some files."""
    reader = imageio.get_reader(path)
    meta = reader.get_meta_data()
    fps = float(meta.get("fps", 30.0))
    try:
        n = reader.count_frames()
    except Exception:
        n = int(meta.get("duration", 0) * fps) or 0
    reader.close()
    return fps, n


def iter_frames(path: str) -> Iterator[np.ndarray]:
    """Yield RGB uint8 frames."""
    reader = imageio.get_reader(path)
    try:
        for frame in reader:
            yield frame[..., :3]
    finally:
        reader.close()


class FrameWriter:
    """Write RGB frames to an H.264 mp4 (no audio)."""

    def __init__(self, path: str, fps: float, quality: int = 8):
        self.writer = imageio.get_writer(
            path, fps=fps, codec="libx264", quality=quality,
            macro_block_size=None, ffmpeg_log_level="error",
            output_params=["-pix_fmt", "yuv420p"],
        )

    def write(self, frame: np.ndarray) -> None:
        self.writer.append_data(frame)

    def close(self) -> None:
        self.writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def mux_audio(src_with_audio: str, silent_video: str, out_path: str) -> bool:
    """Copy the audio track from src into silent_video -> out_path. Returns ok."""
    cmd = [
        ffmpeg_exe(), "-y",
        "-i", silent_video, "-i", src_with_audio,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "aac", "-shortest",
        out_path,
    ]
    proc = subprocess.run(cmd, capture_output=True)
    return proc.returncode == 0
