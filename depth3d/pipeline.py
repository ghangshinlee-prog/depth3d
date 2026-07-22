"""End-to-end 2D -> 3D conversion orchestration."""
from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from .depth import DepthEstimator
from .effects import apply_view
from .stereo import make_stereo, to_anaglyph, to_sbs
from .video import FrameWriter, iter_frames, mux_audio, video_info

ProgressFn = Callable[[int, int], None]


@dataclass
class Settings:
    model: str = "small"            # small | base | large
    device: str = "auto"            # auto | mps | cuda | cpu
    output_format: str = "sbs"      # sbs | anaglyph
    half_sbs: bool = False          # squeeze SBS to keep 16:9 aspect
    max_disparity: float = 24.0     # 3D strength, in pixels at the working width
    convergence: float = 0.5        # depth that sits on the screen plane (0..1)
    inpaint: str = "telea"          # telea | ns | horizontal
    work_size: Optional[int] = None  # cap longest side during processing (speed)
    smooth: float = 0.2             # temporal depth EMA (0=off) to reduce flicker
    max_frames: Optional[int] = None  # for quick tests
    # Per-eye viewing effects (great on XREAL): zoom magnifies, fisheye bends
    # the frame into a curved immersive dome. Applied identically to both eyes.
    zoom: float = 1.0               # 1.0 = none, e.g. 1.3 = 30% magnify
    fisheye: float = 0.0            # 0 = none, +0.1..0.5 = barrel/dome, negative = pincushion


def _resize_long_side(rgb: np.ndarray, longest: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = longest / max(h, w)
    if scale >= 1.0:
        return rgb
    return cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def convert(input_path: str, output_path: str, settings: Settings = Settings(),
            progress: Optional[ProgressFn] = None,
            estimator: Optional[DepthEstimator] = None) -> str:
    """Convert input_path -> output_path (mp4). Returns output_path.

    Pass an existing `estimator` to reuse a loaded model across many videos
    (e.g. a batch queue); otherwise one is created for this call.
    """
    fps, total = video_info(input_path)
    if settings.max_frames:
        total = min(total, settings.max_frames) if total else settings.max_frames

    if estimator is None:
        estimator = DepthEstimator(model=settings.model, device=settings.device)

    tmpdir = tempfile.mkdtemp(prefix="depth3d_")
    silent = os.path.join(tmpdir, "silent.mp4")
    writer: Optional[FrameWriter] = None
    prev_depth: Optional[np.ndarray] = None

    try:
        for i, frame in enumerate(iter_frames(input_path)):
            if settings.max_frames and i >= settings.max_frames:
                break
            work = frame
            if settings.work_size:
                work = _resize_long_side(frame, settings.work_size)

            depth = estimator.infer(work)
            if depth.shape != frame.shape[:2]:
                depth = cv2.resize(depth, (frame.shape[1], frame.shape[0]),
                                   interpolation=cv2.INTER_CUBIC)
            # Temporal smoothing reduces depth flicker between frames.
            if settings.smooth > 0 and prev_depth is not None and prev_depth.shape == depth.shape:
                depth = settings.smooth * prev_depth + (1 - settings.smooth) * depth
            prev_depth = depth

            left, right = make_stereo(
                frame, depth,
                max_disparity=settings.max_disparity,
                convergence=settings.convergence,
                inpaint=settings.inpaint,
            )
            # Per-eye zoom + fisheye (identical on both eyes to keep 3D aligned).
            if settings.zoom != 1.0 or settings.fisheye != 0.0:
                left = apply_view(left, settings.zoom, settings.fisheye)
                right = apply_view(right, settings.zoom, settings.fisheye)

            if settings.output_format == "anaglyph":
                out_frame = to_anaglyph(left, right)
            else:
                out_frame = to_sbs(left, right, half=settings.half_sbs)

            if writer is None:
                writer = FrameWriter(silent, fps=fps)
            writer.write(out_frame)

            if progress:
                progress(i + 1, total or 0)
    finally:
        if writer is not None:
            writer.close()

    # Re-attach the original audio track if present.
    if not mux_audio(input_path, silent, output_path):
        shutil.copyfile(silent, output_path)
    shutil.rmtree(tmpdir, ignore_errors=True)
    return output_path
