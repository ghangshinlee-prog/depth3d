"""Wiggle-GIF generator (roadmap P1-3).

A stereoscopic effect cannot be shown on a flat screen by text or a static image.
A *wiggle* rapidly alternates the left- and right-eye views, and the brain reads
the parallax as depth — on any ordinary monitor, no glasses or headset needed.
This is the single most effective way to demo depth3d in a README or on Reddit.

Input is a converted **SBS** video (depth3d's own output). Each frame is split
back into its left and right halves; the output alternates them at a chosen
wiggle rate while advancing slowly through the clip.

Usage:
    python make_wiggle.py out_sbs.mp4                     # -> out_sbs_wiggle.gif + .mp4
    python make_wiggle.py out_sbs.mp4 --hz 10 --frames 40 --width 480
"""
from __future__ import annotations

import argparse
import os

import imageio.v2 as imageio
import numpy as np


def split_sbs(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a full-SBS frame into (left, right) halves."""
    w = frame.shape[1] // 2
    return frame[:, :w], frame[:, w:2 * w]


def resize_width(img: np.ndarray, width: int) -> np.ndarray:
    if width and img.shape[1] > width:
        import cv2
        h = round(img.shape[0] * width / img.shape[1])
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    # H.264 requires even width/height; crop the last row/column if odd.
    h, w = img.shape[:2]
    return img[: h - (h % 2), : w - (w % 2)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Make a wiggle GIF/MP4 from an SBS video.")
    p.add_argument("sbs_video", help="a depth3d SBS output (full side-by-side)")
    p.add_argument("--out", default=None, help="output basename (default: <input>_wiggle)")
    p.add_argument("--hz", type=float, default=10.0, help="wiggle rate in Hz (default 10)")
    p.add_argument("--frames", type=int, default=40, help="source frames to sample (default 40)")
    p.add_argument("--width", type=int, default=480, help="output width px (default 480)")
    p.add_argument("--step", type=int, default=2, help="source-frame stride (default 2)")
    args = p.parse_args(argv)

    base = args.out or os.path.splitext(args.sbs_video)[0] + "_wiggle"
    reader = imageio.get_reader(args.sbs_video)

    # Each source frame contributes L then R, so playback fps = 2 * wiggle Hz.
    out_fps = max(1, round(2 * args.hz))
    seq: list[np.ndarray] = []
    for i, frame in enumerate(reader):
        if i % args.step:
            continue
        if len(seq) >= args.frames * 2:
            break
        left, right = split_sbs(frame[..., :3])
        seq.append(resize_width(left, args.width))
        seq.append(resize_width(right, args.width))
    reader.close()

    if not seq:
        print("No frames read — is this a full-SBS video?")
        return 1

    gif_path, mp4_path = base + ".gif", base + ".mp4"
    imageio.mimsave(gif_path, seq, fps=out_fps, loop=0)
    imageio.mimsave(mp4_path, seq, fps=out_fps,
                    codec="libx264", macro_block_size=None,
                    output_params=["-pix_fmt", "yuv420p"])
    print(f"wrote {gif_path} and {mp4_path}  "
          f"({len(seq)} frames, {seq[0].shape[1]}x{seq[0].shape[0]}, wiggle {args.hz} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
