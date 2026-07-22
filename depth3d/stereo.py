"""Depth-Image-Based Rendering (DIBR): turn an image + depth map into a stereo pair.

We forward-warp each pixel horizontally by a disparity derived from depth, using a
z-buffer (nearer pixels win) so occlusions are handled correctly, then inpaint the
small holes that appear where the background is newly revealed.
"""
from __future__ import annotations

import cv2
import numpy as np


def depth_to_disparity(depth: np.ndarray, max_disparity: float,
                       convergence: float) -> np.ndarray:
    """Map depth [0,1] (1=near) to per-pixel horizontal disparity in pixels.

    convergence is the depth that sits exactly on the screen plane (zero parallax).
    Objects nearer than it pop out; farther objects sit behind the screen.
    """
    return (depth - convergence) * float(max_disparity)


def _forward_warp(img: np.ndarray, dst_x: np.ndarray,
                  depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Warp img so source pixel (y,x) lands at (y, dst_x[y,x]). Z-buffered by depth."""
    h, w = img.shape[:2]
    c = img.shape[2]
    out = np.zeros((h, w, c), dtype=img.dtype)
    filled = np.zeros((h, w), dtype=bool)

    ys = np.repeat(np.arange(h), w)
    xs = np.tile(np.arange(w), h)
    dxi = np.rint(dst_x).astype(np.int64).ravel()
    valid = (dxi >= 0) & (dxi < w)

    # Draw far pixels first so that near pixels overwrite them (painter's z-buffer).
    order = np.argsort(depth.ravel(), kind="stable")  # ascending: far -> near
    keep = valid[order]
    ys_o = ys[order][keep]
    xs_o = xs[order][keep]
    dx_o = dxi[order][keep]

    out[ys_o, dx_o] = img[ys_o, xs_o]
    filled[ys_o, dx_o] = True
    return out, filled


def _fill_holes(img: np.ndarray, filled: np.ndarray, method: str = "telea") -> np.ndarray:
    holes = ~filled
    if not holes.any():
        return img
    if method == "horizontal":
        return _horizontal_fill(img, filled)
    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    mask = holes.astype(np.uint8)
    return cv2.inpaint(img, mask, 3, flag)


def _horizontal_fill(img: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """Fast hole fill: propagate the nearest valid pixel along each row."""
    out = img.copy()
    h, w = filled.shape
    idx = np.where(filled, np.arange(w)[None, :], -1)
    # Forward fill (carry last valid index rightward).
    fwd = np.maximum.accumulate(idx, axis=1)
    # Backward fill (carry next valid index leftward).
    rev = np.flip(np.maximum.accumulate(np.flip(np.where(filled, np.arange(w)[None, :], -1), 1), 1), 1)
    rows = np.arange(h)[:, None]
    for src in (fwd, rev):
        need = (~filled) & (src >= 0)
        ys, xs = np.where(need)
        out[ys, xs] = img[ys, src[ys, xs]]
        filled = filled | need
    return out


def make_stereo(rgb: np.ndarray, depth: np.ndarray, *,
                max_disparity: float = 24.0, convergence: float = 0.5,
                inpaint: str = "telea") -> tuple[np.ndarray, np.ndarray]:
    """Return (left, right) RGB views for the given frame and depth map."""
    disp = depth_to_disparity(depth, max_disparity, convergence)
    h, w = rgb.shape[:2]
    xs = np.broadcast_to(np.arange(w, dtype=np.float32), (h, w))
    # Split the disparity between the two eyes so the screen plane stays centered.
    left, lf = _forward_warp(rgb, xs + disp * 0.5, depth)
    right, rf = _forward_warp(rgb, xs - disp * 0.5, depth)
    left = _fill_holes(left, lf, inpaint)
    right = _fill_holes(right, rf, inpaint)
    return left, right


def to_sbs(left: np.ndarray, right: np.ndarray, half: bool = False) -> np.ndarray:
    """Assemble a side-by-side frame. half=True squeezes each eye to keep 16:9."""
    if half:
        h, w = left.shape[:2]
        left = cv2.resize(left, (w // 2, h), interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, (w // 2, h), interpolation=cv2.INTER_AREA)
    return np.concatenate([left, right], axis=1)


def to_anaglyph(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Red/cyan anaglyph (RGB in, RGB out) for quick verification on any screen."""
    out = np.empty_like(left)
    out[..., 0] = left[..., 0]    # Red channel from the left eye
    out[..., 1] = right[..., 1]   # Green + Blue from the right eye
    out[..., 2] = right[..., 2]
    return out
