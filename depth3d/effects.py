"""Per-eye viewing effects: zoom + fisheye (barrel) warp.

These are applied to each eye image *independently but identically* (centered on
each eye's own center) so the stereo pair stays vertically aligned — important for
comfortable 3D on glasses like XREAL. Zoom magnifies; fisheye bends the frame into
a curved, immersive "dome" look.
"""
from __future__ import annotations

import cv2
import numpy as np

# Cache remap grids by (h, w, zoom, fisheye) — they're identical every frame.
_GRID_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _build_maps(h: int, w: int, zoom: float, fisheye: float):
    key = (h, w, round(zoom, 4), round(fisheye, 4))
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached

    # Normalized coordinates in [-1, 1], origin at image center.
    xs = (np.arange(w, dtype=np.float32) - (w - 1) / 2) / ((w - 1) / 2)
    ys = (np.arange(h, dtype=np.float32) - (h - 1) / 2) / ((h - 1) / 2)
    gx, gy = np.meshgrid(xs, ys)

    # Fisheye / barrel: pull samples outward with radius so the center bulges.
    # fisheye > 0 = barrel (bulge, dome), < 0 = pincushion.
    if fisheye != 0.0:
        r2 = gx * gx + gy * gy
        factor = 1.0 + fisheye * r2
        gx = gx * factor
        gy = gy * factor

    # Zoom: divide normalized coords so a smaller source region fills the frame.
    if zoom and zoom != 1.0:
        gx = gx / zoom
        gy = gy / zoom

    # Back to pixel coordinates.
    map_x = (gx * ((w - 1) / 2) + (w - 1) / 2).astype(np.float32)
    map_y = (gy * ((h - 1) / 2) + (h - 1) / 2).astype(np.float32)
    _GRID_CACHE[key] = (map_x, map_y)
    return map_x, map_y


def apply_view(img: np.ndarray, zoom: float = 1.0, fisheye: float = 0.0) -> np.ndarray:
    """Apply zoom + fisheye to a single eye image. No-op if both are neutral."""
    if (not zoom or zoom == 1.0) and fisheye == 0.0:
        return img
    h, w = img.shape[:2]
    map_x, map_y = _build_maps(h, w, zoom, fisheye)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT_101)
