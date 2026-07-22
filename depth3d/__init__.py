"""depth3d — convert 2D video to 3D (stereoscopic SBS) using monocular depth.

Pipeline: decode -> monocular depth (Depth Anything V2) -> DIBR stereo warp
-> inpaint occlusion holes -> side-by-side assembly -> encode + mux audio.
"""

from .depth import DepthEstimator, pick_device
from .stereo import make_stereo, to_sbs, to_anaglyph
from .pipeline import convert

__all__ = [
    "DepthEstimator",
    "pick_device",
    "make_stereo",
    "to_sbs",
    "to_anaglyph",
    "convert",
]
__version__ = "0.1.0"
