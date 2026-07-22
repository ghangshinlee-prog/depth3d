"""Monocular depth estimation using Depth Anything V2 (Hugging Face transformers).

Output convention: depth in [0, 1] where 1 = nearest, 0 = farthest.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# Friendly aliases -> HF model repos. Larger = better quality, slower.
MODELS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Large-hf",
}

# Checkpoint licensing. Only Small is Apache-2.0 and permits commercial use;
# Base/Large/Giant are CC-BY-NC-4.0 (non-commercial only). See ARCHITECTURE.md
# §3.2. `small` must remain the default and the warning must not be removed.
COMMERCIAL_OK = {"small"}
NONCOMMERCIAL = {"base", "large", "giant"}


def pick_device(prefer: str = "auto") -> str:
    """Resolve the torch device string. 'auto' prefers MPS (Apple) > CUDA > CPU."""
    if prefer and prefer != "auto":
        return prefer
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class DepthEstimator:
    """Wraps a Depth Anything V2 checkpoint for per-frame depth inference."""

    def __init__(self, model: str = "small", device: str = "auto",
                 fp16: bool = True):
        # Warn (do not block) when a non-commercial checkpoint is selected, so
        # nobody ships a paid product on a CC-BY-NC weight by accident.
        if model in NONCOMMERCIAL:
            warnings.warn(
                f"Depth-Anything-V2-{model.capitalize()} is licensed CC-BY-NC-4.0 "
                f"(non-commercial use only). Do NOT use it in any paid or "
                f"commercially-sponsored product. Use model='small' (Apache-2.0) "
                f"for commercial use.",
                stacklevel=2,
            )
        self.device = pick_device(device)
        repo = MODELS.get(model, model)
        self.processor = AutoImageProcessor.from_pretrained(repo)
        self.model = AutoModelForDepthEstimation.from_pretrained(repo)
        self.model = self.model.to(self.device).eval()
        # Half precision is a big speedup on MPS/CUDA and fine for depth.
        self.dtype = torch.float16 if (fp16 and self.device in ("mps", "cuda")) else torch.float32
        if self.dtype == torch.float16:
            self.model = self.model.half()

    @torch.no_grad()
    def infer(self, rgb: np.ndarray) -> np.ndarray:
        """rgb: HxWx3 uint8 array. Returns HxW float32 depth in [0,1] (1=near)."""
        h, w = rgb.shape[:2]
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, self.dtype)
        pred = self.model(pixel_values=pixel_values).predicted_depth  # (1, h', w')
        # Resize back to the source resolution. Cast to float for interpolate.
        depth = torch.nn.functional.interpolate(
            pred.unsqueeze(1).float(), size=(h, w),
            mode="bicubic", align_corners=False,
        ).squeeze().cpu().numpy().astype(np.float32)
        # Depth Anything outputs inverse-depth-like values (larger = nearer).
        dmin, dmax = float(depth.min()), float(depth.max())
        depth = (depth - dmin) / (dmax - dmin + 1e-6)
        return depth
