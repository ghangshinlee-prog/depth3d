"""Throughput sweep for the paper's Table 1.

Measures steady-state per-frame rates on this machine for each depth backbone,
source resolution, and work_size. Reports model-load time, depth-only fps, and
full-pipeline fps (depth + DIBR + inpaint + SBS assembly). Writes a Markdown
table to paper/table1_results.md.
"""
from __future__ import annotations

import time
import platform
import numpy as np
import torch

from depth3d.depth import DepthEstimator, pick_device
from depth3d.stereo import make_stereo, to_sbs
from depth3d.effects import apply_view

WARMUP = 3        # frames to discard (first-call / lazy-alloc overhead)
MEASURE = 18      # frames to time


def synth_frame(h: int, w: int, seed: int) -> np.ndarray:
    """A textured frame with a moving disc, so depth has something to chew on."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    scale = 8 + (yy / h) * 40
    checker = (((xx / scale).astype(int) + (yy / scale).astype(int)) % 2)
    f = np.zeros((h, w, 3), np.uint8)
    f[..., 0] = 40 + checker * 60
    f[..., 1] = 60 + checker * 50
    f[..., 2] = 90 + checker * 40
    cx, cy = int(w * (0.2 + 0.6 * (seed % 10) / 10)), h // 2
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 < (min(h, w) * 0.15) ** 2
    f[disc] = (255, 120, 60)
    return f


def bench(model: str, src_hw: tuple[int, int], work_size, viewfx: bool):
    h, w = src_hw
    t0 = time.time()
    est = DepthEstimator(model=model)
    load_s = time.time() - t0

    frames = [synth_frame(h, w, i) for i in range(WARMUP + MEASURE)]

    def long_side_resize(img, longest):
        import cv2
        s = longest / max(img.shape[:2])
        if s >= 1.0:
            return img
        return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)))

    # Depth-only timing
    depth_times, full_times = [], []
    for i, fr in enumerate(frames):
        work = long_side_resize(fr, work_size) if work_size else fr
        td = time.time()
        d = est.infer(work)
        if est.device == "mps":
            torch.mps.synchronize()
        dt = time.time() - td

        import cv2
        if d.shape != fr.shape[:2]:
            d = cv2.resize(d, (w, h))
        tf = time.time()
        L, R = make_stereo(fr, d, max_disparity=24, convergence=0.5, inpaint="telea")
        if viewfx:
            L = apply_view(L, 1.3, 0.3); R = apply_view(R, 1.3, 0.3)
        _ = to_sbs(L, R)
        ft = dt + (time.time() - tf)

        if i >= WARMUP:
            depth_times.append(dt)
            full_times.append(ft)

    depth_fps = len(depth_times) / sum(depth_times)
    full_fps = len(full_times) / sum(full_times)
    return load_s, depth_fps, full_fps


def main():
    configs = [
        # model,  source res,   work_size
        ("small", (360, 640),   384),
        ("small", (360, 640),   0),
        ("base",  (360, 640),   384),
        ("base",  (360, 640),   0),
        ("large", (360, 640),   384),
        ("small", (720, 1280),  720),
        ("base",  (720, 1280),  720),
        ("large", (720, 1280),  720),
    ]
    rows = []
    print(f"device={pick_device('auto')}  torch={torch.__version__}\n")
    for model, hw, ws in configs:
        load_s, dfps, ffps = bench(model, hw, ws, viewfx=False)
        ws_label = ws if ws else "native"
        res = f"{hw[1]}x{hw[0]}"
        print(f"{model:5s} {res:9s} ws={str(ws_label):6s} | load {load_s:5.1f}s | "
              f"depth {dfps:5.1f} fps | full {ffps:5.1f} fps")
        rows.append((model, res, ws_label, load_s, dfps, ffps))

    # viewing-transform overhead at one operating point
    _, _, ffps_plain = bench("small", (720, 1280), 720, viewfx=False)
    _, _, ffps_fx = bench("small", (720, 1280), 720, viewfx=True)
    overhead = 100 * (ffps_plain - ffps_fx) / ffps_plain

    chip = platform.processor() or "Apple Silicon"
    lines = [
        f"# Table 1 results (device: {pick_device('auto')}, torch {torch.__version__})",
        "",
        "| Backbone | Source res | work_size | Model load (s) | Depth fps | Full pipeline fps |",
        "|----------|-----------|-----------|----------------|-----------|-------------------|",
    ]
    for m, res, ws, ls, dfps, ffps in rows:
        lines.append(f"| {m.capitalize()} | {res} | {ws} | {ls:.1f} | {dfps:.1f} | {ffps:.1f} |")
    lines += [
        "",
        f"Per-eye viewing transform (zoom+fisheye) overhead at small/1280x720/ws=720: "
        f"{overhead:.1f}% throughput reduction "
        f"({ffps_plain:.1f} -> {ffps_fx:.1f} fps).",
        "",
        "Steady state over %d frames after %d warm-up frames. 'Full pipeline' = "
        "depth + DIBR warp + Telea inpaint + SBS assembly (excludes encode/mux)."
        % (MEASURE, WARMUP),
    ]
    out = "paper/table1_results.md"
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
