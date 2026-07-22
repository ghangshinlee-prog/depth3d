"""Command-line interface: python -m depth3d.cli input.mp4 output.mp4 [options]."""
from __future__ import annotations

import argparse
import sys
import time

from .pipeline import Settings, convert


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="depth3d",
        description="Convert a 2D video into 3D side-by-side (SBS) using monocular depth.",
    )
    p.add_argument("input", help="input video file")
    p.add_argument("output", help="output mp4 file")
    p.add_argument("--model", default="small", choices=["small", "base", "large"],
                   help="depth model size (default: small)")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--format", dest="output_format", default="sbs",
                   choices=["sbs", "anaglyph"], help="output 3D format")
    p.add_argument("--half-sbs", action="store_true", help="squeeze SBS to keep 16:9")
    p.add_argument("--disparity", dest="max_disparity", type=float, default=24.0,
                   help="3D strength in pixels (default: 24)")
    p.add_argument("--convergence", type=float, default=0.5,
                   help="screen-plane depth 0..1 (default: 0.5)")
    p.add_argument("--inpaint", default="telea", choices=["telea", "ns", "horizontal"])
    p.add_argument("--work-size", type=int, default=None,
                   help="cap longest side during depth inference for speed")
    p.add_argument("--smooth", type=float, default=0.2,
                   help="temporal depth smoothing 0..1 (default: 0.2)")
    p.add_argument("--zoom", type=float, default=1.0,
                   help="per-eye magnification, e.g. 1.3 (default: 1.0 = none)")
    p.add_argument("--fisheye", type=float, default=0.0,
                   help="per-eye barrel/dome warp, e.g. 0.25 (default: 0 = none)")
    p.add_argument("--max-frames", type=int, default=None,
                   help="only process the first N frames (quick test)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings(
        model=args.model, device=args.device,
        output_format=args.output_format, half_sbs=args.half_sbs,
        max_disparity=args.max_disparity, convergence=args.convergence,
        inpaint=args.inpaint, work_size=args.work_size,
        smooth=args.smooth, max_frames=args.max_frames,
        zoom=args.zoom, fisheye=args.fisheye,
    )

    start = time.time()
    last = [0.0]

    def progress(done: int, total: int):
        now = time.time()
        if now - last[0] < 0.5 and done != total:
            return
        last[0] = now
        bar = f"{done}/{total}" if total else f"{done}"
        rate = done / max(now - start, 1e-6)
        sys.stderr.write(f"\r[depth3d] {bar} frames  ({rate:.1f} fps)   ")
        sys.stderr.flush()

    convert(args.input, args.output, settings, progress=progress)
    sys.stderr.write(f"\n[depth3d] done in {time.time() - start:.1f}s -> {args.output}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
