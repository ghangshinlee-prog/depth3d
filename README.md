# depth3d — free 2D → 3D video converter

Convert ordinary 2D video into 3D **side-by-side (SBS)** video using monocular
depth estimation. Fully open, runs entirely on your own machine — no cloud, no
account, no per-minute fees. Built for Apple Silicon (MPS); also runs on NVIDIA
(CUDA) and CPU.

<!-- DEMO: wiggle GIF goes here once make_wiggle.py has produced it (roadmap P1-3) -->

## How it works

```
2D video → decode frames → monocular depth (Depth Anything V2)
        → DIBR stereo warp (z-buffered pixel shift) → inpaint occlusion holes
        → optional per-eye zoom + fisheye (for XREAL) → SBS assembly
        → encode + re-mux original audio → 3D SBS video
```

Full technical detail is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Speed — read this before converting a long video

depth3d is currently a **batch tool, not an interactive one.** The pipeline is
rendering-bound (the CPU-side warp and inpaint, not the depth network, are the
bottleneck). Measured on Apple Silicon with the Small model:

| Source video | Approx. conversion time (720p, Small) |
|---|---|
| 30 seconds | ~7–8 min |
| 5 minutes | ~75 min |
| 45-min episode | ~11 hours |
| 2-hour film | ~30 hours |

Queue clips overnight. A GPU port of the warp (projected 3–5× faster) is the top
roadmap item. Use `--work-size 720 --model small --inpaint horizontal` for the
fastest results.

## Model choice and licensing — important

| Model | Quality | License | Commercial use |
|---|---|---|---|
| `small` (default) | Good | Apache-2.0 | **Allowed** |
| `base` | Better | CC-BY-NC-4.0 | **Non-commercial only** |
| `large` | Best | CC-BY-NC-4.0 | **Non-commercial only** |

**`small` is the default and the only checkpoint usable in a paid or
commercially-sponsored product.** `base`/`large` improve quality for personal and
research use, and the tool prints a warning when you select them.

## Setup (Apple Silicon, no Homebrew needed)

```bash
cd depth3d
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

`imageio-ffmpeg` bundles a static ffmpeg, so you don't need to install ffmpeg
separately. The depth model (~100 MB for `small`) downloads on first run.

## CLI

```bash
# quick test: first 60 frames, low-res depth for speed
python -m depth3d.cli input.mp4 out_3d.mp4 --max-frames 60 --work-size 720

# full convert (Small model, default)
python -m depth3d.cli input.mp4 out_3d.mp4 --disparity 18

# XREAL glasses: gentle depth, magnified, dome-warped
python -m depth3d.cli input.mp4 out_3d.mp4 --disparity 16 --zoom 1.3 --fisheye 0.25

# anaglyph to eyeball the depth with red/cyan glasses (no headset needed)
python -m depth3d.cli input.mp4 out_anaglyph.mp4 --format anaglyph
```

Key options: `--model {small,base,large}`, `--disparity <px>` (3D strength),
`--convergence 0..1` (what sits on the screen plane), `--zoom` / `--fisheye`
(per-eye viewing transform for AR glasses), `--work-size <px>` (downscale depth
pass for speed), `--smooth 0..1` (reduce depth flicker),
`--inpaint {telea,ns,horizontal}`.

## Web UI

```bash
python -m depth3d.web      # → http://localhost:8000
```

Upload one or many clips, pick settings, watch per-job progress, download the SBS
results. Multiple files queue up and share one loaded model.

## Viewing the output

Full SBS plays in: VLC (Video → Stereoscopic 3D), most 3D TVs, XREAL/Viture/Rokid
glasses, and Quest via SBS-capable players (Skybox, Moon VR Player). Anaglyph
plays anywhere with red/cyan glasses.

## Tuning tips

- Too strong / eye strain → lower `--disparity` (try 12–18).
- Objects floating wrong way → adjust `--convergence` (0.4–0.6 is typical).
- Flickery depth between frames → raise `--smooth` (0.3–0.5).
- Too slow → `--work-size 720 --model small --inpaint horizontal`.

## More

- [ARCHITECTURE.md](ARCHITECTURE.md) — how each stage works, the math, benchmarks, limits
- [ROADMAP.md](ROADMAP.md) — what's planned and in what order
- [CLAUDE.md](CLAUDE.md) — working context and hard constraints for contributors
- License: [Apache-2.0](LICENSE)
