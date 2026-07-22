# depth3d — Technical Architecture

**Version:** 0.1.0
**Last updated:** July 2026
**Audience:** contributors, technical reviewers, and anyone evaluating the system

This document describes how depth3d converts an ordinary 2D video into a
stereoscopic 3D side-by-side (SBS) video. It covers the pipeline stage by stage,
the mathematics behind each transform, the measured performance characteristics,
and the known limitations.

---

## 1. What the product does

**Input:** any 2D video file (mp4, mov, mkv — anything ffmpeg can decode).

**Output:** a stereoscopic video where each frame contains two horizontally
adjacent images, one for the left eye and one for the right eye. Played on a VR
headset, AR glasses, or a 3D TV, the viewer perceives depth.

**The core problem:** a 2D video contains one viewpoint. Stereoscopic vision
requires two, separated by roughly the human interpupillary distance (~63 mm).
depth3d synthesizes the missing second viewpoint by estimating how far each
pixel is from the camera, then shifting pixels horizontally in proportion to
that distance — near objects shift more, far objects shift less. This is the
same parallax cue the human visual system uses.

**The design constraint:** everything runs locally on consumer hardware, with no
cloud dependency and no proprietary components.

---

## 2. Pipeline overview

```
                    ┌─────────────────────────────────────────────┐
  input.mp4  ───►   │  1. DECODE          video.py                │
                    │     imageio + bundled ffmpeg                 │
                    │     → RGB uint8 frames, one at a time        │
                    └──────────────────┬──────────────────────────┘
                                       │  HxWx3 frame
                    ┌──────────────────▼──────────────────────────┐
                    │  2. DEPTH           depth.py                 │
                    │     Depth Anything V2 (GPU: MPS/CUDA/CPU)    │
                    │     → HxW float32 in [0,1], 1 = nearest      │
                    └──────────────────┬──────────────────────────┘
                                       │  depth map
                    ┌──────────────────▼──────────────────────────┐
                    │  3. TEMPORAL SMOOTH  pipeline.py             │
                    │     EMA against previous frame's depth       │
                    │     → reduces inter-frame flicker            │
                    └──────────────────┬──────────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────────────┐
                    │  4. DIBR STEREO WARP  stereo.py              │
                    │     depth → disparity → z-buffered forward   │
                    │     warp, once per eye                       │
                    │     → left view, right view (+ hole masks)   │
                    └──────────────────┬──────────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────────────┐
                    │  5. HOLE FILL        stereo.py               │
                    │     inpaint disocclusion gaps                │
                    │     (Telea / Navier-Stokes / horizontal)     │
                    └──────────────────┬──────────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────────────┐
                    │  6. VIEWING TRANSFORM (optional) effects.py  │
                    │     per-eye zoom + fisheye for OST glasses   │
                    └──────────────────┬──────────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────────────┐
                    │  7. ASSEMBLE + ENCODE  stereo.py, video.py   │
                    │     concatenate L|R → H.264 mp4              │
                    │     → remux original audio track             │
                    └──────────────────┬──────────────────────────┘
                                       │
  out_3d.mp4  ◄────────────────────────┘
```

Frames are streamed one at a time. Memory usage is bounded by a single frame
plus the model weights — a 2-hour source video uses no more RAM than a 10-second
clip.

---

## 3. Stage detail

### 3.1 Decode (`video.py`)

`iter_frames()` is a generator yielding RGB uint8 arrays. `video_info()` reads
fps and frame count up front so progress reporting has a denominator.

The project depends on `imageio-ffmpeg`, which ships a **static ffmpeg binary**.
Users do not need Homebrew, apt, or a system ffmpeg install. This matters more
than it sounds: "install ffmpeg first" is where most non-technical users abandon
a video tool.

### 3.2 Monocular depth estimation (`depth.py`)

The `DepthEstimator` class wraps a Depth Anything V2 checkpoint loaded through
Hugging Face `transformers`.

```python
depth = estimator.infer(rgb)   # HxWx3 uint8 → HxW float32 in [0,1]
```

Three things happen inside `infer()`:

1. The frame goes through the model's `AutoImageProcessor` (resize + normalize).
2. Inference runs under `torch.no_grad()` in fp16 on GPU, fp32 on CPU.
3. The raw prediction is bilinearly upsampled back to source resolution and
   **min-max normalized per frame** to `[0, 1]`.

**Output convention:** `1.0 = nearest`, `0.0 = farthest`. Depth Anything emits
inverse-depth-like values (larger = nearer), so no inversion is needed — only
normalization.

**Device selection** (`pick_device`) prefers Apple MPS → CUDA → CPU. On Apple
Silicon this uses the unified-memory GPU with no explicit host↔device copies.

**Per-frame normalization is a deliberate tradeoff.** It makes each frame's
depth range well-conditioned regardless of scene content, but it means depth is
*relative*, not metric, and the mapping shifts when the scene's depth range
changes (e.g., a cut from a close-up to a landscape). Section 3.4 discusses the
consequences.

#### Model licensing — critical

| Checkpoint | Parameters | License | Commercial use |
|---|---|---|---|
| Depth-Anything-V2-Small | 25M | Apache-2.0 | **Permitted** |
| Depth-Anything-V2-Base | 97M | CC-BY-NC-4.0 | **Prohibited** |
| Depth-Anything-V2-Large | 335M | CC-BY-NC-4.0 | **Prohibited** |
| Depth-Anything-V2-Giant | 1.3B | CC-BY-NC-4.0 | **Prohibited** |

Any paid product, paid service, or commercially-sponsored deployment built on
depth3d **must use the Small checkpoint only**. The Base and Large options
remain available in the CLI for personal and research use, and the software
warns when they are selected. See `ROADMAP.md` for the planned migration to
Video Depth Anything Small (Apache-2.0), which additionally provides temporal
consistency natively.

### 3.3 Temporal stabilization (`pipeline.py`)

Because depth is estimated independently per frame, a static object can receive
slightly different depth values on consecutive frames. In stereo this reads as
shimmer or "boiling" — objects appear to breathe toward and away from the
viewer.

depth3d applies an exponential moving average:

```
depth_t ← α · depth_{t-1} + (1 − α) · depth_t_raw       where α = settings.smooth
```

`α = 0.2` by default. Raising it to 0.3–0.5 suppresses more flicker at the cost
of lag on fast motion — a moving object's depth trails its pixels, producing a
subtle depth smear.

This is a mitigation, not a solution. The proper fix is a depth model with
built-in temporal modeling (see roadmap).

### 3.4 Depth-to-disparity mapping (`stereo.py`)

Disparity is the horizontal offset between where a point appears in the left eye
versus the right eye. depth3d uses a linear model with an explicit convergence
plane:

```
disparity(x, y) = (depth(x, y) − convergence) × max_disparity
```

Two parameters control the entire 3D effect:

**`convergence` (0..1, default 0.5)** — the depth value that receives zero
disparity. Content at this depth sits *on the screen plane*. Content nearer
(depth > convergence) gets positive disparity and appears to pop out toward the
viewer; content farther gets negative disparity and recedes behind the screen.

**`max_disparity` (pixels, default 24)** — the strength of the effect. This is
the total pixel range across the full depth span.

The disparity is then **split evenly between the two eyes**:

```
left  view: each pixel moves to  x + disparity/2
right view: each pixel moves to  x − disparity/2
```

Splitting rather than warping one eye by the full amount keeps the screen plane
centered and halves the maximum warp distance per eye, which reduces the size of
disocclusion holes.

**Why disparity is in pixels, not physical units.** Because monocular depth is
relative, not metric, there is no principled conversion to a real-world
interocular baseline. `max_disparity` is therefore an artistic control tuned by
eye. Values of 12–18 px are comfortable for most viewers; 24 px is punchy;
beyond ~40 px most people experience eye strain because the vergence demand
exceeds what the brain will fuse comfortably.

### 3.5 Z-buffered forward warp (`stereo.py::_forward_warp`)

This is the geometric heart of the system, and the part that most naive
implementations get wrong.

Forward warping moves each source pixel to a new destination column. When two
source pixels land on the same destination — which happens whenever a near
object passes in front of a far one — the **nearer one must win**. Otherwise
backgrounds bleed through foreground objects.

depth3d resolves this with a painter's-algorithm z-buffer:

```python
order = np.argsort(depth.ravel(), kind="stable")   # ascending: far → near
out[ys[order], dst_x[order]] = img[ys[order], xs[order]]
```

Sorting all pixels by depth ascending and writing in that order means far pixels
are written first and near pixels overwrite them. Correct occlusion falls out of
the write order — no explicit depth buffer comparison needed.

A boolean `filled` mask records which destination pixels received a source
pixel. Everything else is a hole.

**Complexity:** O(HW log HW) per eye per frame from the sort, plus O(HW) for the
scatter. On a 1280×720 frame that is ~920k elements sorted twice per frame. This
is the throughput bottleneck (Section 4).

### 3.6 Disocclusion hole filling (`stereo.py::_fill_holes`)

When the viewpoint shifts sideways, surfaces previously hidden behind foreground
objects become visible. The source frame has no data for them. These appear as
thin vertical slivers adjacent to depth discontinuities.

Three strategies are available:

| Method | Algorithm | Speed | Quality |
|---|---|---|---|
| `telea` (default) | OpenCV Fast Marching inpaint | Moderate | Best on textured backgrounds |
| `ns` | OpenCV Navier-Stokes inpaint | Slowest | Better on smooth gradients |
| `horizontal` | Nearest-valid-pixel row propagation | Fastest | Visible streaking on detail |

The `horizontal` method is a fully vectorized two-pass scan using
`np.maximum.accumulate` forward and backward along each row, then filling from
whichever direction has a valid neighbor. It is roughly an order of magnitude
faster than the OpenCV inpainters and is the right choice for previews and
batch runs where speed dominates.

### 3.7 Per-eye viewing transform (`effects.py`) — the differentiating feature

This stage does not exist in other 2D-to-3D converters, and it exists because of
a specific hardware problem.

Optical see-through AR glasses such as XREAL present a virtual screen at a fixed
angular size — often equivalent to a 100-inch display at 4 metres. Users
frequently want the image to fill more of their field of view, or to feel
enveloping rather than like a rectangle floating in space.

`apply_view()` applies two composed transforms to each eye:

**Zoom** — divide normalized coordinates by the zoom factor so a smaller source
region fills the output frame.

```
(gx, gy) ← (gx, gy) / zoom
```

**Fisheye / barrel warp** — scale coordinates by a radial factor so the center
bulges outward, producing a curved, dome-like presentation.

```
r² = gx² + gy²
factor = 1 + fisheye · r²
(gx, gy) ← (gx · factor, gy · factor)
```

Positive `fisheye` gives barrel distortion (dome); negative gives pincushion.

**The critical property: both eyes receive the identical transform, each
centered on its own image center.** Because both transforms are radially
symmetric about the center and depend only on `(gx, gy)`, a point at row `y` in
the left eye maps to the same row `y` in the right eye. **Vertical alignment is
preserved exactly.** This matters because vertical disparity between the eyes
is the single most reliable way to induce eye strain and nausea in stereoscopic
content — the human visual system tolerates horizontal disparity (that is what
depth *is*) but has almost no tolerance for vertical misalignment.

Implementation note: the remap grids depend only on `(h, w, zoom, fisheye)`,
which are constant for a given run. They are computed once and cached in
`_GRID_CACHE`, so the per-frame cost is a single `cv2.remap` call.

### 3.8 SBS assembly and audio (`stereo.py`, `video.py`)

**Full SBS** (`to_sbs(half=False)`) concatenates the two eye images
horizontally. A 1920×1080 source produces a 3840×1080 output. Each eye retains
full horizontal resolution.

**Half SBS** (`half=True`) squeezes each eye to half width before concatenating,
keeping the output at the source's 16:9 frame size. This halves horizontal
resolution per eye but is the format many 3D TVs and some players expect.

**Anaglyph** (`to_anaglyph`) composes the red channel from the left eye and the
green/blue channels from the right, producing a red/cyan image viewable on any
ordinary screen with cardboard glasses. This is primarily a **debugging and
preview** format — it lets a developer verify depth polarity and disparity
strength without a headset.

**Audio.** Frames are encoded to a silent H.264 mp4 first, then `mux_audio()`
invokes the bundled ffmpeg to copy the original audio track into the final file:

```
ffmpeg -i silent.mp4 -i source.mp4 -map 0:v:0 -map 1:a:0? -c:v copy -c:a aac -shortest out.mp4
```

The `?` on `1:a:0?` makes the audio stream optional, so silent source videos do
not fail. If muxing fails for any reason the silent video is copied through
rather than losing the conversion entirely.

---

## 4. Performance characteristics

### 4.1 Measured throughput

Apple Silicon, MPS backend, PyTorch 2.8.0. Steady state over 18 frames after 3
warm-up frames. "Full pipeline" = depth + DIBR + Telea inpaint + SBS assembly,
excluding encode and mux.

| Backbone | Source res | work_size | Model load (s) | Depth fps | Full pipeline fps |
|----------|-----------|-----------|----------------|-----------|-------------------|
| Small | 640×360 | 384 | 1.0 | 33.1 | 8.3 |
| Small | 640×360 | native | 0.9 | 28.6 | 5.7 |
| Base | 640×360 | 384 | 0.9 | 13.9 | 6.1 |
| Base | 640×360 | native | 0.7 | 14.0 | 6.0 |
| Large | 640×360 | 384 | 27.0 | 3.2 | 2.6 |
| Small | 1280×720 | 720 | 0.7 | 10.1 | 2.0 |
| Base | 1280×720 | 720 | 0.8 | 3.6 | 1.5 |
| Large | 1280×720 | 720 | 1.7 | 0.9 | 0.7 |

### 4.2 The central finding: the pipeline is rendering-bound, not depth-bound

Compare the Small/1280×720 row: depth inference alone runs at **10.1 fps**, but
the full pipeline drops to **2.0 fps**. The GPU depth network accounts for
roughly 20% of wall-clock time. **The remaining 80% is the CPU-side forward warp
and inpaint.**

This inverts the intuition that a neural pipeline is dominated by neural
inference, and it has direct consequences:

1. **Buying a faster GPU barely helps.** The bottleneck is single-threaded NumPy
   and OpenCV on the CPU.
2. **The highest-leverage optimization is the warp**, not the model. Porting
   `_forward_warp` to a GPU shader or a vectorized Metal/CUDA kernel is
   projected to yield a 3–5× end-to-end speedup — far more than any model
   swap.
3. **It explains why `work_size` helps less than expected.** Reducing depth
   resolution speeds up the 20%, not the 80%.

This finding is the technical thesis of the accompanying paper and the primary
engineering priority in the roadmap.

### 4.3 What this means in user time

At 2.0 fps on 720p with the Small model:

| Source video | Frames @ 30fps | Conversion time |
|---|---|---|
| 30 seconds | 900 | ~7.5 min |
| 5 minutes | 9,000 | ~75 min |
| 45-minute episode | 81,000 | ~11 hours |
| 2-hour film | 216,000 | ~30 hours |

**This is currently a batch tool, not an interactive one.** Any product framing
must be honest about that. The realistic present-day use case is "queue up a few
clips overnight," not "convert a movie before dinner." Section 4.2 explains why
this is fixable and roughly by how much.

### 4.4 Viewing-transform overhead

The per-eye zoom + fisheye stage costs approximately 15% throughput at
Small/1280×720/work_size=720 — one cached `cv2.remap` per eye per frame. Cheap
relative to the warp.

---

## 5. Interfaces

### 5.1 Python API

```python
from depth3d import convert
from depth3d.pipeline import Settings

convert("input.mp4", "output_3d.mp4", Settings(
    model="small",
    max_disparity=18.0,
    convergence=0.5,
    smooth=0.3,
    zoom=1.3,
    fisheye=0.25,
))
```

To process many files, construct one `DepthEstimator` and pass it to each
`convert()` call. This amortizes model load across the batch — significant for
Large, where load alone is 27 s.

### 5.2 Command line

```bash
# Quick preview: first 60 frames, reduced depth resolution
python -m depth3d.cli input.mp4 out.mp4 --max-frames 60 --work-size 720

# Verify depth polarity on an ordinary monitor with red/cyan glasses
python -m depth3d.cli input.mp4 out.mp4 --format anaglyph

# XREAL preset: gentle depth, magnified, dome-warped
python -m depth3d.cli input.mp4 out.mp4 --disparity 16 --zoom 1.3 --fisheye 0.25
```

### 5.3 Web UI

`python -m depth3d.web` serves a FastAPI application on `localhost:8000` with
upload, parameter selection, live progress, and download. The server holds a
single loaded model and processes a queue, so batch throughput does not pay
repeated load cost.

---

## 6. Parameter tuning guide

| Symptom | Cause | Fix |
|---|---|---|
| Eye strain, hard to fuse | Disparity too high | Lower `--disparity` to 12–18 |
| Flat, no depth felt | Disparity too low, or flat scene | Raise `--disparity`; check anaglyph output |
| Objects float at wrong distance | Convergence plane misplaced | Adjust `--convergence`, typically 0.4–0.6 |
| Depth shimmers between frames | Per-frame depth instability | Raise `--smooth` to 0.3–0.5 |
| Halos around object edges | Inpainting struggling with large holes | Lower `--disparity`; try `--inpaint ns` |
| Streaky artifacts in gaps | `horizontal` fill on detailed background | Switch to `--inpaint telea` |
| Too slow | Rendering-bound pipeline | `--work-size 720 --model small --inpaint horizontal` |

---

## 7. Known limitations

**Relative, not metric depth.** Per-frame min-max normalization means the depth
scale changes across shot boundaries. A cut from an interior close-up to a wide
landscape rescales depth, which can produce a perceptible "depth jump."
Shot-boundary detection with per-shot normalization is a planned fix.

**Transparency and reflection.** Monocular depth estimators assign a single
depth per pixel. Glass, water surfaces, and mirrors receive depth belonging to
either the surface or what is behind it, but not both, producing incorrect
parallax.

**Thin structures.** Fences, hair, wires, and foliage are sub-pixel or
near-sub-pixel in the depth map. The warp tends to smear them.

**Large disocclusions.** Inpainting synthesizes plausible texture, not correct
content. At high disparity on scenes with strong foreground/background
separation, the filled regions are visibly invented.

**No shot-aware processing.** Temporal smoothing runs across cuts, briefly
blending depth from the previous shot into the first frames of the next.

**Throughput.** See Section 4.3.

---

## 8. Repository layout

```
depth3d/
├── depth3d/                # library package
│   ├── __init__.py         # public API surface, __version__
│   ├── depth.py            # DepthEstimator, device selection
│   ├── stereo.py           # DIBR: disparity, warp, hole fill, SBS/anaglyph
│   ├── effects.py          # per-eye zoom + fisheye, cached remap grids
│   ├── pipeline.py         # Settings dataclass, convert() orchestration
│   ├── video.py            # decode, encode, audio mux
│   ├── cli.py              # argparse CLI
│   └── web.py              # FastAPI web UI + job queue
├── paper/                  # academic writeup
│   ├── depth3d_paper.md
│   ├── table1_results.md   # generated by benchmark.py
│   └── figures/
├── web/index.html          # web UI frontend
├── benchmark.py            # throughput sweep → paper/table1_results.md
├── make_figures.py         # paper figure generation
├── make_test_clip.py       # synthetic test video generator
├── requirements.txt
├── LICENSE                 # Apache-2.0
├── ARCHITECTURE.md         # this document
├── BUSINESS_PLAN.md
├── ROADMAP.md
└── CLAUDE.md               # working context for Claude Code
```

---

## 9. Dependencies

| Package | Role | Notes |
|---|---|---|
| `torch` ≥2.2 | Depth model inference | MPS backend requires 2.2+ |
| `transformers` ≥4.40 | Depth Anything V2 loading | |
| `opencv-python-headless` | Inpainting, resize, remap | Headless avoids GUI deps |
| `numpy` <2.0 | Array operations, warp | Pinned for OpenCV compatibility |
| `imageio` + `imageio-ffmpeg` | Video I/O | Bundles static ffmpeg binary |
| `fastapi`, `uvicorn`, `python-multipart` | Web UI | Optional for CLI-only use |
| `pillow` | PIL bridge for the HF processor | |

Model weights download from Hugging Face on first run (~100 MB for Small) and
are cached in the standard HF cache directory.
