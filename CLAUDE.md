# CLAUDE.md

Working context for Claude Code on this repository. Read this before making
changes.

---

## What this project is

depth3d converts 2D video into stereoscopic 3D side-by-side (SBS) video using
monocular depth estimation and depth-image-based rendering. It runs locally on
consumer hardware — no cloud, no proprietary dependencies.

Full technical detail: `ARCHITECTURE.md`
Strategy and market context: `BUSINESS_PLAN.md`
Sequenced work items: `ROADMAP.md`

---

## Hard constraints — do not violate these

**1. Model licensing.** Only `Depth-Anything-V2-Small` is Apache-2.0 and usable
commercially. Base, Large, and Giant are CC-BY-NC-4.0 and are **prohibited in
any paid or commercially-sponsored context**. Never change the default away from
`small`. Never remove the commercial-use warning. Never write documentation that
recommends Base or Large for production.

**2. Trademarks.** Do not name anything in this project after Apple, Meta, or
XREAL products. "Vision Pro," "visionOS," and "Quest" are trademarks. Describing
compatibility is fine ("works with XREAL glasses"); naming the product after
them is not.

**3. Stereo alignment.** Any transform applied to one eye must be applied
identically to the other, centered on that eye's own center. Vertical disparity
between eyes causes eye strain and nausea. `effects.py::apply_view` is written
to guarantee this — do not introduce asymmetric per-eye transforms.

**4. Performance claims.** Measured throughput is ~2 fps at 720p with Small on
Apple Silicon MPS. Do not write documentation or marketing copy implying it is
faster than measurement supports. Re-run `benchmark.py` before updating any
number.

**5. No cloud dependency in the core library.** Local execution is the product's
defining property. The library must never require a network call at conversion
time (model download on first run is the sole exception).

---

## Architecture in brief

```
video.py     decode frames
depth.py     DepthEstimator → per-pixel depth [0,1], 1 = nearest
pipeline.py  Settings dataclass + convert() orchestration, temporal EMA
stereo.py    depth → disparity → z-buffered forward warp → hole fill → SBS
effects.py   optional per-eye zoom + fisheye (cached remap grids)
cli.py       argparse entry point
web.py       FastAPI UI, holds one model across a job queue
```

Key invariants:
- Depth convention is `1.0 = nearest, 0.0 = farthest`, normalized per frame.
- Frames stream one at a time. Never load a whole video into memory.
- Disparity is split evenly between eyes (`±disparity/2`) to keep the screen
  plane centered and halve per-eye warp distance.
- `_forward_warp` sorts pixels far→near so near pixels overwrite far ones. This
  painter's z-buffer is what makes occlusion correct — do not "optimize" the
  sort away without an equivalent depth test.

---

## The performance situation — read this before optimizing

Benchmarks show the pipeline is **rendering-bound, not depth-bound**.

At Small / 1280×720 / work_size=720:
- Depth inference alone: **10.1 fps**
- Full pipeline: **2.0 fps**

The GPU neural network is roughly 20% of wall-clock time. The CPU-side forward
warp and inpaint are roughly 80%.

Consequences for any optimization work:
- Swapping to a faster depth model yields little. Do not start there.
- The `argsort` in `_forward_warp` is O(HW log HW) per eye per frame — ~920k
  elements sorted twice per 720p frame. **This is the hot spot.**
- `cv2.inpaint` (Telea) is the second hot spot.
- Porting the warp to a GPU kernel (Metal / CUDA / torch scatter with a depth
  test) is projected at 3–5× end-to-end. This is the highest-leverage change in
  the repository.

If asked to "make it faster," go to `stereo.py::_forward_warp` first.

---

## Commands

```bash
# Setup
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt

# Quick conversion test (fast, low res)
python -m depth3d.cli input.mp4 out.mp4 --max-frames 60 --work-size 720

# Verify depth polarity without a headset (red/cyan glasses on any monitor)
python -m depth3d.cli input.mp4 out.mp4 --format anaglyph --max-frames 60

# XREAL preset
python -m depth3d.cli input.mp4 out.mp4 --disparity 16 --zoom 1.3 --fisheye 0.25

# Web UI
python -m depth3d.web          # http://localhost:8000

# Regenerate benchmark table (writes paper/table1_results.md)
python benchmark.py

# Generate a synthetic test clip when no source video is handy
python make_test_clip.py

# Regenerate paper figures
python make_figures.py
```

There is currently **no test suite**. Adding one is a roadmap item. Until then,
verify changes by converting a short clip and inspecting the anaglyph output.

---

## Code conventions

- `from __future__ import annotations` at the top of every module.
- Module docstrings explain *why*, not just *what*. Match that register.
- Type hints on public functions. Keyword-only arguments for optional tuning
  parameters (`*` separator), as in `make_stereo`.
- Prefer vectorized NumPy over Python loops. The one loop in `_horizontal_fill`
  runs twice, not per pixel — that is deliberate.
- Settings live in the `Settings` dataclass in `pipeline.py`. Add new tuning
  parameters there, then thread them through `cli.py` and `web.py`.
- Cache anything that depends only on constant parameters. See `_GRID_CACHE` in
  `effects.py` for the pattern.

---

## Adding a new tuning parameter

Four places, in this order:

1. `pipeline.py::Settings` — add the field with a default and a comment
2. `pipeline.py::convert` — use it
3. `cli.py::build_parser` — add the `--flag` with help text
4. `cli.py::main` — pass it into `Settings(...)`
5. `web/index.html` and `web.py` — expose it in the UI if user-facing
6. `ARCHITECTURE.md` §6 — document the symptom it addresses

---

## Known issues, in priority order

1. **Throughput.** ~2 fps at 720p. See the performance section above.
2. **Model licensing.** Base/Large are non-commercial. Migration to Video Depth
   Anything Small (Apache-2.0, temporally consistent) is planned and would fix
   both this and the flicker problem.
3. **No shot-boundary handling.** Per-frame depth normalization plus temporal
   EMA means cuts produce depth jumps and cross-shot depth bleed.
4. **No tests.**
5. **No packaging.** No `pyproject.toml`, not installable via pip. Current
   install path requires git clone + venv + pip install, which excludes most
   non-developer users.
6. **Transparency, reflections, thin structures.** Inherent to monocular depth.
   Document, do not attempt to fix.

---

## What "done" looks like for the current phase

The project is pre-launch with zero users. The immediate objective is not more
features — it is making the existing capability legible and installable:

- Demo assets (wiggle GIFs) that show the effect on a flat screen
- A README written for a user, not a developer
- `pip install depth3d`
- Device presets so nobody has to tune disparity by hand

Resist adding pipeline features until the project has real users giving real
feedback. See `ROADMAP.md` Gate 3.

---

## Tone for user-facing text

Direct and specific. State measured numbers, including unflattering ones — the
2 fps figure belongs in the README, because a user who discovers it after
starting a two-hour conversion will be angrier than one who read it first.
Avoid superlatives. Avoid comparisons to competitors that cannot be substantiated
with a benchmark.
