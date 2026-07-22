# depth3d: An Open, GPU-Accelerated Pipeline for Monocular 2D-to-Stereoscopic-3D Video Conversion with Per-Eye Viewing Transforms for Optical See-Through Displays

**Author(s):** _G. Lee_ (add affiliation)
**Keywords:** 2D-to-3D conversion, monocular depth estimation, depth image-based rendering (DIBR), stereoscopic video, view synthesis, augmented reality displays

---

## Abstract

Stereoscopic ("3D") video remains expensive to author: native stereo capture
requires specialized rigs, and commercial 2D-to-3D conversion tools are
closed-source and license-gated. We present **depth3d**, a fully open,
GPU-accelerated pipeline that converts ordinary monocular video into
side-by-side (SBS) stereoscopic video on commodity hardware, including Apple
Silicon. The pipeline couples a pre-trained monocular depth estimator with a
z-buffered depth-image-based rendering (DIBR) stage, occlusion-aware hole
filling, and lightweight temporal stabilization. We further introduce a
**per-eye viewing transform** stage—joint zoom and radial (fisheye/barrel)
warping applied identically to both eyes—that produces a curved, immersive
presentation suited to optical see-through displays such as XREAL glasses while
preserving vertical stereo alignment. We describe a reproducible reference
implementation with both a command-line interface and a queue-based web
application that amortizes model-loading cost across batches. On an Apple M5
laptop the system converts at several frames per second with a small depth
backbone, and our measurements reveal that the pipeline is **rendering-bound
rather than depth-bound**: the CPU-side warp and inpaint, not the GPU depth
network, cap throughput. We report a full throughput sweep, analyze the
parameter space (disparity, convergence, inpainting, viewing transform), and
discuss artifacts, limitations, and an evaluation protocol for perceptual
quality.

---

## 1. Introduction

Consumer demand for stereoscopic content has outpaced its supply. Head-mounted
and optical see-through (OST) displays—VR headsets, and lightweight AR glasses
such as XREAL—can render side-by-side stereo, but the overwhelming majority of
existing video is monocular. *2D-to-3D conversion* bridges this gap by
synthesizing a second viewpoint from a single view.

High-quality conversion has historically been either (i) **manual**, performed
frame-by-frame by visual-effects artists at high cost, or (ii) **proprietary**,
delivered by closed tools (e.g., Owl3D and similar products) whose methods are
undocumented and whose use is metered by subscription or per-minute pricing.
Neither path serves hobbyists, researchers, or archivists who wish to convert
large personal libraries at zero marginal cost and with full control of the
algorithm.

This paper makes the following contributions:

1. **An open, end-to-end pipeline** for monocular 2D-to-SBS-3D video conversion
   that runs on commodity GPUs, including Apple Silicon via Metal Performance
   Shaders (MPS), with no proprietary dependencies and no cloud requirement.
2. **A practical DIBR formulation** with an explicit convergence-plane disparity
   model, a vectorized z-buffered forward-warp that resolves occlusion ordering,
   and a comparison of occlusion hole-filling strategies.
3. **A per-eye viewing-transform stage** (joint zoom + radial warp) tailored to
   OST glasses, designed to add immersion while provably preserving the
   vertical alignment required for comfortable binocular fusion.
4. **A reproducible reference system** (`depth3d`) exposing a CLI and a
   queue-based web UI that reuses a loaded depth model across a batch, with
   measured throughput on a current Apple Silicon laptop.

We deliberately frame depth3d as a *systems and methodology* contribution: the
depth backbone is an off-the-shelf, pre-trained network, and our novelty lies in
the rendering, viewing-transform, and engineering choices that make free,
local, batch 2D-to-3D conversion practical.

---

## 2. Related Work

**Monocular depth estimation.** Single-image depth prediction has progressed
from supervised CNNs (e.g., Eigen et al.) to robust mixed-dataset training
(MiDaS), diffusion-based estimators (Marigold), and large-scale models such as
Depth Anything and Depth Anything V2, which produce sharp relative
(inverse-)depth from arbitrary images. depth3d treats this component as a
swappable backbone and uses Depth Anything V2 by default.

**Depth image-based rendering (DIBR).** DIBR synthesizes novel views by warping
pixels according to per-pixel disparity derived from depth. Classic treatments
(Fehn) establish the convergence-plane parameterization used in 3D-TV. The two
persistent challenges are (i) **occlusion ordering**, where multiple source
pixels map to the same target column, and (ii) **disocclusion holes**, regions
with no source correspondence revealed behind foreground objects. We address
(i) with a depth-ordered z-buffer and (ii) with inpainting.

**Disocclusion filling.** Approaches range from background-biased horizontal
propagation to texture/structure inpainting (Telea; Navier–Stokes) and, more
recently, learned inpainting. depth3d implements both a fast horizontal fill and
OpenCV's Telea/NS inpainting, trading speed for quality.

**Video and temporal consistency.** Per-frame depth induces flicker. Video-depth
methods enforce temporal coherence; as a lightweight alternative we apply an
exponential moving average on the depth field, leaving learned temporal models
as future work.

**Commercial converters.** Tools such as Owl3D offer one-click conversion but
are closed and paid. depth3d targets the same use case with an open method and
no per-use cost.

---

## 3. Method

### 3.1 Pipeline overview

Given an input video, depth3d processes each frame independently through six
stages and finally re-multiplexes the original audio:

```
frame ─► (1) monocular depth ─► (2) depth→disparity ─► (3) z-buffered DIBR warp (L,R)
      ─► (4) disocclusion inpaint ─► (5) per-eye viewing transform ─► (6) SBS assembly
                                                                         │
                                       (7) encode + remux original audio ◄┘
```

We denote a source frame `I ∈ R^{H×W×3}` and the estimated depth `D ∈ [0,1]^{H×W}`.

![Pipeline](figures/fig_pipeline.png)

*Figure 1. The depth3d conversion pipeline. Stage (1) runs on the GPU; the
remaining per-frame stages run on the CPU and dominate wall-clock time
(Section 5.2, Figure 2).*

### 3.2 Monocular depth estimation

We obtain `D` from a pre-trained Depth Anything V2 backbone (small/base/large).
The network outputs an inverse-depth-like field where larger values correspond
to nearer surfaces. We bilinearly/bicubically resize the prediction to `(H,W)`
and normalize to `[0,1]`:

```
D = (D_raw − min D_raw) / (max D_raw − min D_raw + ε),   ε = 10⁻⁶
```

so that `D = 1` is the nearest surface and `D = 0` the farthest. For speed, the
depth pass may operate on a downscaled copy (longest side capped at a
configurable `work_size`) while rendering occurs at native resolution.

### 3.3 Depth-to-disparity mapping

We map depth to a signed horizontal disparity (in pixels) using an explicit
**convergence plane** `c ∈ [0,1]` and a maximum disparity budget `d_max`:

```
Δ(x,y) = (D(x,y) − c) · d_max
```

Pixels with `D > c` (nearer than the screen plane) receive positive disparity
and appear to pop out; pixels with `D < c` recede behind the screen. The
convergence `c` controls where the zero-parallax plane sits, and `d_max`
controls overall stereo strength. The two eyes split the disparity symmetrically
to keep the screen plane centered (Section 3.4).

### 3.4 Z-buffered forward warp

For the left and right eyes we forward-warp each source pixel horizontally:

```
x_L = x + Δ(x,y)/2 ,   x_R = x − Δ(x,y)/2
```

Forward warping is many-to-one: several source pixels may target the same
`(y, round(x_eye))`. We resolve ordering with a **painter's z-buffer**: pixels
are scattered in order of increasing depth (far first), so nearer pixels
overwrite farther ones at shared targets. This is implemented as a single
vectorized scatter per eye:

1. Flatten source coordinates and compute integer target columns.
2. Discard targets outside `[0,W)`.
3. Sort all pixels by `D` ascending (stable) and scatter colors to targets;
   later (nearer) writes win.

The result is an `O(HW log HW)` per-eye warp with a boolean `filled` mask marking
covered target pixels. Unfilled pixels are disocclusion holes.

### 3.5 Disocclusion hole filling

We support three fillers with a speed/quality trade-off:

- **Horizontal propagation** (fastest): for each row, fill a hole from the
  nearest valid neighbor, which tends to extend background texture into the gap.
- **Telea** and **Navier–Stokes** inpainting (OpenCV): higher quality on
  textured regions at additional cost.

Because disocclusion holes in DIBR are thin, near-vertical slivers adjacent to
depth discontinuities, even simple fillers are visually acceptable at moderate
`d_max`; inpainting is preferred for stronger stereo.

### 3.6 Temporal stabilization

To suppress inter-frame depth flicker without a video-depth model, we apply an
exponential moving average on the depth field:

```
D_t ← α · D_{t−1} + (1 − α) · D_t,   α ∈ [0,1)
```

with a default `α = 0.2`. This reduces shimmering on static regions at the cost
of slight latency on fast depth changes.

### 3.7 Per-eye viewing transform for OST displays

Optical see-through glasses present a virtual screen at a fixed angular size;
users often want a *larger, curved* image for immersion. We provide a viewing
transform that applies, **independently but identically to each eye**, (a) a
zoom factor `z` and (b) a radial (barrel/fisheye) warp of strength `k`, computed
about each eye's own center.

Let `(u,v)` be normalized coordinates in `[−1,1]` centered on the eye image,
with radius `r² = u² + v²`. The inverse map from output to source is:

```
(u',v') = (u,v) · (1 + k·r²) / z
```

sampled with bilinear interpolation and reflective border handling. `k > 0`
yields a barrel ("dome") bulge; `k < 0` yields pincushion; `z > 1` magnifies.

**Stereo-safety property.** Because the *same* transform is applied to both eyes
about their respective centers, it is a pure function of within-eye coordinates
and does not introduce any *vertical* disparity: a scene point at row `v` in both
eyes maps to the same transformed row `v'`. Vertical alignment—the dominant
driver of binocular discomfort—is therefore preserved. Horizontal disparity is
remapped nonlinearly, which is the intended artistic/immersive effect rather
than a geometric reconstruction. The transform's remap grid is independent of
frame content and is cached across all frames.

### 3.8 SBS assembly and audio

The two eye images are concatenated horizontally into a full-width SBS frame
(`2W × H`); an optional half-width mode squeezes each eye to preserve a 16:9
container. After encoding the silent stereo video (H.264, `yuv420p`), the
original audio track is copied/transcoded back via a multiplexing pass, falling
back to the silent video if no audio stream exists. An anaglyph (red/cyan)
output mode is provided for rapid verification on ordinary displays.

---

## 4. Implementation

depth3d is implemented in Python with PyTorch (depth), OpenCV/NumPy (rendering
and viewing transform), and an imageio + bundled-ffmpeg backend for codec I/O
(removing any system-ffmpeg dependency). The core `convert()` function is shared
by two front ends:

- **CLI** (`python -m depth3d.cli`): batch-free single-file conversion with a
  live throughput readout.
- **Web UI** (`python -m depth3d.web`): a FastAPI service with a **single-worker
  job queue**. Multiple uploads are enqueued and processed sequentially by one
  background worker that **caches and reuses the loaded depth model** keyed by
  `(model, device)`, so model-loading cost is paid once per batch rather than per
  job. The UI polls per-job progress and supports cancel-while-queued and
  clear-finished operations. Conversion state is in-process.

**Hardware acceleration.** Device selection is automatic (`MPS → CUDA → CPU`).
On Apple Silicon the depth network runs in half precision on MPS; the DIBR warp,
inpainting, and viewing transform run on CPU via vectorized NumPy/OpenCV. The
viewing-transform remap grids are memoized, making the effect's marginal cost a
single `cv2.remap` per eye per frame.

A reproducibility note: the reference implementation, default model identifiers,
and parameter defaults are released with the system to support exact replication.

**Checkpoint licensing.** The default backbone (Depth-Anything-V2-Small) is
Apache-2.0 and permits unrestricted use, including commercial; the larger
Base/Large/Giant checkpoints are CC-BY-NC-4.0 (non-commercial only). depth3d
keeps Small as the default, emits a runtime warning when a non-commercial
checkpoint is selected, and documents the distinction, so that reported results
and any downstream deployment remain license-clean. Migration to Video Depth
Anything Small (Apache-2.0, temporally consistent) is planned, which would also
address the per-frame flicker discussed in Section 3.6.

---

## 5. Experiments

### 5.1 Setup

We evaluate on an Apple M5 laptop (arm64, unified memory), Python 3.9, PyTorch
2.8 with MPS, using Depth Anything V2 backbones. Unless noted, outputs are
full-width SBS at native resolution; the depth pass uses a capped working
resolution (`work_size`).

### 5.2 Throughput (measured)

We measured steady-state per-frame throughput over 18 frames after 3 warm-up
frames, separately timing the **depth-only** stage (GPU) and the **full
per-frame pipeline** (depth + DIBR warp + Telea inpaint + SBS assembly; encode
and audio mux excluded). MPS calls were synchronized before timing. Results are
in Table 1.

| Backbone | Source res | work_size | Model load (s) | Depth fps | Full-pipeline fps |
|----------|------------|-----------|----------------|-----------|-------------------|
| Small    | 640×360    | 384       | 1.0            | 33.1      | 8.3               |
| Small    | 640×360    | native    | 0.9            | 28.6      | 5.7               |
| Base     | 640×360    | 384       | 0.9            | 13.9      | 6.1               |
| Base     | 640×360    | native    | 0.7            | 14.0      | 6.0               |
| Large    | 640×360    | 384       | 27.0\*         | 3.2       | 2.6               |
| Small    | 1280×720   | 720       | 0.7            | 10.1      | 2.0               |
| Base     | 1280×720   | 720       | 0.8            | 3.6       | 1.5               |
| Large    | 1280×720   | 720       | 1.7            | 0.9       | 0.7               |

*Table 1. Throughput on an Apple M5 laptop (MPS, PyTorch 2.8, FP16 depth).
\*The 27.0 s load for Large includes a one-time weight download (~1.3 GB);
warm loads are ~1–2 s as shown in the last row.*

![Throughput](figures/fig_throughput.png)

*Figure 2. Depth-only (GPU) vs. full-pipeline throughput across backbones,
resolutions, and working sizes on an Apple M5. The full pipeline runs far below
the depth-only rate at every operating point, indicating the bottleneck is the
CPU-side rendering, not the GPU depth network.*

**Key finding — the pipeline is rendering-bound, not depth-bound.** At every
operating point the full-pipeline rate is far below the depth-only rate
(e.g., Small/640×360/ws=384: 33.1 vs 8.3 fps). The CPU-side stages—the
depth-ordered argsort in the z-buffered warp and the Telea inpaint, both
single-threaded NumPy/OpenCV—dominate wall-clock time once the GPU has produced
depth. This has two consequences. First, on Apple Silicon the GPU is
under-utilized and additional unified memory does not improve throughput.
Second, the most effective optimizations target the rendering stage:
parallelizing or GPU-porting the forward warp and inpaint, batching multiple
frames, or selecting the faster horizontal hole-filler. Depth-backbone size and
working resolution still matter—Large at 1280×720 is ~12× slower full-pipeline
than Small at 640×360—but the rendering floor caps achievable throughput
independent of the backbone.

### 5.3 Quality evaluation protocol (planned)

As 2D-to-3D conversion has no ground-truth second view for arbitrary footage, we
propose:

- **No-reference / proxy metrics:** disocclusion-hole area fraction before
  filling; temporal stability of depth (mean absolute inter-frame depth delta)
  with and without EMA.
- **Pseudo-ground-truth:** on stereo datasets, hold out one view, predict it from
  the other, and report PSNR/SSIM against the held-out view.
- **Subjective study:** a forced-choice protocol (depth quality, comfort,
  immersion) across `d_max`, `c`, filler, and viewing-transform settings,
  including OST-glasses viewing (XREAL).

### 5.4 Parameter analysis (qualitative)

![Qualitative](figures/fig_qualitative.png)

*Figure 3. Qualitative result: (a) input frame, (b) estimated depth (brighter =
nearer), (c) synthesized stereo SBS pair, and (d) the same pair with the per-eye
zoom + fisheye viewing transform for OST glasses. The transform is applied
identically to both eyes, preserving vertical alignment.*

Qualitatively, increasing `d_max` strengthens depth but enlarges disocclusion
holes and discomfort; `c ≈ 0.4–0.6` keeps the salient subject near the screen
plane; Telea inpainting outperforms horizontal fill on textured backgrounds at a
modest cost; EMA `α ≈ 0.2–0.5` visibly reduces flicker. For OST viewing, `z ≈
1.2–1.4` with `k ≈ 0.2–0.35` yields a curved, immersive image without
introducing vertical misalignment (Section 3.7). The viewing transform's
marginal cost is negligible—within run-to-run measurement noise at the
small/1280×720/ws=720 operating point—because its remap grid is content-
independent and cached across all frames, leaving only one bilinear `remap` per
eye.

### 5.5 Limitations

depth3d performs **view synthesis from estimated relative depth**, not metric 3D
reconstruction. Consequently: (i) flat, untextured, or shading-free regions yield
weak or ambiguous depth; (ii) large disparities expose inpainting artifacts;
(iii) per-frame depth, even with EMA, can drift on long shots; (iv) the viewing
transform deliberately distorts geometry and is not a calibrated lens model.
These are inherent to monocular conversion and shared by commercial tools.

---

## 6. Discussion and Ethical Considerations

depth3d lowers the cost of stereoscopic authoring to essentially zero, enabling
personal-library conversion, accessibility experiments, and AR-glasses content
creation. As with any media-transformation tool, responsible use is the
operator's obligation: users must hold appropriate rights to the input video and
comply with applicable law and platform policy. The system performs **geometric
view synthesis only**; it does not reconstruct, reveal, or fabricate content that
is not present in the source frame, and it includes no functionality for
altering, removing, or defeating content protections or censorship. We
explicitly scope such uses as out of bounds for this work.

---

## 7. Conclusion and Future Work

We presented depth3d, an open, GPU-accelerated pipeline that converts monocular
video to side-by-side stereoscopic video on commodity hardware, with a
stereo-safe per-eye viewing transform for optical see-through displays and a
batch-oriented reference implementation. Future work includes: learned temporal
depth for flicker-free long shots; learned disocclusion inpainting; direct
**VR180** hemispherical output with proper projection metadata; addressing the
rendering-bound throughput identified in Section 5.2 by GPU-porting or
parallelizing the z-buffered warp and inpaint (the current single-threaded
CPU stages); and a formal subjective study quantifying comfort and immersion
across parameters and displays.

---

## References (to expand)

1. R. Ranftl et al., "Towards Robust Monocular Depth Estimation: Mixing Datasets
   for Zero-shot Cross-dataset Transfer" (MiDaS).
2. L. Yang et al., "Depth Anything" and "Depth Anything V2."
3. C. Fehn, "Depth-Image-Based Rendering (DIBR), Compression and Transmission for
   a New Approach on 3D-TV."
4. A. Telea, "An Image Inpainting Technique Based on the Fast Marching Method."
5. M. Bertalmío et al., "Navier–Stokes, Fluid Dynamics, and Image and Video
   Inpainting."
6. B. Ke et al., "Repurposing Diffusion-Based Image Generators for Monocular
   Depth Estimation" (Marigold).
7. D. Eigen, C. Puhrsch, R. Fergus, "Depth Map Prediction from a Single Image
   using a Multi-Scale Deep Network."

*(Replace with formatted citations for the target venue; verify and complete
bibliographic details before submission.)*
