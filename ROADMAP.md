# depth3d — Roadmap

Sequenced work items. Each is scoped to be a single GitHub issue. Effort
estimates assume roughly 6–10 hours of available time per week.

Gates come from `BUSINESS_PLAN.md` §9. **Do not skip a gate.** They exist to
detect "nobody wants this" cheaply, before the expensive work.

---

## Phase 1 — Publishable (Weeks 1–2)

Goal: a stranger can open a link and understand what this is within 30 seconds.

### P1-1 · Add LICENSE · `legal` · 5 min
Apache-2.0, provided. Blocks everything else — without a license, nobody can
legally use or contribute to the code.

### P1-2 · Fix the model licensing conflict · `legal` `blocker` · 30 min
- Keep `small` as the CLI default (already correct)
- Add a runtime warning in `depth.py` when `base` / `large` is selected, stating
  CC-BY-NC-4.0 and non-commercial restriction
- Remove the `--model base` recommendation from README
- Add the license table from `ARCHITECTURE.md` §3.2 to the README

### P1-3 · Wiggle GIF generator · `marketing` `blocker` · 2–3 hrs
**The single highest-value task in Phase 1.** A stereo effect cannot be conveyed
on a flat screen by text or by a static image. A wiggle GIF alternates the left
and right eye views rapidly, which produces a convincing depth illusion on any
ordinary monitor.

Write `make_wiggle.py`:
- Input: a source video and a converted SBS output
- Split SBS back into left and right
- Alternate frames at ~8–12 Hz
- Export optimized GIF and mp4, sized for README and Reddit
- Also emit a side-by-side "before / after depth map" panel

Produce three demos: a landscape, a person, and gameplay footage.

### P1-4 · Rewrite README for users · `docs` · 2 hrs
Current README is written for developers who already know what DIBR is.
Required structure:
- One sentence saying what it does
- Wiggle GIF immediately, before any text
- What hardware the output works on
- Install
- Three copy-pasteable commands
- **Honest speed table** — the 2 fps figure goes here, not buried
- Model license note
- Link to `ARCHITECTURE.md` for depth

### P1-5 · Publish the repository · `infra` · 30 min
- Public on GitHub
- Topics: `stereoscopic`, `depth-estimation`, `vr`, `xreal`, `computer-vision`,
  `dibr`, `3d-video`
- Enable Issues, Discussions, GitHub Sponsors
- Add `CONTRIBUTING.md` and a code of conduct

---

## Phase 2 — Usable (Weeks 3–4)

Goal: someone who does not write Python can complete a conversion.

### P2-1 · Package for pip · `infra` `blocker` · 3 hrs
Add `pyproject.toml`, define a `depth3d` console entry point, publish to PyPI.
`pip install depth3d` replacing clone-and-venv removes the largest adoption
barrier the project has.

### P2-2 · Device presets · `feature` · 2 hrs
Nobody should have to learn what "convergence" means to get a good result.

```
--preset xreal     # disparity 16, zoom 1.3, fisheye 0.25, full SBS
--preset quest     # disparity 20, no view transform, full SBS
--preset tv3d      # disparity 24, half SBS
--preset preview   # small model, work-size 480, horizontal inpaint, anaglyph
```

### P2-3 · Progress and time estimation · `ux` · 1 hr
The CLI reports fps but not remaining time. Given that conversions run for
hours, an ETA is not a nicety. Print estimated completion at start, based on a
measured first-10-frame rate.

### P2-4 · Basic test suite · `quality` · 3 hrs
- `depth_to_disparity` sign and zero-crossing at the convergence plane
- `_forward_warp` occlusion ordering on a synthetic two-plane scene
- `apply_view` vertical alignment invariance — **assert rows map to rows**;
  this guards constraint 3 in `CLAUDE.md`
- End-to-end smoke test on the clip from `make_test_clip.py`

---

## Phase 3 — Validated (Weeks 5–8)

Goal: find out whether anyone wants this. **Cheapest phase, highest information
value.**

### P3-1 · Launch posts · `marketing` · 3 hrs
Different framing per venue:
- **r/XREAL, r/Viture** — lead with the zoom/fisheye feature. This is the
  audience nobody else serves. Highest expected response.
- **r/virtualreality** — lead with free, local, unlimited batch
- **Hacker News (Show HN)** — lead with the rendering-bound finding; the
  technical audience cares about the measurement, not the feature
- **Korean communities (Clien, Quasarzone)** — Korean-language writeup

Post to one venue at a time, a few days apart, so feedback can be incorporated.

### P3-2 · Feedback intake · `ops` · ongoing
GitHub Discussions thread. Log every request. Tag by segment (XREAL / Quest /
other) and by type (bug / feature / performance).

### 🚦 GATE 3
**Criterion: at least 5 people use it more than once.**

- **Pass** → continue to Phase 4
- **Fail** → stop product development. Finish the paper, keep the repo as
  portfolio and NIW evidence. This is a legitimate outcome, not a failure.

---

## Phase 4 — Optimized (Months 3–4)

Conditional on Gate 3.

### P4-1 · GPU forward warp · `performance` `high-impact` · 8–12 hrs
**The most valuable engineering task in the repository.**

Current `_forward_warp` sorts ~920k elements twice per 720p frame on the CPU.
Replace with a GPU implementation:
- Option A: `torch.scatter` with an atomic depth test, works on MPS and CUDA
- Option B: a custom Metal kernel for Apple Silicon
- Option C: render as a point cloud through OpenGL/Metal with hardware z-buffer

Target: 720p above 6 fps. Keep the NumPy path as a CPU fallback and as the
reference implementation for correctness tests.

### P4-2 · Video Depth Anything migration · `feature` `legal` · 4 hrs
Video Depth Anything Small is Apache-2.0 and provides temporal consistency
natively. This simultaneously:
- Removes the licensing constraint on quality (currently forced to Small)
- Eliminates depth flicker at the source, making the `smooth` EMA hack
  unnecessary
- Removes the motion lag that EMA introduces

Keep the existing backbone selectable; add the new one as the default once
validated.

### P4-3 · GPU inpainting · `performance` · 4 hrs
Second hot spot after the warp. Options: a depth-aware horizontal fill on GPU,
or a small learned inpainting network. Measure before committing.

### P4-4 · Shot boundary detection · `quality` · 3 hrs
Detect cuts via frame-difference threshold. On a cut, reset the temporal EMA and
renormalize the depth range. Fixes the depth-jump artifact documented in
`ARCHITECTURE.md` §7.

---

## Phase 5 — Monetized (Months 4–6)

**Prerequisites, all required:**
- C9 EAD confirmed (see `BUSINESS_PLAN.md` §5.4)
- Gate 3 passed
- P4-1 delivered

### P5-1 · Desktop application · `product` · 20–30 hrs
Tauri or Electron wrapping the existing Python core. Free CLI stays free; the
app adds GUI, persistent batch queue, presets, automatic model download, and
preview. $19–29 one-time.

### P5-2 · GitHub Sponsors · `ops` · 30 min
Enable at repository publication, not here. Listed in this phase only for
completeness.

---

## Parallel track — Paper (Months 1–3)

**Runs regardless of Gates.** Independent of all product outcomes and unaffected
by work authorization questions.

### A-1 · Complete the evaluation protocol · 6 hrs
§5.3 of the paper is marked "planned." Implement it: either a small subjective
study, or objective metrics against ground-truth stereo pairs from a public
stereo dataset.

### A-2 · Expand references · 3 hrs
§ "References (to expand)" needs proper citations — Eigen et al., MiDaS,
Marigold, Depth Anything V1/V2, classical DIBR literature, Telea and
Navier-Stokes inpainting.

### A-3 · Add affiliation and finalize · 1 hr

### A-4 · arXiv submission · 2 hrs
Category: cs.CV, cross-list cs.GR. Free.

### A-5 · Venue submission · 4 hrs
Consider IEEE VR, ISMAR, or a graphics workshop. The rendering-bound finding is
the contribution most likely to interest reviewers — it is a measurement result
that contradicts a common assumption, which is more publishable than a system
description alone.

---

## Deliberately deferred

| Item | Why |
|---|---|
| Hosted GPU conversion service | Costs money at zero users. Requires 20+ unsolicited requests first. |
| iOS / visionOS native app | 2–3 months of work; Spatial Media Toolkit already occupies this ground |
| MV-HEVC spatial format output | Apple ecosystem is the contested market; SBS serves the uncontested one |
| Real-time conversion | Not feasible until P4-1 lands, and probably not then |
| Enterprise / B2B licensing | No sales capacity; earlier revenue estimates were unfounded |

---

## Immediate next three actions

1. **P1-1** — merge the LICENSE (5 minutes)
2. **P1-2** — fix the licensing conflict (30 minutes)
3. **P1-3** — build the wiggle GIF generator (2–3 hours)

In parallel, outside the repository: confirm C9 EAD status with immigration
counsel.
