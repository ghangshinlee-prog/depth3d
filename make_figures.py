"""Generate paper figures into paper/figures/ (PDF + PNG).

  fig_pipeline    — the 7-stage conversion pipeline diagram
  fig_throughput  — depth-only vs full-pipeline fps (the rendering-bound finding)
  fig_qualitative — original / depth / SBS / effect montage from a real frame
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "paper/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "font.family": "sans-serif", "svg.fonttype": "none"})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- fig 1: pipeline
def fig_pipeline():
    stages = [
        ("Input\nframe", "#3b4252"),
        ("(1)\nMonocular\ndepth", "#5e81ac"),
        ("(2)\nDepth →\ndisparity", "#81a1c1"),
        ("(3)\nz-buffered\nDIBR warp", "#a3be8c"),
        ("(4)\nDisocclusion\ninpaint", "#a3be8c"),
        ("(5)\nPer-eye zoom\n+ fisheye", "#ebcb8b"),
        ("(6)\nSBS\nassembly", "#d08770"),
        ("(7)\nEncode +\naudio remux", "#bf616a"),
    ]
    fig, ax = plt.subplots(figsize=(14, 2.4))
    n = len(stages)
    bw, gap = 1.5, 0.45
    for i, (label, color) in enumerate(stages):
        x = i * (bw + gap)
        box = FancyBboxPatch((x, 0), bw, 1, boxstyle="round,pad=0.02,rounding_size=0.06",
                             linewidth=0, facecolor=color)
        ax.add_patch(box)
        ax.text(x + bw / 2, 0.5, label, ha="center", va="center", color="white", fontsize=9.5)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + bw + 0.04, 0.5), (x + bw + gap - 0.04, 0.5),
                         arrowstyle="-|>", mutation_scale=11, linewidth=1.3, color="#4c566a"))
    # phase brackets
    ax.text(bw + gap + bw / 2, 1.32, "GPU", color="#5e81ac", fontsize=10,
            fontweight="bold", ha="center")
    ax.text((bw + gap) * 4.5, 1.32, "CPU  (rendering-bound — see Fig. 2)",
            color="#7a9a5e", fontsize=10, fontweight="bold", ha="center")
    ax.set_xlim(-0.2, (n - 1) * (bw + gap) + bw + 0.2); ax.set_ylim(-0.2, 1.6)
    ax.axis("off")
    save(fig, "fig_pipeline")


# ------------------------------------------------------------- fig 2: throughput
def fig_throughput():
    # From paper/table1_results.md (Apple M5, MPS).
    labels = ["Small\n360p/384", "Small\n360p/full", "Base\n360p/384",
              "Large\n360p/384", "Small\n720p", "Base\n720p", "Large\n720p"]
    depth = [33.1, 28.6, 13.9, 3.2, 10.1, 3.6, 0.9]
    full  = [8.3, 5.7, 6.1, 2.6, 2.0, 1.5, 0.7]
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4))
    b1 = ax.bar(x - w / 2, depth, w, label="Depth only (GPU)", color="#5e81ac")
    b2 = ax.bar(x + w / 2, full, w, label="Full pipeline", color="#bf616a")
    ax.axhline(24, ls="--", lw=1, color="#4c566a")
    ax.text(len(labels) - 0.5, 24.6, "24 fps (real-time)", ha="right", fontsize=8, color="#4c566a")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4,
                    f"{b.get_height():.1f}", ha="center", fontsize=7.5)
    ax.set_ylabel("Frames per second")
    ax.set_title("Throughput is rendering-bound: full pipeline ≪ depth-only (Apple M5, MPS)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_throughput")


# ------------------------------------------------------------ fig 3: qualitative
def fig_qualitative():
    import imageio.v2 as iio, cv2
    from depth3d.depth import DepthEstimator
    from depth3d.stereo import make_stereo, to_sbs
    from depth3d.effects import apply_view

    frame = iio.get_reader("test_clip.mp4").get_data(24)[..., :3]
    est = DepthEstimator(model="small")
    depth = est.infer(frame)
    dvis = cv2.applyColorMap((depth * 255).astype("uint8"), cv2.COLORMAP_INFERNO)[..., ::-1]
    L, R = make_stereo(frame, depth, max_disparity=24, convergence=0.5)
    sbs = to_sbs(L, R)
    Le, Re = apply_view(L, 1.3, 0.3), apply_view(R, 1.3, 0.3)
    sbs_fx = to_sbs(Le, Re)

    fig, axs = plt.subplots(2, 2, figsize=(9, 5.4))
    panels = [(frame, "(a) Input frame"), (dvis, "(b) Estimated depth (bright = near)"),
              (sbs, "(c) Stereo SBS (left | right)"),
              (sbs_fx, "(d) SBS with per-eye zoom + fisheye (XREAL)")]
    for ax, (img, title) in zip(axs.ravel(), panels):
        ax.imshow(img); ax.set_title(title, fontsize=10); ax.axis("off")
    fig.tight_layout()
    save(fig, "fig_qualitative")


if __name__ == "__main__":
    fig_pipeline()
    fig_throughput()
    fig_qualitative()
    print("\nall figures in", OUT)
