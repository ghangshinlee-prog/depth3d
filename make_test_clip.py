"""Generate a short synthetic 2D clip with clear depth cues, for smoke-testing.

A bright disc moves across a textured, receding-checker background. The disc
should clearly "pop out" in the 3D result while the background sits behind.
"""
import numpy as np
import imageio.v2 as imageio

W, H, N, FPS = 640, 360, 48, 24


def background() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    # Checker that gets finer toward the top (reads as "farther away").
    scale = 8 + (yy / H) * 40
    checker = (((xx / scale).astype(int) + (yy / scale).astype(int)) % 2)
    bg = np.zeros((H, W, 3), np.uint8)
    bg[..., 0] = 40 + checker * 60
    bg[..., 1] = 60 + checker * 50
    bg[..., 2] = 90 + checker * 40
    return bg


def main():
    bg = background()
    with imageio.get_writer("test_clip.mp4", fps=FPS, codec="libx264",
                            macro_block_size=None, output_params=["-pix_fmt", "yuv420p"]) as w:
        for i in range(N):
            frame = bg.copy()
            cx = int(80 + (W - 160) * i / (N - 1))
            cy = H // 2 + int(30 * np.sin(i / 6))
            yy, xx = np.mgrid[0:H, 0:W]
            disc = (xx - cx) ** 2 + (yy - cy) ** 2 < 55 ** 2
            frame[disc] = (255, 120, 60)
            w.append_data(frame)
    print("wrote test_clip.mp4", (W, H), N, "frames")


if __name__ == "__main__":
    main()
