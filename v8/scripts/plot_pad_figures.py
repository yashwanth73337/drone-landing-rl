"""The two pictures of Figure 2 of the paper.

  pad_figure.png    the landing pad from above, drawn from our own pad layout (pad_board.py)
  camera_view.png   one real picture of the drone camera in a simulated flight (640 x 400), with
                    the markers that the program read (green outline, red square = first corner)

Run from the repo root:
  python -m v8.scripts.plot_pad_figures

The teacher (v8kfa) flies one flight on our Straight motion with a tuning seed, not a final test
seed. The camera picture is the frame with the most markers read while the feet are 0.4 to 1.0 m
above the pad. Output folder: v8/results/figures
"""
import argparse
import os

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from v6_drop.envs import pad_board as PB
from v7.envs.platform_v7 import PAD_SIZE, PAD_TOP_Z

INK = "#191919"


def draw_pad(path):
    """The pad from above: +x (travel direction) points up, all sizes in meters."""
    img = PB.make_texture(PB.DEFAULT_LAYOUT)
    h = PAD_SIZE / 2
    plt.rcParams.update({"font.family": "STIXGeneral"})
    fig = plt.figure(figsize=(2.6, 3.76))
    ax = fig.add_axes([0.01, 0.0, 0.98, 1.0])
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=(-h, h, -h, h), interpolation="nearest")
    ax.add_patch(plt.Rectangle((-h, -h), PAD_SIZE, PAD_SIZE, fill=False, ec=INK, lw=2.2))
    arrow = dict(color=INK, lw=2.6, shrinkA=0, shrinkB=0, mutation_scale=16)
    ax.annotate("", (0, h + 0.44), (0, h + 0.10), arrowprops=dict(arrowstyle="-|>", **arrow))
    ax.text(0.09, h + 0.27, "travel", fontsize=19, va="center", color=INK)
    ax.annotate("", (h, -h - 0.10), (-h, -h - 0.10), arrowprops=dict(arrowstyle="<|-|>", **arrow))
    ax.text(0, -h - 0.16, f"{PAD_SIZE:g} m", fontsize=19, ha="center", va="top", color=INK)
    ax.set_xlim(-h - 0.03, h + 0.03)
    ax.set_ylim(-h - 0.40, h + 0.47)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def drone_camera_picture(path, seed, mode, renderer):
    """Fly one flight and keep the camera picture with the most markers read."""
    from v8 import config_v8 as C8
    env = C8.make_env(setup="v8", seed=seed, renderer=renderer)
    teacher = C8.make_teacher("v8kfa", setup="v8")
    env.reset(seed=seed, options={"mode": mode})
    teacher.reset()
    best = None
    for t in range(600):
        action, _ = teacher.act(env)
        _, _, done, timeout, _ = env.step(action)
        if done or timeout:
            break
        feet = float(env.world._lowest_z() - PAD_TOP_Z)
        if not 0.4 <= feet <= 1.0:
            continue
        img = np.asarray(env.last_frame, np.uint8)
        corners, ids, _ = env.world.det.detectMarkers(img)
        if ids is None or PB.DEFAULT_LAYOUT.big_id not in ids.ravel():
            continue                                        # the big marker must be read too
        if best is None or len(ids) > best["n"]:
            best = dict(n=len(ids), img=img.copy(), corners=corners, t=(t + 1) * 0.1, feet=feet)
    env.close()
    if best is None:
        raise SystemExit("no picture found, try another --seed")
    out = cv2.cvtColor(best["img"], cv2.COLOR_GRAY2BGR)
    cv2.aruco.drawDetectedMarkers(out, best["corners"], None, borderColor=(0, 200, 0))
    cv2.imwrite(path, out)
    print(f"camera picture: seed {seed}, {best['t']:.1f} s after the start, feet {best['feet']:.2f} m "
          f"above the pad, {best['n']} of {len(PB.DEFAULT_LAYOUT.markers())} markers read")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("v8", "results", "figures"))
    ap.add_argument("--seed", type=int, default=37003)
    ap.add_argument("--mode", default="straight")
    ap.add_argument("--renderer", default="egl", choices=("egl", "tiny"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pad = os.path.join(a.out, "pad_figure.png")
    draw_pad(pad)
    big, *small = PB.DEFAULT_LAYOUT.markers()
    print(f"pad: {PAD_SIZE:g} m, 1 big marker ({big[3]:.2f} m), {len(small)} small markers "
          f"({small[0][3]:.2f} m)")
    print("saved", pad)

    view = os.path.join(a.out, "camera_view.png")
    drone_camera_picture(view, a.seed, a.mode, a.renderer)
    print("saved", view)


if __name__ == "__main__":
    main()
