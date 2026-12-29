"""Results figure of the paper: two final test flights on Zigzag (PPO-c seed 0).

It reads the files that trace_v8.py wrote (true simulator values) and draws landing_figure.pdf.
It does not fly anything and does not change any value.

Run from the repo root:
  python -m v8.scripts.plot_landing_figure
  python -m v8.scripts.plot_landing_figure --latex     (paper font, needs pdflatex + libertine)

Input : v8/results/traces/ppo_c_s0_shin_zigzag_<seed>.csv and the pictures next to it
Output: v8/results/traces/landing_figure.pdf (for Overleaf) and landing_figure.png (to look at)
"""
import argparse
import csv
import os

import cv2
import matplotlib

FLIGHTS = (("41372", "Safe landing"), ("41010", "Touches and tips over"))
PICTURES = (("first_touch", "first touch"), ("off_plus_2.0s", "2 s after\nmotors off"))
BLUE, ORANGE, INK, GRAY = "#257de0", "#f47230", "#191919", "#666666"
TILT_LIMIT = 30.0          # deg, the limit of the strict test


def load(path):
    """Rows of one flight, the time of the first touch and the motors-off time after the touch."""
    with open(path) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    t_touch = next(r["t"] for r in rows if r["touching"])
    t_off = max(r["t"] for r in rows if not r["motors_off"]) - t_touch
    return rows, t_touch, t_off


def crop_around_pad(path, shift=0, w=330, h=240):
    """Cut the picture to the white platform, so that the drone is easy to see."""
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"picture not found: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ys, xs = (gray[60:] > 150).nonzero()
    cx, top = int((xs.min() + xs.max()) / 2), 60 + ys.min()
    x0 = max(0, min(img.shape[1] - w, cx - w // 2 - shift))
    y0 = max(0, top - 72)
    return img[y0:y0 + h, x0:x0 + w]


def style(ax, t_off, column):
    """Dashed line = first touch, solid line = motors off."""
    ax.axvline(0, color=INK, lw=0.7, ls=(0, (2, 1.5)))
    ax.axvline(t_off, color=INK, lw=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e3e3e3", lw=0.4)
    ax.set_axisbelow(True)
    if column:
        ax.tick_params(labelleft=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=os.path.join("v8", "results", "traces"))
    ap.add_argument("--name", default="ppo_c_s0_shin_zigzag")
    ap.add_argument("--latex", action="store_true", help="use the font of the paper")
    a = ap.parse_args()

    if a.latex:
        matplotlib.use("pgf")
        font = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
                "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}"
                                r"\usepackage[libertine]{newtxmath}"}
    else:
        matplotlib.use("Agg")
        font = {"font.family": "STIXGeneral", "mathtext.fontset": "stix"}
    import matplotlib.pyplot as plt
    plt.rcParams.update(font)
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.5, "pdf.fonttype": 42,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2})

    fig = plt.figure(figsize=(3.35, 3.3))
    grid = fig.add_gridspec(6, 2, height_ratios=[0.68, 0.06, 0.85, 0.85, 0.02, 0.95], hspace=0.30,
                            wspace=0.10, left=0.155, right=0.985, top=0.945, bottom=0.095)

    for c, (seed, title) in enumerate(FLIGHTS):
        base = os.path.join(a.traces, f"{a.name}_{seed}")
        rows, t_touch, t_off = load(base + ".csv")
        t = [r["t"] - t_touch for r in rows]                       # 0 = first touch
        center = (0.155 + 0.555) / 2 if c == 0 else (0.585 + 0.985) / 2
        fig.text(center, 0.965, f"({'ab'[c]}) {title}", ha="center", fontsize=8.8, color=INK)

        # row 1: two pictures
        pics = grid[0, c].subgridspec(1, 2, wspace=0.08)
        for j, (moment, label) in enumerate(PICTURES):
            ax = fig.add_subplot(pics[0, j])
            ax.imshow(crop_around_pad(f"{base}_{moment}.png", shift=25 if c else 0),
                      interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.text(0.5, -0.06, label, transform=ax.transAxes, ha="center", va="top",
                    fontsize=7.2, color=INK, linespacing=1.0)

        # row 2: height of the feet above the pad (only until the strict test has ended)
        end = next((i for i, r in enumerate(rows) if r["motors_off"] and r["tilt"] > TILT_LIMIT),
                   len(rows))
        ax1 = fig.add_subplot(grid[2, c])
        ax1.plot(t[:end], [max(r["hf"], 0) for r in rows[:end]], color=BLUE, lw=1.2)
        ax1.set(ylim=(0, 7.5), yticks=[0, 3, 6], xlim=(-13, 2.2), xticks=[-12, -8, -4, 0])
        ax1.tick_params(labelbottom=False)
        style(ax1, t_off, c)

        # row 3: speed over the ground, drone and pad
        ax2 = fig.add_subplot(grid[3, c])
        ax2.plot(t, [r["v_pad"] for r in rows], color=ORANGE, lw=1.3, ls=(0, (4, 1.5)))
        ax2.plot(t, [r["v_drone"] for r in rows], color=BLUE, lw=1.2)
        ax2.set(ylim=(0, 10), yticks=[0, 4, 8], xlim=(-13, 2.2), xticks=[-12, -8, -4, 0])
        style(ax2, t_off, c)

        # row 4: tilt, only the last seconds
        ax3 = fig.add_subplot(grid[5, c])
        ax3.plot(t, [r["tilt"] for r in rows], color=BLUE, lw=1.3)
        ax3.plot([t_off, 2.3], [TILT_LIMIT, TILT_LIMIT], color=GRAY, lw=0.8, ls=(0, (1, 1)))
        ax3.set(xlim=(-1, 2.3), xticks=[-1, 0, 1, 2], ylim=(0, 190), yticks=[0, 90, 180])
        style(ax3, t_off, c)

        if c == 0:
            for ax, text in ((ax1, "Feet above\npad (m)"), (ax2, "Horizontal\nspeed (m/s)"),
                             (ax3, "Tilt (deg)")):
                ax.set_ylabel(text)
                ax.yaxis.set_label_coords(-0.15, 0.5)
            ax2.text(-6.6, 7.6, "drone", fontsize=7.4, color=INK)
            ax2.text(-3.2, 3.6, "pad", fontsize=7.4, color=INK)
            ax3.text(2.25, 38, r"30$^{\circ}$ limit", ha="right", fontsize=7.4, color=INK)
            ax3.text(-0.06, 150, "touch", ha="right", fontsize=7.4, color=INK)
            ax3.text(t_off + 0.07, 150, "motors off", fontsize=7.4, color=INK)

        first = next(r for r in rows if r["touching"])
        print(f"({'ab'[c]}) flight {seed}: first touch at {t_touch:.2f} s, motors off {t_off:.2f} s "
              f"later, tilt at the touch {first['tilt']:.1f} deg, tilt at the end "
              f"{rows[-1]['tilt']:.1f} deg")

    fig.text(0.55, 0.008, "Time from the first touch (s)", ha="center", fontsize=8)
    for ext in ("pdf", "png"):
        out = os.path.join(a.traces, f"landing_figure.{ext}")
        fig.savefig(out, dpi=300)
        print("saved", out)


if __name__ == "__main__":
    main()
