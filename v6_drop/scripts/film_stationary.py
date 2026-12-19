"""Film the student landing on a STATIONARY pad (pad speed forced to 0 m/s).

Same flight code as eval_student.py (fly(frames=True)), same video layout, same settings as the
final PPO tests (drop shield 0.8, the drone's own touch detector). The ONLY change: every
episode starts with options={"pad_speed": SPEED}, so the platform does not move.
The student is deterministic (mean move, drop if chance > 0.5), exactly as in the exam.

Run (from the repo root, where the folder v6_drop is):
  python -m v6_drop.scripts.film_stationary --ckpt v6_drop/results/runs/ppo2a/r0299.pt --seeds 9000 9001 9002 9003
Output (next to the checkpoint): stationary_<seed>.mp4 and stationary_<seed>.png
Pick the cleanest landing for the slide. Use --speed 0.5 for a very slow pad instead of 0.
"""
import argparse
import os

import torch

from v6_drop.envs import landing_env as E
from v6_drop.scripts import eval_student as ES
from v6_drop.scripts import show_teacher as ST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[9000, 9001, 9002, 9003])
    ap.add_argument("--speed", type=float, default=0.0, help="pad speed in m/s (0 = stationary)")
    ap.add_argument("--shield", type=float, default=0.8, help="drop shield limit, m/s (final runs: 0.8)")
    ap.add_argument("--touch", choices=["perfect", "sensor"], default="sensor")
    ap.add_argument("--touch-hold", type=int, default=10)
    ap.add_argument("--renderer", default="egl", help="egl (default). On a PC without EGL try: tiny")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    model, _ = ES.load(a.ckpt, a.device)
    kw = dict(drop_shield=a.shield)
    tkw, _ = ES.touch_kw(a.touch, a.touch_hold)
    kw.update(tkw)
    env = E.LandingEnv(renderer=a.renderer, seed=0, **kw)

    # force the pad speed in every episode (World.reset takes pad_speed; None would draw U(0, 4))
    orig_reset = env.reset

    def reset(seed=None, options=None):
        return orig_reset(seed=seed, options=dict(options or {}, pad_speed=a.speed))

    env.reset = reset

    out = os.path.dirname(os.path.abspath(a.ckpt))
    try:
        for seed in a.seeds:
            log, info, info0, frames = ES.fly(env, model, seed, a.device, frames=True)
            base = os.path.join(out, f"stationary_{seed}")
            ST.write_video(frames, base + ".mp4")
            ST.plot_episode(log, info, seed, info0["pad_speed"], base + ".png", title="Student, stationary pad")
            print(f"[film] seed {seed}: pad {info0['pad_speed']:.2f} m/s -> {info['outcome']} "
                  f"({base}.mp4)", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
