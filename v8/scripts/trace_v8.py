"""V8 traces (24 Dec 2026, his "yes"): the numbers of FINAL TEST flights over time, for the results
figure of the AIR paper.

It flies chosen final test flights again with film_v8's exact replay (the final test's own flight
loop, the same chunk of seeds in one env) and writes, after every physics step (0.01 s), the true
height, speeds and tilt. It also saves a few outside pictures. Like the film it only LOOKS.

Default flights (picked by film_v8's rule of 19 Dec, fixed before any film; PPO-c seed 0):
  shin_zigzag 41372   the typical safe landing on Zigzag
  shin_zigzag 41010   the most common "touched but not safe" outcome on Zigzag (tip-over), lowest seed

A tip-over ends the test at 30 deg. To show what happens next, the motors-off physics is continued
AFTER the record is taken, up to the end of the 2 s window (column after_judged = 1). This cannot
change the record.

Run (repo root, on the machine that flew the final test):
  python -m v8.scripts.trace_v8
Output: v8/results/traces/<name>_<path>_<seed>.csv, <name>_<path>_<seed>_<moment>.png, summary.txt
and v8/results/traces.zip with all of them.
CSV columns: t [s], hf (lowest point of the drone above the pad top) [m], off (drone center to pad
center, horizontal) [m], v_drone / v_pad / v_rel (horizontal speeds; v_rel relative to the pad point
under the drone) [m/s], vz (vertical speed) [m/s], tilt [deg], touching (0/1), motors_off (0/1),
after_judged (0/1), drone_x, drone_y, pad_x, pad_y, pad_psi [m, rad].
"""
import argparse
import csv
import os
import shutil
import sys

import cv2
import numpy as np
import pybullet as p

from v8.scripts import film_v8 as F

OUT = os.path.join("v8", "results", "traces")
FLIGHTS = ("shin_zigzag:41372", "shin_zigzag:41010")
COLS = ("t", "hf", "off", "v_drone", "v_pad", "v_rel", "vz", "tilt", "touching", "motors_off",
        "after_judged", "drone_x", "drone_y", "pad_x", "pad_y", "pad_psi")
WINDOW = 200                       # physics steps of the 2 s window
BEFORE_TOUCH = (4.0, 2.0, 0.5)     # s before the first touch: pictures
AFTER_OFF = (0.2, 0.5, 1.0, 2.0)   # s after the motors go off: pictures


class Tracer:
    """Takes the place of film_v8.Recorder (start / after_step); writes numbers, not a video."""

    def __init__(self, base, first_s=None):
        self.base = base
        self.rows, self.pics = [], []
        self.cam = F.ChaseCamera(w=960, h=600)
        self.first_s = first_s
        self.after_judged = False
        self.off_k = 0
        self.touched = False

    def start(self, env):
        self.env, w = env, env.world
        self._step0, self._frame0 = w.step_hook, w.frame_hook
        w.step_hook, w.frame_hook = self._on_step, self._on_off
        close = env.close

        def close_after_tail():
            try:
                self._tail()
            finally:
                close()
        env.close = close_after_tail
        self._row()

    def _on_step(self, k):
        if self._step0 is not None:
            self._step0(k)
        self._row()

    def _on_off(self, k):
        if self._frame0 is not None:
            self._frame0(k)
        self.off_k = k
        self._row()

    def after_step(self, info, done):
        pass

    def _tail(self):
        """After the record is taken: let a judged tip-over go on to the end of the 2 s window."""
        self.after_judged = True
        w = self.env.world
        while 0 < self.off_k < WINDOW:
            w._motors_off_step()                       # calls _on_off through the frame hook

    def _row(self):
        w = self.env.world
        s = w.true_state()
        pos, v = np.asarray(s["pos"], float), np.asarray(s["v"], float)
        pad = np.asarray(s["pad_center"], float)
        vrel = v - w.pad_point_velocity(pos)
        t = (w._k + self.off_k) * F.DT
        touching = len(p.getContactPoints(bodyA=w.quad.body, bodyB=w.plat.body, physicsClientId=w.cid)) > 0
        tilt = float(np.degrees(np.arccos(np.clip(s["R"][2, 2], -1.0, 1.0))))
        self.rows.append((round(t, 3), float(w._lowest_z() - F_PAD_TOP()), float(np.hypot(*(pos - pad)[:2])),
                          float(np.hypot(*v[:2])), float(w.plat.v), float(np.hypot(*vrel[:2])), float(v[2]),
                          tilt, int(touching), int(self.off_k > 0), int(self.after_judged),
                          pos[0], pos[1], pad[0], pad[1], float(w.plat.psi)))
        self.cam.update(pos, pad, w.plat.psi)
        self._pictures(t, touching)

    def _pictures(self, t, touching):
        name = None
        if self.off_k == 0:
            if self.first_s is not None:
                for b in BEFORE_TOUCH:
                    if abs(t - (self.first_s - b)) < F.DT / 2:
                        name = f"before_{b:.1f}s"
            if touching and not self.touched:
                self.touched, name = True, "first_touch"
        else:
            for a in AFTER_OFF:
                if self.off_k == int(round(a / F.DT)):
                    name = f"off_plus_{a:.1f}s"
        if name:
            cv2.imwrite(f"{self.base}_{name}.png", self.cam.render(self.env.world))
            self.pics.append(name)

    def save(self):
        with open(self.base + ".csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(COLS)
            for r in self.rows:
                wr.writerow([x if isinstance(x, int) else f"{x:.5f}" for x in r])


def F_PAD_TOP():
    from v7.envs.platform_v7 import PAD_TOP_Z
    return PAD_TOP_Z


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ppo_c_s0")
    ap.add_argument("--ckpt", default=os.path.join("v8", "results", "runs", "v8_ppo_c", "last.pt"))
    ap.add_argument("--teacher", default=None, help="tests only: a teacher or PID name instead of --ckpt")
    ap.add_argument("--flights", nargs="+", default=list(FLIGHTS))
    ap.add_argument("--final-dir", default=F.FINAL)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    ckpt = None if a.teacher else a.ckpt
    if ckpt is not None and not os.path.exists(ckpt):
        raise SystemExit(f"checkpoint not found: {ckpt} (run this from the repo root on the laptop)")
    os.makedirs(a.out, exist_ok=True)
    recs = F.load_records(a.name, a.final_dir)
    lines = []
    for m, seed, _ in F.parse_flights(a.flights):
        ref = recs.get((m, seed))
        tr = Tracer(os.path.join(a.out, f"{a.name}_{m}_{seed}"), None if ref is None else ref.get("first_s"))
        task = dict(ckpt=ckpt, teacher=a.teacher, mode=m,
                    seeds=F.chunk_seeds(seed, F.FINAL_SEED0[F.suite_of(m)]), device=a.device,
                    gimbal_schedule="none", blind_climb=False, setup="v8")
        print(f"[trace] {m} {seed}: flying {len(task['seeds'])} flights, the last one is saved", flush=True)
        new = F.fly_and_film(task, {"rec": tr}, seed)
        tr.save()
        diff = None if ref is None else F.compare(new, ref)
        tag = "NO_RECORD" if diff is None else ("MATCH" if diff == {} else "MISMATCH")
        line = (f"{m} {seed}  {new['outcome']}  shin_ok {new['shin_ok']}  impact {new['impact']}  "
                f"first_s {new['first_s']}  landed_by {new['landed_by']}  rows {len(tr.rows)}  "
                f"pictures {len(tr.pics)}  {tag}")
        lines.append(line)
        print(f"[trace] {line}", flush=True)
        for k, (want, got) in (diff or {}).items():
            lines.append(f"    differs: {k}: final test {want!r}, now {got!r}")
            print(lines[-1], flush=True)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    z = shutil.make_archive(os.path.abspath(a.out), "zip", a.out)
    print(f"[trace] done. Send this file: {z}", flush=True)
    return lines


if __name__ == "__main__":
    main(sys.argv[1:])
