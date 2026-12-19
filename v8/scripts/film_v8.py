"""V8 films (19 Dec 2026, his "ok... as you say"): videos of FINAL TEST flights, one mp4 per flight.

What it does
  1. Picks flights from the final test file of a model (v8/results/final/<name>_<ours|shin>_500.jsonl),
     or takes the flights given with --flights.
  2. Flies each flight again with the FINAL TEST's own code: v8.scripts.eval_v8.run_task (V7's flight
     loop, not copied), 1 CPU thread, the same device rule, and the same CHUNK: the final test flew 10
     seeds per env, and a flight depends a little on the flights flown before it in that env (found
     19 Dec: seed 41016 alone vs after 41010..41015 gave impact 0.732 vs 0.703). So the seeds from
     the chunk start up to the wanted seed are flown in one fresh env; only the last one is filmed.
     Filming only LOOKS: it renders and reads in World.step_hook / World.frame_hook (after each
     physics step) and after each decision. It never steps the physics, never calls the drone's
     camera, never changes a number of the flight (test: test_v8_film.py, end to end).
  3. CHECKS the flight: the new record must equal the final test record of that seed (every field).
     MATCH -> the video is exactly the flight counted in the tables. MISMATCH -> the file name gets
     _MISMATCH and the differing fields are printed (the video is still a real flight of that seed).
     Run it on the machine that flew the final test: another machine draws the camera pictures a
     little differently (sandbox, 19 Dec: other start tries and impacts), so it cannot MATCH there.

Pick rule (--pick; fixed here, before filming), for each path of the model's final test:
  safe   a strict-safe landing that is TYPICAL: among the safe flights no longer than the median safe
         flight time, the one with the impact closest to the median safe impact (ties: lowest seed).
  fail   a "touched but not safe" flight: Shin's rule says success (first contact on the pad top) but
         our strict referee says no. The most common such outcome on that path (ties: name order),
         its lowest seed. A path with no such flight gets no fail video (straight paths: none).

Each frame (1280 x 720, 25 frames per second = real time):
  left   an outside camera that follows the drone and the pad (smoothed). The ground gets a 4 m grid
         drawn on it IN THE FILM ONLY (the simulator's ground is plain grey, so a moving pad would look
         still); the drone's camera never sees this grid.
  right  top: the picture the drone really used at its last decision (markers it found in green).
         bottom: numbers. "Drone" = what the drone itself has (motors, markers, touch detector, drop);
         "Simulator truth" = true values only the simulator knows (height, offset, speeds, tilt).
  slow motion x4 near touchdown: skids within 0.2 m of the pad top and near the pad (at most 1.5 s of
         flight in a row), and the first 0.6 s after the motors go off.
  start: 1.5 s title card. End: 3 s result card (strict rule and Shin's rule).

Run (repo root; the final test files must exist):
  python -m v8.scripts.film_v8 --name ppo_c_s0 --ckpt v8/results/runs/v8_ppo_c/last.pt --pick --list-only
  python -m v8.scripts.film_v8 --name ppo_c_s0 --ckpt v8/results/runs/v8_ppo_c/last.pt --pick --reel
  python -m v8.scripts.film_v8 --name pid_cam --teacher pid_cam_kp1_vd0.6 --flights shin_wave:41012
Output: v8/results/videos/<name>_<path>_<seed>_<safe|fail|pick>.mp4, videos_<name>.txt (one line per
video: kind, outcome, MATCH), with --reel also reel_<name>.mp4 (all videos in path order).
If ffmpeg is installed, the videos are re-encoded as H.264 (plays in browsers and PowerPoint);
without it they are MPEG-4 (mp4v, plays in VLC).
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter

import cv2
import numpy as np
import pybullet as p

FINAL = os.path.join("v8", "results", "final")
FINAL_SEED0 = {"ours": 40000, "shin": 41000}  # final test seeds (final_test_v8.sh)
CHUNK = 10                                 # seeds per env in the final test (eval_student_v7.CHUNK)
OUT = os.path.join("v8", "results", "videos")
FPS = 25.0
DT = 0.01                                  # s, one physics step
STEP_EVERY = 4                             # physics steps per frame in real time (100 / 25)
W, H = 1280, 720
TOP = 48                                   # title bar height
CW, CH = 832, 520                          # outside camera picture
DW, DH = 448, 280                          # drone camera picture (640 x 400 shrunk)
SLOW_H = 0.20                              # m: skids this close to the pad top -> slow motion
SLOW_LEAVE_H = 0.30                        # m: the slow-motion budget refills above this height
SLOW_MAX = 150                             # physics steps (1.5 s) of slow motion in a row at most
SLOW_OFF = 60                              # physics steps (0.6 s) of slow motion after motors off
TITLE_S, END_S = 1.5, 3.0
CAM_VFOV = 50.0                            # deg, outside camera
GRID_M = 4.0                               # m, film-only ground grid
GREEN, RED, WHITE, YELLOW, GREY = (70, 200, 70), (70, 70, 235), (240, 240, 240), (0, 215, 255), (170, 170, 170)

PATH_NAMES = {
    "random": "Our path: random driver", "straight": "Our path: straight", "wave": "Our path: wave",
    "corners": "Our path: corners", "shin_rw": "Shin path: random walk",
    "shin_straight": "Shin path: straight 8 m/s", "shin_wave": "Shin path: speed wave",
    "shin_circle": "Shin path: circle", "shin_zigzag": "Shin path: zigzag", "shin_uturn": "Shin path: U-turn"}
OUR_PATHS = ("random", "straight", "wave", "corners")
SHIN_PATHS = ("shin_rw", "shin_straight", "shin_wave", "shin_circle", "shin_zigzag", "shin_uturn")
OUTCOME_WORDS = {"success": "SAFE LANDING", "tip_over": "tip-over", "slide_off": "slid off the pad",
                 "not_still": "not still on the pad after 2 s", "hard_landing": "hard landing (> 1 m/s)",
                 "crash_ground": "crash on the ground", "crash_platform": "crash into the pad side",
                 "timeout": "time limit reached", "lost": "lost the pad", "flip": "flipped in the air"}


# ------------------------------------------------------------------ picking flights
def suite_of(path):
    return "shin" if path.startswith("shin_") else "ours"


def final_file(name, suite, final_dir=FINAL):
    return os.path.join(final_dir, f"{name}_{suite}_500.jsonl")


def load_records(name, final_dir=FINAL):
    """{(path, seed): record} from the model's final test files (both suites, if present)."""
    out = {}
    for suite in ("ours", "shin"):
        f = final_file(name, suite, final_dir)
        if os.path.exists(f):
            for line in open(f):
                r = json.loads(line)
                out[(r["mode"], int(r["seed"]))] = r
    return out


def pick_flights(recs, paths):
    """The fixed pick rule (module text). recs: list of records. Returns [(path, seed, kind)]."""
    picks = []
    for m in paths:
        sub = sorted((r for r in recs if r["mode"] == m), key=lambda r: r["seed"])
        ok = [r for r in sub if r["outcome"] == "success" and r.get("impact") is not None]
        if ok:
            t_med = statistics.median(r["t"] for r in ok)
            i_med = statistics.median(r["impact"] for r in ok)
            short = [r for r in ok if r["t"] <= t_med]
            best = min(short, key=lambda r: (abs(r["impact"] - i_med), r["seed"]))
            picks.append((m, int(best["seed"]), "safe"))
        bad = [r for r in sub if r["outcome"] != "success" and r.get("shin_ok")]
        if bad:
            counts = Counter(r["outcome"] for r in bad)
            kind = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            picks.append((m, int(min(r["seed"] for r in bad if r["outcome"] == kind)), "fail"))
    return picks


def parse_flights(items):
    out = []
    for it in items:
        m, s = it.split(":")
        assert m in PATH_NAMES, f"unknown path {m!r}"
        out.append((m, int(s), "pick"))
    return out


# ------------------------------------------------------------------ film-only drawing helpers
def put(img, text, x, y, color=WHITE, scale=0.55, thick=1, box=True):
    """Text on a dark box (readable after video compression)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    if box:
        y0, y1, x1 = max(y - th - 5, 0), min(y + base + 3, img.shape[0]), min(x + tw + 6, img.shape[1])
        x0 = max(x - 4, 0)
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.3).astype(np.uint8)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class ChaseCamera:
    """Outside camera behind and above, framing drone and pad; smoothed in simulated time."""

    def __init__(self, w=CW, h=CH, vfov=CAM_VFOV):
        self.w, self.h = int(w), int(h)
        self.vfov = float(vfov)
        self.proj = p.computeProjectionMatrixFOV(self.vfov, self.w / self.h, 0.05, 400.0)
        ty = np.tan(np.radians(self.vfov) / 2)
        tx = ty * self.w / self.h
        jj, ii = np.meshgrid(np.arange(self.w), np.arange(self.h))
        self._xn = ((2 * (jj + 0.5) / self.w - 1) * tx).astype(np.float32)
        self._yn = ((1 - 2 * (ii + 0.5) / self.h) * ty).astype(np.float32)
        self.state = None

    @staticmethod
    def goal(drone, pad, psi):
        target = 0.45 * drone + 0.55 * pad
        sep = float(np.linalg.norm(drone - pad))
        dist = float(np.clip(2.8 + 1.2 * sep, 3.2, 18.0))
        return target, dist, float(psi)

    def update(self, drone, pad, psi, dt=DT):
        target, dist, psi = self.goal(np.asarray(drone, float), np.asarray(pad, float), psi)
        if self.state is None:
            self.state = dict(target=target, dist=dist, psi=psi)
            return
        s = self.state
        a_t, a_d, a_p = (1 - np.exp(-dt / tau) for tau in (0.12, 0.6, 0.8))
        s["target"] = s["target"] + a_t * (target - s["target"])
        s["dist"] += a_d * (dist - s["dist"])
        dpsi = (psi - s["psi"] + np.pi) % (2 * np.pi) - np.pi
        s["psi"] += a_p * dpsi

    def eye_target(self):
        s = self.state
        el, side = np.radians(24.0), np.radians(35.0)            # from behind-left, 24 deg above
        back = np.array([np.cos(s["psi"] + side), np.sin(s["psi"] + side), 0.0])
        eye = s["target"] - s["dist"] * np.cos(el) * back + np.array([0, 0, s["dist"] * np.sin(el)])
        return eye, s["target"]

    def ground_xy(self, eye, target):
        """World x, y of the ground point (z = 0) seen by every pixel, and the ray length."""
        f = target - eye
        f = f / np.linalg.norm(f)
        r = np.cross(f, [0.0, 0.0, 1.0])
        r = r / np.linalg.norm(r)
        u = np.cross(r, f)
        dz = f[2] + self._xn * r[2] + self._yn * u[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dz < -1e-6, -eye[2] / dz, np.inf)
        x = eye[0] + t * (f[0] + self._xn * r[0] + self._yn * u[0])
        y = eye[1] + t * (f[1] + self._xn * r[1] + self._yn * u[1])
        return x, y, t

    def render(self, world):
        eye, target = self.eye_target()
        view = p.computeViewMatrix(eye.tolist(), target.tolist(), [0, 0, 1])
        _, _, rgba, _, seg = p.getCameraImage(self.w, self.h, view, self.proj, renderer=world.cam._pflag,
                                              physicsClientId=world.cid)
        bgr = cv2.cvtColor(np.asarray(rgba, np.uint8).reshape(self.h, self.w, 4), cv2.COLOR_RGBA2BGR)
        seg = np.asarray(seg).reshape(self.h, self.w)
        ground = (seg >= 0) & ((seg & ((1 << 24) - 1)) == world.ground)
        return grid_on_ground(bgr, ground, *self.ground_xy(eye, target))


def grid_on_ground(bgr, ground, x, y, t, cell=GRID_M):
    """Film only: darken a checker board and lines on the ground pixels (fades with distance)."""
    ok = ground & np.isfinite(t)
    t = np.where(ok, t, 1e6)
    xs, ys = np.where(ok, x, 0.0) / cell, np.where(ok, y, 0.0) / cell
    fade = np.where(ok, np.clip(1.0 - t / 120.0, 0.0, 1.0), 0.0)
    checker = ((np.floor(xs) + np.floor(ys)) % 2).astype(np.float32)
    lw = np.clip(0.02 * t, 0.03, 0.25) / cell
    fx, fy = np.abs(xs - np.round(xs)), np.abs(ys - np.round(ys))
    line = ((fx < lw) | (fy < lw)).astype(np.float32)
    k = 1.0 - fade * (0.12 * checker + 0.35 * line)
    return np.clip(bgr * k[..., None], 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ the recorder
class Recorder:
    """Writes the frames of ONE flight while V7's flight loop flies it. Only reads and renders."""

    def __init__(self, path_mp4, title, path, seed, kind, limit_s):
        self.path_mp4, self.title, self.path, self.seed, self.kind = path_mp4, title, path, seed, kind
        self.limit_s = limit_s
        self.vw = cv2.VideoWriter(path_mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        assert self.vw.isOpened(), f"cannot write {path_mp4}"
        self.cam = ChaseCamera()
        self.n_frames = 0
        self.env = None
        self.final_info = None

    # -- hooks
    def start(self, env):
        self.env, w = env, env.world
        self.n_phys = 0
        self.motors_off = False
        self.slow_used = 0
        self.off_k = 0
        self.last_note = ""
        self.drone_pic = self.drone_panel()
        self._old_step_hook, self._old_frame_hook = w.step_hook, w.frame_hook
        w.step_hook, w.frame_hook = self._on_step, self._on_off_step
        self._update_cam()
        self.last = self.compose(slow=False)
        title = self.last.copy()
        title[TOP:] = (title[TOP:] * 0.35).astype(np.uint8)
        put(title, PATH_NAMES[self.path], 60, 220, YELLOW, 1.3, 2)
        put(title, self.title, 60, 290, WHITE, 0.8, 1)
        put(title, f"final test flight {self.seed}   (time limit {self.limit_s:.0f} s)", 60, 340, WHITE, 0.8, 1)
        put(title, "pad speed: " + pad_words(self.path), 60, 390, GREY, 0.7, 1)
        for _ in range(int(TITLE_S * FPS)):
            self._write(title)

    def _update_cam(self):
        w = self.env.world
        s = w.true_state()
        self.cam.update(s["pos"], np.asarray(s["pad_center"], float), w.plat.psi)

    def _on_step(self, k):
        if self._old_step_hook is not None:
            self._old_step_hook(k)
        self._phys(slow_zone=self._in_slow_zone())

    def _on_off_step(self, k):
        if self._old_frame_hook is not None:
            self._old_frame_hook(k)
        self.motors_off = True
        self.off_k = k
        self._phys(slow_zone=k <= SLOW_OFF, budget=False)

    def _in_slow_zone(self):
        w = self.env.world
        hf = self.feet_above_pad()
        s = w.true_state()
        off = np.asarray(s["pos"])[:2] - np.asarray(s["pad_center"])[:2]
        near = float(np.hypot(*off)) < w.plat_half + 0.5
        if hf > SLOW_LEAVE_H:
            self.slow_used = 0
        return hf < SLOW_H and near

    def _phys(self, slow_zone, budget=True):
        self.n_phys += 1
        self._update_cam()
        slow = slow_zone and (not budget or self.slow_used < SLOW_MAX)
        if slow and budget:
            self.slow_used += 1
        if slow or self.n_phys % STEP_EVERY == 0:
            self.last = self.compose(slow=slow)
            self._write(self.last)

    def after_step(self, info, done):
        self.last_note = ""
        if info.get("drop_requested"):
            self.last_note = "drop pressed"
        if info.get("shield_veto"):
            self.last_note = "drop BLOCKED by the shield"
        self.drone_pic = self.drone_panel()
        if done:
            self.final_info = info
            self._update_cam()
            self.last = self.compose(slow=False)
            self._write(self.last)

    # -- pictures
    def feet_above_pad(self):
        from v7.envs.platform_v7 import PAD_TOP_Z
        hf = float(self.env.world._lowest_z() - PAD_TOP_Z)
        return 0.0 if -0.005 < hf < 0.0 else hf               # resting skids: no "-0.00" on screen

    def drone_panel(self):
        img = getattr(self.env, "last_frame", None)
        if img is None:
            pic = np.zeros((DH, DW, 3), np.uint8)
            put(pic, "no picture", 10, 30, RED)
            return pic, 0
        img = np.asarray(img, np.uint8)
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        n = 0
        try:
            corners, ids, _ = self.env.world.det.detectMarkers(img)
            if ids is not None:
                n = len(ids)
                cv2.aruco.drawDetectedMarkers(bgr, corners, None, borderColor=(0, 255, 0))
        except Exception:
            pass
        return cv2.resize(bgr, (DW, DH), interpolation=cv2.INTER_AREA), n

    def numbers(self):
        w = self.env.world
        s = w.true_state()
        pos, pad = np.asarray(s["pos"], float), np.asarray(s["pad_center"], float)
        vrel = np.asarray(s["v"], float) - w.pad_point_velocity(pos)
        pad_a = float(np.linalg.norm(np.asarray(s.get("pad_a", np.zeros(3)), float)[:2]))
        det = getattr(w, "detector", None)
        hold = None if det is None else f"{min(det.count, det.hold_steps)}/{det.hold_steps}"
        k = w._k + (self.off_k if self.motors_off else 0)   # the clock goes on while the referee watches
        return dict(t=k * DT, pad_v=float(w.plat.v), pad_a=pad_a, hf=self.feet_above_pad(),
                    off=float(np.hypot(*(pos - pad)[:2])), v_flat=float(np.hypot(*vrel[:2])),
                    v_down=float(-vrel[2]), tilt=float(np.degrees(w._tilt())), hold=hold,
                    on_pad=len(p.getContactPoints(bodyA=w.quad.body, bodyB=w.plat.body,
                                                  physicsClientId=w.cid)) > 0)

    def compose(self, slow):
        frame = np.zeros((H, W, 3), np.uint8)
        frame[:] = (28, 28, 28)
        put(frame, f"{PATH_NAMES[self.path]}   |   {self.title}   |   flight {self.seed}", 14, 32,
            WHITE, 0.7, 1, box=False)
        frame[TOP:TOP + CH, :CW] = self.cam.render(self.env.world)
        pic, n_ids = self.drone_pic
        frame[TOP:TOP + DH, CW:CW + DW] = pic
        seen = f"drone camera: {n_ids} marker{'s' if n_ids > 1 else ''} seen" if n_ids else "drone camera: pad NOT seen"
        put(frame, seen,
            CW + 8, TOP + 22, GREEN if n_ids else RED, 0.55)
        v = self.numbers()
        x, y, dy = CW + 14, TOP + DH + 34, 27
        put(frame, "DRONE", x, y, YELLOW, 0.6, 1, box=False)
        rows = [("motors", "OFF" if self.motors_off else "ON", RED if self.motors_off else GREEN),
                ("touch detector", "-" if v["hold"] is None else f"hold {v['hold']}", WHITE),
                ("last decision", self.last_note or "-", YELLOW if self.last_note else WHITE)]
        for i, (k, val, col) in enumerate(rows):
            put(frame, f"{k:15s}", x, y + dy * (i + 1), GREY, 0.55, 1, box=False)
            put(frame, val, x + 175, y + dy * (i + 1), col, 0.55, 1, box=False)
        y += dy * (len(rows) + 1) + 12
        put(frame, "SIMULATOR TRUTH", x, y, YELLOW, 0.6, 1, box=False)
        rows = [("skids above pad", f"{v['hf']:5.2f} m"), ("from pad centre", f"{v['off']:5.2f} m"),
                ("vs pad: sideways", f"{v['v_flat']:5.2f} m/s"), ("vs pad: down", f"{v['v_down']:5.2f} m/s"),
                ("tilt", f"{v['tilt']:5.1f} deg"), ("pad speed", f"{v['pad_v']:5.2f} m/s"),
                ("pad accel.", f"{v['pad_a']:5.2f} m/s2"), ("touching pad", "yes" if v["on_pad"] else "no")]
        for i, (k, val) in enumerate(rows):
            put(frame, f"{k:16s}", x, y + dy * (i + 1), GREY, 0.55, 1, box=False)
            put(frame, val, x + 175, y + dy * (i + 1), WHITE, 0.55, 1, box=False)
        put(frame, f"t = {v['t']:5.2f} s", 14, TOP + CH + 40, WHITE, 0.9, 2, box=False)
        put(frame, f"limit {self.limit_s:.0f} s", 14, TOP + CH + 72, GREY, 0.6, 1, box=False)
        if slow:
            put(frame, "SLOW MOTION x4", 260, TOP + CH + 40, YELLOW, 0.9, 2, box=False)
        if self.motors_off:
            put(frame, "motors off: the referee watches for 2 s", 260, TOP + CH + 72, GREY, 0.6, 1, box=False)
        return frame

    def end_card(self, rec, match):
        frame = self.last.copy()
        frame[TOP + CH:, :CW] = (28, 28, 28)
        o = rec["outcome"]
        col = GREEN if o == "success" else RED
        strict = "SAFE LANDING" if o == "success" else f"NOT SAFE: {OUTCOME_WORDS.get(o, o)}"
        put(frame, f"Strict rule: {strict}", 14, TOP + CH + 40, col, 0.9, 2, box=False)
        extra = []
        if rec.get("impact") is not None:
            extra.append(f"impact {rec['impact']:.2f} m/s")
        if rec.get("landed_by"):
            extra.append({"drop": "motors cut by a drop", "touch_detect": "motors cut by the touch detector"}
                         .get(rec["landed_by"], rec["landed_by"]))
        extra.append(f"flight time {rec['t'] / 10:.1f} s")
        put(frame, "   ".join(extra), 14, TOP + CH + 75, WHITE, 0.6, 1, box=False)
        shin = "success (first contact on the pad top)" if rec.get("shin_ok") else "fail"
        put(frame, f"Shin's rule: {shin}", 14, TOP + CH + 108, GREEN if rec.get("shin_ok") else RED, 0.6, 1,
            box=False)
        put(frame, "same as the final test record" if match else "NOT the same as the final test record",
            14, TOP + CH + 138, GREY if match else RED, 0.5, 1, box=False)
        for _ in range(int(END_S * FPS)):
            self._write(frame)

    def _write(self, frame):
        self.vw.write(frame)
        self.n_frames += 1

    def close(self):
        self.vw.release()


def pad_words(path):
    return {"random": "random plan: hold, speed up, slow down, turn (up to 9 m/s)",
            "straight": "straight line, steady speed (up to 9 m/s)",
            "wave": "straight line, speed rises and falls (up to 9 m/s)",
            "corners": "straight, then sharp 90 deg turns (up to 9 m/s)",
            "shin_rw": "random walk, changes every 0.1 s (up to 8 m/s)",
            "shin_straight": "straight line at 8 m/s",
            "shin_wave": "straight line, speed 6 +- 2 m/s (wave)",
            "shin_circle": "circle, 4 m/s, radius 10 m",
            "shin_zigzag": "zigzag, sharp left-right turns",
            "shin_uturn": "drives, then turns back 180 deg"}[path]


# ------------------------------------------------------------------ flying with the final test's code
def chunk_seeds(seed, seed0, chunk=CHUNK):
    """The seeds the final test flew in the SAME env before this seed, and this seed.
    Why (found 19 Dec in the sandbox): a flight depends a little on the flights flown before it in
    the same env (the simulator keeps some state across resets); the final test flew its seeds in
    chunks of 10 per env (eval_student_v7.CHUNK), from seed0. So the exact flight of the table is
    the last flight of chunk_start .. seed in one fresh env."""
    assert seed >= seed0, (seed, seed0)
    start = seed0 + ((seed - seed0) // chunk) * chunk
    return list(range(start, seed + 1))


def fly_and_film(task, rec_holder, target):
    """Runs eval_v8.run_task (the final test's flight loop) on task["seeds"] in ONE env; the
    Recorder films only the flight of seed `target` (the last one). Returns that flight's record
    (exactly what the final test wrote for it, if nothing differs)."""
    import v7.config as C7
    from v8 import config_v8 as C8
    from v8.scripts import eval_v8 as E8
    assert task["seeds"][-1] == target
    assert CHUNK == E8.E7.CHUNK, "the final test's chunk size changed"
    E8.use_v8_factories()
    real = C8.make_env

    def make_env_filmed(**kw):
        env = real(**kw)
        rec = rec_holder["rec"]
        orig_reset, orig_step = env.reset, env.step
        state = {"on": False}

        def reset(*a, **k):
            out = orig_reset(*a, **k)
            state["on"] = k.get("seed") == target
            if state["on"]:
                rec.start(env)
            return out

        def step(act):
            out = orig_step(act)
            if state["on"]:
                rec.after_step(out[4], bool(out[2] or out[3]))
            return out

        env.reset, env.step = reset, step
        return env

    C7.make_env = make_env_filmed
    try:
        chunk = E8.E7.run_task(task)
    finally:
        C7.make_env = real
    assert len(chunk) == len(task["seeds"]) and chunk[-1]["seed"] == target
    return chunk[-1]


def compare(new, ref):
    """Fields that differ after the same JSON round trip as the final test file."""
    new = json.loads(json.dumps(new))
    keys = sorted(set(new) | set(ref))
    return {k: (ref.get(k), new.get(k)) for k in keys if new.get(k) != ref.get(k)}


def h264(path_mp4):
    """Re-encode as H.264 if ffmpeg exists (browsers / PowerPoint). Returns True if done."""
    if not shutil.which("ffmpeg"):
        return False
    tmp = path_mp4[:-4] + "_h264.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path_mp4, "-c:v", "libx264", "-preset",
                    "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", tmp], check=False)
    if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
        os.replace(tmp, path_mp4)
        return True
    return False


def make_reel(files, path_mp4):
    """All videos one after the other (same size and rate), with a short black gap."""
    vw = cv2.VideoWriter(path_mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    black = np.zeros((H, W, 3), np.uint8)
    n = 0
    for f in files:
        cap = cv2.VideoCapture(f)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if fr.shape[:2] != (H, W):
                fr = cv2.resize(fr, (W, H))
            vw.write(fr)
            n += 1
        cap.release()
        for _ in range(int(0.5 * FPS)):
            vw.write(black)
            n += 1
    vw.release()
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="model name as in the final test files, e.g. ppo_c_s0")
    ap.add_argument("--ckpt", default=None, help="the model's checkpoint (or --teacher)")
    ap.add_argument("--teacher", default=None, help="a V8 teacher or PID name (or --ckpt)")
    ap.add_argument("--setup", default="v8")
    ap.add_argument("--pick", action="store_true", help="pick flights with the fixed rule (module text)")
    ap.add_argument("--flights", nargs="+", default=None, help="path:seed ... (instead of --pick)")
    ap.add_argument("--paths", nargs="+", default=None, help="with --pick: only these paths")
    ap.add_argument("--list-only", action="store_true", help="print the flights, film nothing")
    ap.add_argument("--reel", action="store_true", help="also one video of all, in path order")
    ap.add_argument("--final-dir", default=FINAL)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--device", default=None, help="as the final test: default = cuda if available")
    a = ap.parse_args(argv)
    assert (a.ckpt is None) != (a.teacher is None), "give --ckpt or --teacher (one of them)"
    assert a.pick != (a.flights is not None), "give --pick or --flights (one of them)"
    recs = load_records(a.name, a.final_dir)
    if a.pick:
        assert recs, f"no final test files for {a.name!r} in {a.final_dir}"
        have = [m for m in (*OUR_PATHS, *SHIN_PATHS) if any(k[0] == m for k in recs)]
        paths = [m for m in have if a.paths is None or m in a.paths]
        flights = pick_flights(list(recs.values()), paths)
    else:
        flights = parse_flights(a.flights)
    print(f"[film] {a.name}: {len(flights)} flights", flush=True)
    for m, s, kind in flights:
        r = recs.get((m, s))
        print(f"  {kind:4s} {m:14s} {s}  final test: " +
              ("(no record)" if r is None else f"{r['outcome']}, shin_ok {r.get('shin_ok')}, "
               f"impact {r.get('impact')}, t {r['t'] / 10:.1f} s"), flush=True)
    if a.list_only:
        return flights
    os.makedirs(a.out, exist_ok=True)
    who = f"model: {a.name}" + (f" ({a.teacher})" if a.teacher else "")
    done, lines = [], []
    for m, s, kind in flights:
        t0 = time.time()
        base = os.path.join(a.out, f"{a.name}_{m}_{s}_{kind}")
        tmp = base + "_part.mp4"
        limit = 30.0 if suite_of(m) == "shin" else 60.0
        holder = {"rec": Recorder(tmp, who, m, s, kind, limit)}
        task = dict(ckpt=a.ckpt, teacher=a.teacher, mode=m, seeds=chunk_seeds(s, FINAL_SEED0[suite_of(m)]),
                    device=a.device, gimbal_schedule="none", blind_climb=False, setup=a.setup)
        rec = holder["rec"]
        try:
            new = fly_and_film(task, holder, s)
            ref = recs.get((m, s))
            diff = None if ref is None else compare(new, ref)
            match = diff == {}
            rec.end_card(new, match)
        finally:
            rec.close()
        tag = "MATCH" if match else ("NO_RECORD" if ref is None else "MISMATCH")
        final = base + ("" if match else "_" + tag) + ".mp4"
        os.replace(tmp, final)
        enc = h264(final)
        done.append(final)
        line = (f"{os.path.basename(final)}  {kind}  {new['outcome']}  shin_ok {new['shin_ok']}  "
                f"impact {new.get('impact')}  t {new['t'] / 10:.1f} s  {tag}  frames {rec.n_frames}  "
                f"{'h264' if enc else 'mp4v'}  {time.time() - t0:.0f} s")
        lines.append(line)
        print(f"[film] {line}", flush=True)
        if diff:
            for k, (want, got) in diff.items():
                print(f"         differs: {k}: final test {want!r}, now {got!r}", flush=True)
    with open(os.path.join(a.out, f"videos_{a.name}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    if a.reel and done:
        reel = os.path.join(a.out, f"reel_{a.name}.mp4")
        n = make_reel(done, reel)
        enc = h264(reel)
        print(f"[film] reel: {reel}  ({n} frames, {n / FPS / 60:.1f} min, {'h264' if enc else 'mp4v'})", flush=True)
    n_match = sum("  MATCH  " in x for x in lines)
    print(f"[film] done: {len(done)} videos, {n_match} MATCH -> {a.out}/videos_{a.name}.txt", flush=True)
    return lines


if __name__ == "__main__":
    main(sys.argv[1:])
