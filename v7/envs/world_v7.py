"""v7 S1d: the V7 world (20 Nov 2026; referee fix in S2a, D3).

Same rules as the V6 world (v6_drop/envs/world.py: flight checks, drop, touch detector,
referee with the five landing checks, start rules). Changed parts only:

  part              V6 (Stage 1)                      V7
  pad               PlatformS1, straight, 0 to 4 m/s  PlatformV7 (S1a): random driver or a named
                                                      path, 0 to v_max (9 default, 8 fallback)
  pad random stream shared with the start geometry    its OWN stream (rng_pad): changing the
                                                      pad never shifts the drone's start
  drone             LMF2Quad (legs, stands 0.152 m)   S500Quad (S1b, skids, stands 0.22 m)
  lowest point      V6 feet + body corners            s500.lowest_z (skids, plate, arm tips)
  camera            fixed 60 deg + PB.measure         GimbalCamera (S1c, 60 default, 45 option)
                                                      + measure_gimbal
  flight limit      HORIZON 300 decisions (30 s)      600 (60 s)
  lost              > 15 m from the pad               > 40 m
  ground picture    grey box 200 m x 200 m            grey box 4 km x 4 km (a 9 m/s pad drives up
                                                      to 540 m in 60 s; past the old box the
                                                      camera would see the empty background)
  true_state        pad centre and velocity           + pad acceleration, turn rate, heading,
                                                      speed, driver phase (teacher, S2)
  info["pad"]       (none)                            mode, start / mean / max / end speed
  referee check 5   "still": drone vs pad CENTRE      drone vs the pad point UNDER the drone
                    velocity (pad never turned)       (centre velocity + turn; S2a fix, D3)

Start rules: the same values as V6 (height U(2, 5) m, offset +-3 m, yaw +-10 deg from the
pad heading, speed +-1 m/s, turn rate +-10 deg/s, pad centre in view, >= 1 marker seen).

ONE EGL world per process, as in V6: V6 and V7 worlds share the same counter.

A1 (4 Dec 2026, paper plan): TEST-ONLY options for the Shin et al. (RA-L 2026) comparison.
reset(start=..., horizon=...); both default from the pad mode, so every old call is unchanged:
  start "ours"  (default for our 4 paths)  the rules above
        "shin"  (default for the shin_* modes; their Tables I and II) height U(2, 8) m,
                offset U(-3, 3) m per axis, drone yaw = pad heading + U(-60, 60) deg, speed
                U(-1, 1) m/s per axis, turn rate U(-10, 10) deg/s per axis; pad centre in view
                and >= 1 marker seen (as ours). Same random streams and the same number of
                draws per try as ours: only the ranges differ.
  horizon       decisions before "timeout": HORIZON (600 = 60 s) for ours, 300 (30 s, their
                limit) for the shin_* modes.
Every flight also records the FIRST contact of the drone (pad top / pad side / ground) and its
time: info["first_contact"] = dict(kind, t_s). Shin et al. count a success at the first
contact with the pad's upper surface (the episode ends there); our referee goes on (impact,
tip, slide, still for 2 s). The eval script reports both.

A5 (5 Dec 2026, his "both (difficulty training + zoom)"):
  lens_schedule (World option, setup rbz): the lens ZOOMS with the height used by the gimbal
        schedule: LENS_SCHEDULES["z120to90"] = 120 deg at <= 3 m, 90 deg at >= 5 m, linear in
        between (set before every picture, like the gimbal tilt). Why (sandbox reading map, 400
        poses, heights 4 to 8 m): the 120 deg lens reads the marker on 39 % of poses with the pad
        5 to 8 m ahead and 3 % at 8 to 11 m; 90 deg at 60 deg tilt reads 99 % and 64 %. Below 3 m
        the camera is exactly rb's (120 deg, 60 deg), so the landing view does not change.
  reset(start_cfg=dict(h=(lo, hi), yaw_deg=Y)) (TRAINING only, difficulty levels): replaces the
        start height range and the yaw offset of the chosen start rule for one flight (same
        draws, so the random streams stay in step). reset(rw=...) passes the random-walk
        strength to the pad (platform_v7). Defaults (None) = everything as before.
"""
import numpy as np
import pybullet as p

from v6_drop.envs import lmf2_params as P
from v6_drop.envs import pad_board as PB
from v6_drop.envs import world as W6
from v6_drop.envs.quad import make_client
from v6_drop.envs.touch_detector import TouchDetector

from .gimbal_camera import PITCH_DEG, GimbalCamera, measure_gimbal
from .platform_v7 import ALL_MODES, TEST_MODES, PAD_SIZE, PAD_TOP_Z, V_MAX, set_contact_friction, textured_platform_v7
from . import s500

# ---- V7 limits (decided 19 Nov) ------------------------------------------------------
HORIZON = 600                      # decisions (60 s) for the S2 teacher study; final from S2
LOST_XY = 40.0                     # m from the pad centre, horizontally
LOST_Z = W6.LOST_Z                 # 12 m above the pad top (unchanged)
GROUND_HALF = 2000.0               # m, half side of the grey ground picture
REST_HEIGHT = s500.REST_HEIGHT     # 0.22 m (V6: 0.152)

# S4g (25 Nov 2026, decided by Yashwanth: "yes gimbal"): the gimbal TILTS with the drone's
# height. Why: on fast pads the pad gets ~15 m ahead from rest; at 60 deg the top of the
# picture is 28 deg below the horizon, so even at 6 m the camera sees only ~11 m ahead and
# the student flies blind. At 45 deg the top edge is 13 deg below the horizon (~26 m ahead
# at 6 m); the S2' study: far from the pad the pad centre was in view 99.7 % of the time at
# 45 deg vs 75.7 % at 60 deg. 45 deg was dropped only for the last metres (the pad slips
# under the camera), so the schedule keeps 60 deg when low.
#   height h = drone body height above the pad TOP minus the standing height (~ skid
#   height when level; onboard: altimeter minus the vehicle's known deck height)
#   pitch = 60 deg for h <= h_lo, 45 deg for h >= h_hi, linear between.
# The START of a flight is still chosen with the BASE pitch (60), so every seed starts in
# exactly the same place as without the schedule (paired comparisons); the first picture
# is then taken at the scheduled pitch. None = fixed pitch (the default, all earlier runs).
#
# R1 (26 Nov 2026, rebuild "rb"): a schedule can also be a list of (height, pitch) POINTS,
# linear between them and flat outside: "k70to45" = 70 deg below 1 m (steeper when low: sees
# under and ahead of the drone with the wide lens), 60 deg at 3 m, 45 deg from 6 m (far reach).
# Chosen by the camera study (camera_study_v7.py) together with the lens.
GIMBAL_SCHEDULES = {"none": None, "h3to6": (3.0, 6.0, 60.0, 45.0),
                    "k70to45": ((1.0, 70.0), (3.0, 60.0), (6.0, 45.0))}
# A5: lens zoom by height (knots (height m, lens deg); linear between, flat outside)
LENS_SCHEDULES = {"none": None, "z120to90": ((3.0, 120.0), (5.0, 90.0))}
# A1: Shin et al.'s start rule (Tables I, II) and flight limit, for the shin_* test modes
SHIN_H_RANGE = (2.0, 8.0)          # m
SHIN_DXY_MAX = 3.0                 # m
SHIN_YAW = np.radians(60.0)        # rad, pad heading vs drone heading
SHIN_V0_MAX = 1.0                  # m/s per axis
SHIN_W0_MAX = np.radians(10.0)     # rad/s per axis
SHIN_HORIZON = 300                 # decisions (30 s)
STARTS = ("ours", "shin")
LENS_START = 90.0                  # deg: starts are always chosen with the old 90 deg lens (R1)
SIZE_START = (512, 320)            # px: ... and the old picture size


def scheduled_pitch(schedule, height):
    """Gimbal pitch [deg below the horizon] for a schedule: (h_lo, h_hi, pitch_lo, pitch_hi)
    or ((h1, p1), (h2, p2), ...)."""
    if isinstance(schedule[0], (tuple, list)):
        hs = [float(k[0]) for k in schedule]
        ps = [float(k[1]) for k in schedule]
        assert all(b > a for a, b in zip(hs, hs[1:])), schedule
        return float(np.interp(height, hs, ps))
    h_lo, h_hi, p_lo, p_hi = schedule
    w = float(np.clip((height - h_lo) / (h_hi - h_lo), 0.0, 1.0))
    return p_lo + w * (p_hi - p_lo)


class WorldV7(W6.World):
    """V6 World with the V7 pad, the S500 drone and the gimbal camera."""

    def __init__(self, renderer="egl", layout=PB.DEFAULT_LAYOUT, seed=0, gains_mode="random",
                 touch="perfect", touch_cfg=None, noise=None,
                 pitch_deg=PITCH_DEG, mode="random", v_max=V_MAX, gimbal_schedule="none",
                 lens_deg=LENS_START, cam_size=SIZE_START, lens_schedule="none"):
        assert touch in W6.TOUCH_MODES, touch
        assert gimbal_schedule in GIMBAL_SCHEDULES, gimbal_schedule
        self.gimbal_schedule = GIMBAL_SCHEDULES[gimbal_schedule]
        self.gimbal_schedule_name = gimbal_schedule
        self.base_pitch = float(pitch_deg)
        if self.gimbal_schedule is not None and not isinstance(self.gimbal_schedule[0], (tuple, list)):
            assert self.gimbal_schedule[2] == self.base_pitch, "schedule must start at the base pitch"
        self.lens_deg = float(lens_deg)
        self.cam_size = (int(cam_size[0]), int(cam_size[1]))
        assert lens_schedule in LENS_SCHEDULES, lens_schedule
        self.lens_schedule = LENS_SCHEDULES[lens_schedule]      # A5
        self.lens_schedule_name = lens_schedule
        if self.lens_schedule is not None:
            assert self.lens_schedule[0][1] == self.lens_deg, "zoom must start at the base lens"
        self.new_lens = (self.lens_deg != LENS_START or self.cam_size != SIZE_START
                         or self.lens_schedule is not None)
        self.new_camera = self.gimbal_schedule is not None or self.new_lens
        assert mode in ALL_MODES, mode
        if renderer == "egl" and W6.World._egl_open > 0:
            raise RuntimeError("an EGL World is already open in this process; "
                               "use one EGL World per process (see v6_drop world.py header)")
        self.layout = layout
        self.renderer = renderer
        self.mode, self.v_max = mode, float(v_max)
        self._seed_streams(seed)
        self.cid = make_client(egl=(renderer == "egl"))
        self._closed = False
        if renderer == "egl":
            W6.World._egl_open += 1
        self._make_ground()
        self.plat = textured_platform_v7(self.cid, layout)
        self.gains = P.sample_gains(self.rng_gains, gains_mode)
        self.quad = s500.S500Quad(self.cid, self.rng_gains, self.gains)
        set_contact_friction(self.cid, self.plat.body, self.quad.body)
        self.cam = GimbalCamera(self.cid, pitch_deg=pitch_deg, renderer=renderer, lens_deg=lens_deg,
                                size=self.cam_size)
        self.plat_half = PAD_SIZE / 2
        self.det = PB.detector()
        self.t = 0
        self.frame_hook = None
        self._off_k = 0
        self.step_hook = None
        self.done = True
        self.touch = touch
        self.detector = TouchDetector(**(touch_cfg or {})) if touch == "sensor" else None
        self._k = 0
        self._tr = None
        self._on_pad = False
        self.noise = noise
        self._pad_stats = None
        self.horizon = HORIZON
        self.start_rule = "ours"
        self._first = None

    # ---- setup ----------------------------------------------------------------------
    def _seed_streams(self, seed):
        """Four streams. The first three are the V6 ones (same children of the seed);
        the fourth drives the pad (start speed and driving plan)."""
        ss = np.random.SeedSequence(seed)
        self.rng_start, self.rng_init, self.rng_gains, self.rng_pad = [
            np.random.default_rng(c) for c in ss.spawn(4)]

    def _make_ground(self):
        col = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=self.cid)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[GROUND_HALF, GROUND_HALF, 0.001],
                                  rgbaColor=[W6.GROUND_GREY] * 3 + [1], physicsClientId=self.cid)
        self.ground = p.createMultiBody(0, col, vis, [0, 0, 0], physicsClientId=self.cid)
        p.resetBasePositionAndOrientation(self.ground, [0, 0, 0], [0, 0, 0, 1],
                                          physicsClientId=self.cid)

    def measure(self, img):
        """Marker reading for the frame just rendered (gimbal: call right after render)."""
        return measure_gimbal(img, self.cam, self.layout, self.det)

    # ---- episode start ----------------------------------------------------------------
    def reset(self, pad_speed=None, spawn=None, mode=None, plan=None, start=None, horizon=None,
              start_cfg=None, rw=None):
        """New episode. pad_speed: force the pad's START speed. mode: pad path for this
        flight ("random", "straight", "wave", "corners", or an A1 test mode "shin_*"; None =
        the World's mode). plan: fixed list of driver pieces (tests). spawn: as V6 (tests only).
        start, horizon (A1): start rule ("ours" / "shin") and flight limit in decisions;
        None = from the mode (shin_* -> "shin", 300; else "ours", HORIZON)."""
        mode = self.mode if mode is None else mode
        test = mode in TEST_MODES
        start = ("shin" if test else "ours") if start is None else start
        assert start in STARTS, start
        self.start_rule = start
        self.horizon = int((SHIN_HORIZON if test else HORIZON) if horizon is None else horizon)
        if start == "shin":
            h_rng, dxy, yaw_n, v0_m, w0_m = (SHIN_H_RANGE, SHIN_DXY_MAX, SHIN_YAW, SHIN_V0_MAX,
                                             SHIN_W0_MAX)
        else:
            h_rng, dxy, yaw_n, v0_m, w0_m = (W6.H_RANGE, W6.DXY_MAX, W6.YAW_NOISE, W6.V0_MAX,
                                             W6.W0_MAX)
        if start_cfg is not None:                          # A5: difficulty level (training)
            h_rng = tuple(float(x) for x in start_cfg.get("h", h_rng))
            assert 1.0 <= h_rng[0] < h_rng[1] <= 8.5, h_rng
            if "yaw_deg" in start_cfg:
                yaw_n = np.radians(float(start_cfg["yaw_deg"]))
                assert 0.0 <= yaw_n <= np.radians(90.0)
        if self.gimbal_schedule is not None:
            self.cam.set_pitch(self.base_pitch)            # starts chosen as without the schedule
        if self.new_lens:
            self.cam.set_lens(LENS_START, SIZE_START)      # R1: ... and with the old lens and size
        self.plat.reset(self.rng_pad, xy=(0.0, 0.0), psi=0.0, v=pad_speed, mode=mode,
                        plan=plan, v_max=self.v_max, rw=rw)
        tries, img, meas = 0, None, None
        if spawn is None:
            while True:
                tries += 1
                if tries > W6.MAX_TRIES:
                    raise RuntimeError("start rejection sampling failed")
                H = self.rng_start.uniform(*h_rng)
                dx, dy = self.rng_start.uniform(-dxy, dxy, 2)
                yaw = self.plat.psi + self.rng_start.uniform(-yaw_n, yaw_n)
                pos = self.plat.pad_center() + np.array([dx, dy, H])
                R = W6.euler_R(0.0, 0.0, yaw)
                if not self.pad_centre_in_view(R, pos):
                    continue
                self.quad.reset_pose(pos.tolist(), yaw=yaw)    # V6 6a: render AT the candidate
                img = self.cam.render(R, pos)
                meas = self.measure(img)
                if meas.ids:
                    break
            v0 = self.rng_init.uniform(-v0_m, v0_m, 3)
            w0 = self.rng_init.uniform(-w0_m, w0_m, 3)
            spawn = dict(pos=pos, yaw=yaw, v=v0, w_body=w0, H=H, dx=dx, dy=dy)
        else:
            spawn = dict(spawn)
            spawn.setdefault("v", np.zeros(3))
            spawn.setdefault("w_body", np.zeros(3))
        self.quad.reset_pose(np.asarray(spawn["pos"], float).tolist(), yaw=spawn["yaw"],
                             v=np.asarray(spawn["v"], float).tolist(),
                             w_body=np.asarray(spawn["w_body"], float).tolist())
        self.quad.ext_force[:] = 0.0
        self.quad.ext_torque[:] = 0.0
        p.performCollisionDetection(physicsClientId=self.cid)
        self._first = None                                 # A1: first contact of this flight
        self.t = 0
        self.done = False
        self._k = 0
        self._on_pad = False
        self._tr = dict(touches=0, first_k=None, impact_max=None)
        self._pad_stats = dict(mode=mode, v_start=float(self.plat.v), v_sum=0.0, n=0,
                               v_max_seen=float(self.plat.v))
        if self.detector is not None:
            self.detector.reset()
        if self.noise is not None:
            self.noise.reset()
        if self.new_lens:
            self.cam.set_lens(self.lens_deg, self.cam_size)   # R1: the flight uses its own lens
        if img is None or self.new_camera:
            img = self.render()                            # (schedule/lens: first picture with them)
            meas = self.measure(img)
        return dict(image=img, spawn=spawn, measurement=meas, tries=tries)

    # ---- gimbal tilt (S4g) -----------------------------------------------------------
    def gimbal_height(self, pos):
        """Height used by the gimbal schedule: body above the pad top minus the standing height."""
        return float(pos[2] - PAD_TOP_Z - REST_HEIGHT)

    def render(self):
        s = self.quad.state()
        if self.gimbal_schedule is not None:
            self.cam.set_pitch(scheduled_pitch(self.gimbal_schedule, self.gimbal_height(s["pos"])))
        if self.lens_schedule is not None:                 # A5: zoom by height
            self.cam.set_lens(self.scheduled_lens(s["pos"]))
        return self.cam.render(s["R"], s["pos"])

    def scheduled_lens(self, pos):
        """A5: lens [deg] for the drone at pos (same height as the gimbal schedule)."""
        hs = [float(k[0]) for k in self.lens_schedule]
        ls = [float(k[1]) for k in self.lens_schedule]
        return float(np.interp(self.gimbal_height(pos), hs, ls))

    # ---- one decision (V6 World.step; only HORIZON (now self.horizon, A1), LOST_XY and the
    #      pad report differ) --
    def step(self, cmd, drop=False):
        assert not self.done, "episode over: call reset()"
        if drop:
            info = self._touchdown_phase(reason="drop")
            return self._finish(info, truncated=False)
        for _ in range(P.SUBSTEPS):
            v_pre = self.quad.state()["v"].copy()
            self.quad.apply_control(cmd)
            p.stepSimulation(physicsClientId=self.cid)
            self.plat.integrate()
            self._k += 1
            ps = self._pad_stats
            ps["v_sum"] += self.plat.v
            ps["n"] += 1
            ps["v_max_seen"] = max(ps["v_max_seen"], float(self.plat.v))
            if self.noise is not None:
                self.noise.advance()
            kind = self._contact_kind()
            if kind == "top" and self.touch == "perfect":
                info = self._touchdown_phase(reason="auto_cut", v_pre=v_pre, already_touching=True)
                return self._finish(info, truncated=False)
            if kind in ("ground", "side"):
                return self._finish(self._flight_end("crash_ground" if kind == "ground"
                                                     else "crash_platform"), truncated=False)
            if self.touch == "sensor":
                if kind == "top":
                    if not self._on_pad:
                        imp = float(max(0.0, -(v_pre[2] - self.plat.velocity()[2])))
                        tr = self._tr
                        tr["touches"] += 1
                        if tr["first_k"] is None:
                            tr["first_k"] = self._k
                        tr["impact_max"] = imp if tr["impact_max"] is None else max(tr["impact_max"], imp)
                        if imp > W6.V_IMPACT_MAX:
                            return self._finish(self._hard_touch(imp), truncated=False)
                    self._on_pad = True
                else:
                    self._on_pad = False
            if self._tilt() > W6.TILT_FLIGHT_MAX:
                return self._finish(self._flight_end("flip"), truncated=False)
            fired = self.touch == "sensor" and self.detector.update(self.own_vz())
            if self.step_hook is not None:
                self.step_hook(self._k)
            if fired:
                info = self._touchdown_phase(reason="touch_detect", v_pre=v_pre,
                                             already_touching=(kind == "top"))
                return self._finish(info, truncated=False)
        self.t += 1
        s = self.true_state()
        rel = s["pos"] - s["pad_center"]
        if np.hypot(rel[0], rel[1]) > LOST_XY or rel[2] > LOST_Z:
            return self._finish(self._flight_end("lost", count_step=False), truncated=False)
        if self.t >= self.horizon:
            return self._finish(self._flight_end("timeout", count_step=False), truncated=True)
        return False, False, dict(outcome=None, t=self.t)

    def _finish(self, info, truncated):
        term, trunc, info = super()._finish(info, truncated)
        info["pad"] = self.pad_report()
        info["first_contact"] = dict(self._first) if self._first else dict(kind=None, t_s=None)
        info["start_rule"] = self.start_rule
        return term, trunc, info

    # ---- A1: first contact (Shin et al.'s success = first contact on the pad top) ------
    def _contact_kind(self):
        kind = super()._contact_kind()
        if kind is not None and self._first is None and not self.done:
            self._first = dict(kind=kind, t_s=round(self._k * P.PHYSICS_DT, 3))
        return kind

    def pad_report(self):
        ps = self._pad_stats
        return dict(mode=ps["mode"], v_start=ps["v_start"],
                    v_mean=ps["v_sum"] / ps["n"] if ps["n"] else ps["v_start"],
                    v_max=ps["v_max_seen"], v_end=float(self.plat.v), phase=self.plat.phase)

    # ---- referee check 5 on a TURNING pad (S2a fix, 20 Nov) ---------------------------
    def pad_point_velocity(self, p):
        """World velocity of the pad surface point under p (pad centre velocity + turn)."""
        r = np.asarray(p, float) - self.plat.pad_center()
        w = float(self.plat.w)
        return self.plat.velocity() + np.array([-w * r[1], w * r[0], 0.0])

    def _touchdown_phase(self, **kw):
        """V6 referee. Check 5 ("still on the pad after 2 s") compared the drone with the pad
        CENTRE's velocity: right for V6 (the pad never turned), wrong for V7. A drone resting
        0.2 m off-centre on a pad turning at 0.5 rad/s moves 0.1 m/s relative to the centre
        and failed (found 20 Nov, S2a). V7 compares with the pad point under the drone."""
        out = super()._touchdown_phase(**kw)
        if out["outcome"] in ("success", "not_still"):
            td = out["touchdown"]
            s = self.true_state()
            td["v_rel_end_centre"] = td["v_rel_end"]
            td["v_rel_end"] = float(np.linalg.norm(s["v"] - self.pad_point_velocity(s["pos"])))
            out["outcome"] = "not_still" if td["v_rel_end"] > W6.V_STILL else "success"
        return out

    # ---- geometry --------------------------------------------------------------------
    def _lowest_z(self):
        """Height of the S500's lowest point (skids, plate, arm tips), from its geometry."""
        s = self.quad.state()
        return s500.lowest_z(s["R"], s["pos"])

    # ---- true state (simulator only: checks, reward terms, critic, teacher) ------------
    def true_state(self):
        s = super().true_state()
        s.update(pad_a=self.plat.acceleration(), pad_w=float(self.plat.w),
                 pad_psi=float(self.plat.psi), pad_speed=float(self.plat.v),
                 pad_phase=self.plat.phase)
        return s
