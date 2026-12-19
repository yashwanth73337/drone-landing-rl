"""V8 baseline: a classical PID controller for the landing (10 Dec 2026, his "okay"; the
supervisor's request of 19 Nov: "a PID controller case for comparison, to show in the paper").

No learning. Same simulator, same flights, same onboard safety rules (drop shield, touch
detector, blind-climb rule: they are part of the drone / env), same referee as the student.

Two versions (same code, same numbers; only the pad estimate differs):
  pid_cam   the pad estimate comes from the camera filter (PadKF, env.kf_out: pad centre and
            velocity relative to the drone, from the drone's own marker readings) and the
            drone's own attitude and velocity (env.own()). The SAME senses as the student:
            the fair baseline.
  pid_true  the pad estimate is the simulator's true relative position and velocity: an upper
            bound for this controller (not a fair rival).

The law (world frame, horizontal; e = pad centre - drone, u = pad velocity estimate, v = own velocity):
    v_cmd = u + KP e + KI integral(e) + KD (u - v)        (feedforward + P + I + D)
    |KI integral(e)| <= I_MAX; the integral is kept only while the estimate is fresh
  vertical (hf = feet height above the pad top from the same estimate):
    lined up = |e| < E_ALIGN and |u - v| < V_ALIGN:  descend at VD
    otherwise: go to H_HOLD above the pad (vz = KZ (H_HOLD - hf), within +-1 m/s)
    estimate older than T_STALE: climb at VZ_STALE (to see the pad again)
  drop: press drop when lined up and hf < H_DROP (the shield still decides)
  yaw:  face the pad's travel direction (from u) when the pad moves faster than 0.5 m/s
  no estimate yet: keep the present velocity, no climb, no turn.
Kind names: pid_cam / pid_true, optionally _kp<value> and _vd<value> (e.g. pid_cam_kp1_vd0.3).
KP and VD are tuned on our dev flights only (v8/scripts/tune_pid_v8.py; rule fixed 10 Dec before
tuning: grid KP {0.5, 1, 2} x VD {0.3, 0.6}, 25 flights per path of ours, seeds 30000+, best
strict count, ties -> lower KP, then lower VD). KI, KD and the rest are fixed below.
"""
import re

import numpy as np

from v6_drop.envs.lee_controller import yaw_rotation
from v6_drop.envs.reward import geometry_from_body
from v6_drop.experts.teacher import wrap
from v7.envs.landing_env_v7 import VXY_MAX, VZ_MAX, YAW_RATE_MAX
from v7.envs.world_v7 import REST_HEIGHT

ACT_SCALE = np.array([VXY_MAX, VXY_MAX, VZ_MAX, YAW_RATE_MAX])
DT = 0.1
KP_DEFAULT, VD_DEFAULT = 1.0, 0.3
KI = 0.1            # 1/s^2
I_MAX = 1.0         # m/s, largest integral push
KD = 0.3            # on the relative velocity u - v
E_ALIGN = 0.3       # m
V_ALIGN = 0.5       # m/s
H_HOLD = 1.0        # m, feet above the pad top while not lined up
KZ = 1.0            # 1/s
H_DROP = 0.05       # m
T_STALE = 1.0       # s without a camera reading
VZ_STALE = 0.5      # m/s
K_YAW = 1.5         # 1/s (the V6 teacher's turn gain)
V_TURN = 0.5        # m/s
SOURCES = ("cam", "true")
_NAME = re.compile(r"^pid_(cam|true)(?:_kp([0-9.]+))?(?:_vd([0-9.]+))?$")


def is_pid(kind):
    return isinstance(kind, str) and _NAME.match(kind) is not None


def parse(kind):
    m = _NAME.match(kind)
    if m is None:
        raise ValueError(f"not a PID name: {kind!r} (pid_cam / pid_true [_kp<v>] [_vd<v>])")
    src, kp, vd = m.groups()
    return src, float(kp) if kp else KP_DEFAULT, float(vd) if vd else VD_DEFAULT


class PIDV8:
    def __init__(self, source="cam", kp=KP_DEFAULT, vd=VD_DEFAULT):
        assert source in SOURCES, source
        assert kp > 0 and 0 < vd <= VZ_MAX, (kp, vd)
        self.source, self.kp, self.vd = source, float(kp), float(vd)
        self.reset()

    @classmethod
    def from_name(cls, kind):
        return cls(*parse(kind))

    def reset(self):
        self.i_xy = np.zeros(2)

    def estimate(self, env):
        """(e_world, u_world, hf, age_s) or None. e = pad centre - drone (world), u = pad
        velocity (world), hf = feet above the pad top."""
        R, v = env.own()
        if self.source == "true":
            s = env.world.true_state()
            Rt = s["R"]
            rel_p, rel_v, age = np.asarray(s["rel_pos_body"]), np.asarray(s["rel_vel_body"]), 0.0
            e = Rt @ rel_p
            u = s["v"] + Rt @ rel_v
            _, h = geometry_from_body(rel_p, Rt)
        else:
            out = env.kf_out
            if out is None or out["rel_pos_body"] is None:
                return None
            rel_p, rel_v, age = np.asarray(out["rel_pos_body"]), np.asarray(out["rel_vel_body"]), out["age_s"]
            e = R @ rel_p
            u = np.asarray(v, float) + R @ rel_v
            _, h = geometry_from_body(rel_p, R)
        return e, u, float(h - REST_HEIGHT), float(age)

    def act(self, env):
        R, v = env.own()
        v = np.asarray(v, float)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        est = self.estimate(env)
        drop, yaw_rate = 0, 0.0
        if est is None:                                   # nothing seen yet: keep going
            v_xy, vz, phase = v[:2].copy(), 0.0, "wait"
        else:
            e3, u, hf, age = est
            e = e3[:2]
            fresh = age <= T_STALE
            if fresh:
                self.i_xy = self.i_xy + e * DT
                n_i = np.linalg.norm(KI * self.i_xy)
                if n_i > I_MAX:
                    self.i_xy *= I_MAX / n_i
            v_xy = u[:2] + self.kp * e + KI * self.i_xy + KD * (u[:2] - v[:2])
            lined = float(np.linalg.norm(e)) < E_ALIGN and float(np.linalg.norm(u[:2] - v[:2])) < V_ALIGN
            if not fresh:
                vz, phase = VZ_STALE, "search"
            elif lined:
                vz, phase = -self.vd, "descend"
                drop = int(hf < H_DROP)
            else:
                vz, phase = KZ * (H_HOLD - hf), "follow"
            sp = float(np.linalg.norm(u[:2]))
            if sp > V_TURN:
                yaw_rate = K_YAW * wrap(float(np.arctan2(u[1], u[0])) - yaw)
        vz = float(np.clip(vz, -VZ_MAX, VZ_MAX))
        yaw_rate = float(np.clip(yaw_rate, -YAW_RATE_MAX, YAW_RATE_MAX))
        cmd = yaw_rotation(yaw).T @ np.array([v_xy[0], v_xy[1], vz])
        move = np.clip(np.array([*cmd, yaw_rate]) / ACT_SCALE, -1.0, 1.0).astype(np.float32)
        return {"move": move, "drop": drop}, dict(phase=phase)
