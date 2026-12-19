"""V8 teacher (V8-0, 6 to 7 Dec 2026): TeacherV7View + changes for the rbz zoom camera, turning
pads and pads that keep changing speed. Built and tested in the sandbox (headless, seeds 37000+,
fresh check 38000+); see v8/NOTES_V8.md, entries of 6 Dec.

Changes against the V7 view teacher (each one a switch; all off = the V7 view teacher with the rbz
low-height lens, used as the paired baseline "v8old"):

  view_map    while far, climb to the lowest gimbal height that reads the marker >= 90 % of the
              time with the zoom camera (S2 reading map, MAP_D / MAP_H), cap h_max = 6 m
  roll_max    the drop also needs |roll| < 6 deg (oracle test: sideways lean 6 to 8 deg 19/24 safe)
  floor_amin  lean floor: while the lean is >= 8 deg and the pad acceleration is >= 1.8 m/s^2
              (hard turns, braking), keep the lowest point >= 6 cm (no accidental skid touches)
  level_amax  level-off: on gentle turns (pad acceleration < 1.8 m/s^2), when everything but the
              lean is ready, scale the wanted acceleration by 0.3 for up to 5 decisions so the lean
              falls below the drop limit (Shin's circle 0 -> 50/50)
  acc         acceleration-level command: a_want = a_pad(t + lead) + kv (v_ref - v),
              speed command = v + c a_want. The inner loop is a = K_vel (v_sp - v) (K_vel 2.7 to
              3.3); c = 0.39 = 0.1 / (1 - exp(-3 x 0.1)) inverts it for one 0.1 s decision.
              lead 0.2 s (attitude lag), kv 4. The pad acceleration is smoothed 0.1 s (acc_tau).
  timed       timed descent on pads that change speed HARD (|along-road acceleration| reached
              a_hard = 2.5 m/s^2 within the last 3 s; our paths never exceed 2.0): hover 10 cm
              while the speed change grows, come down fast (0.3 m/s) while it fades, drop only
              with lean < 4 deg; the 0.25 m "wait" is skipped then.

pad_source: where the teacher takes the pad's speed and acceleration from
  "true"    simulator truth (the teacher for demonstrations)
  "kf_acc"  acceleration from the drone's own PadKF estimate (env.kf_out), speed true
  "kf"      acceleration AND speed from PadKF (copying test: what the student can know)
  The pad POSITION is always true. The kf sources need a setup with the filter (rbzk).
"""
import numpy as np

from v6_drop.envs import lmf2_params as P
from v6_drop.envs.lee_controller import yaw_rotation
from v6_drop.experts import drop_gates as G
from v6_drop.experts.teacher import (E_DESC0, E_DESC_K, GO_AROUND_H, H_DROP, H_MIN, I_MAX, I_ZONE,
                                     K_BACK, K_I, K_XY, K_YAW, K_Z, PAD_V_TAU, T_BRAKE, V_REL_MAX,
                                     VZ_DOWN, VZ_LIFT, VZ_SLOW0, VZ_UP, wrap)
from v7.envs.platform_v7 import PAD_TOP_Z
from v7.envs.s500 import lowest_z
from v7.experts.teacher_v7 import H_ABORT, H_WAIT, V_ABORT, VZ_ABORT
from v7.experts.teacher_view_v7 import D_RAMP, TeacherV7View

# S2 reading map (rbz zoom camera z60): lowest gimbal height [m] with >= 90 % confident readings,
# by horizontal distance to the pad [m]; beyond 10 m no height reaches 90 % (cap h_max)
MAP_D = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
MAP_H = (1.0, 1.0, 1.5, 3.5, 4.5, 5.0, 5.0, 6.0)
TILT_SAFE = np.radians(8.0)      # lean above which the floor applies (same as the safe30m gate)
JERK_MAX = 20.0                  # m/s^3, clip of the pad acceleration's rate of change
PAD_SOURCES = ("true", "kf_acc", "kf")

V8_DEFAULTS = dict(view_map=True, h_max=6.0, roll_max=6.0,
                   floor_amin=1.8, floor_h=0.06,
                   level_amax=1.8, level_k=0.3, level_n=5, level_cool=10,
                   acc=(0.39, 0.2, 4.0), acc_tau=0.1,
                   timed=(0.10, 0.3, 4.0, 3.0), a_hard=2.5)
V7_COMPAT = dict(view_map=False, h_max=4.0, roll_max=None, floor_amin=None, level_amax=None,
                 acc=None, timed=None, a_hard=None)


class TeacherV8(TeacherV7View):
    def __init__(self, pad_source="true", view_map=True, h_max=6.0, roll_max=6.0,
                 floor_amin=1.8, floor_h=0.06,
                 level_amax=1.8, level_k=0.3, level_n=5, level_cool=10,
                 acc=(0.39, 0.2, 4.0), acc_tau=0.1,
                 timed=(0.10, 0.3, 4.0, 3.0), a_hard=2.5, **kw):
        super().__init__(pitch_deg=60.0, lens_deg=120.0, schedule=None, h_max=h_max, **kw)
        assert pad_source in PAD_SOURCES, pad_source
        assert (timed is None) == (a_hard is None), "timed descent and a_hard go together"
        self.pad_source = pad_source
        self.view_map = bool(view_map)
        self.roll_max = None if roll_max is None else np.radians(roll_max)
        self.floor_amin, self.floor_h = floor_amin, float(floor_h)
        self.level_amax, self.level_k, self.level_n, self.level_cool = level_amax, level_k, level_n, level_cool
        self.acc, self.acc_tau = acc, float(acc_tau)
        self.timed, self.a_hard = timed, a_hard

    @classmethod
    def v7_compat(cls, **kw):
        """All switches off: the V7 view teacher with the rbz low-height lens (paired baseline)."""
        return cls(**dict(V7_COMPAT, **kw))

    def reset(self):
        super().reset()
        self.lv = 0                  # decisions spent levelling in the current try
        self.cool = 0                # decisions left before the next try
        self.prev_pad_a = None       # smoothed pad acceleration of the last decision (for its rate)
        self.a_ff_f = None           # smoothed pad acceleration (feed-forward)
        self.prev_a_along = None
        self.t_hard = 1e9            # s since |a_along| was last >= a_hard

    # ---- pad speed / acceleration -----------------------------------------------------
    def pad_obs(self, env, s):
        """Pad velocity and acceleration (world, 3) from the chosen source."""
        v_pad, a_pad = np.array(s["pad_v"], float), np.array(s["pad_a"], float)
        if self.pad_source == "true":
            return v_pad, a_pad
        assert getattr(env, "kf", None) is not None, "pad_source kf needs a setup with the filter (rbzk)"
        out = env.kf_out
        if out is None or out["rel_pos_body"] is None:     # no reading yet: nothing known
            a_kf, v_kf = np.zeros(3), np.array(s["v"], float)
        else:
            R = s["R"]
            a_kf = R @ np.asarray(out["pad_acc_body"], float)
            v_kf = np.array(s["v"], float) + R @ np.asarray(out["rel_vel_body"], float)
        a_kf[2] = 0.0
        if self.pad_source == "kf_acc":
            return v_pad, a_kf
        v_kf[2] = v_pad[2]
        return v_kf, a_kf

    def pad_velocity_pred(self, s):
        """With the acceleration command the lead is in the acceleration term (no V7 lead)."""
        if self.acc is None and self.pad_source == "true":
            return super().pad_velocity_pred(s)
        if self.acc is None:
            raise ValueError("the kf pad sources are for the acceleration command (acc)")
        self.pad_v_est, self.pad_a_est = self._v_obs.copy(), self._a_obs.copy()
        return self.pad_v_est.copy()

    def h_needed(self, d):
        if not self.view_map:
            return super().h_needed(d)
        w = float(np.clip((d - self.d_view) / D_RAMP, 0.0, 1.0))
        return w * min(self.h_max, float(np.interp(d, MAP_D, MAP_H)))

    # ---- one decision -------------------------------------------------------------------
    def act(self, env):
        world = env.world
        scale = env.act_scale
        s = world.true_state()
        self._v_obs, self._a_obs = self.pad_obs(env, s)
        pos, v, R = s["pos"], s["v"], s["R"]
        v_pad = self.pad_velocity_pred(s)
        rel = s["pad_center"] - pos
        d = float(np.hypot(rel[0], rel[1]))
        hf = float(lowest_z(R, pos) - PAD_TOP_Z)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        tilt = float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
        roll = float(np.arctan2(R[2, 1], R[2, 2]))

        # -- horizontal reference (TeacherV7.act) --
        u = np.array([np.cos(s["pad_psi"]), np.sin(s["pad_psi"])])
        target = s["pad_center"][:2] - u * K_BACK * max(hf, 0.0)
        err = target - pos[:2]
        e = float(np.linalg.norm(err))
        pull = K_XY * err
        n = np.linalg.norm(pull)
        if n > V_REL_MAX:
            pull *= V_REL_MAX / n
        if hf < I_ZONE and e < I_ZONE:
            self.i_xy = self.i_xy + err * P.POLICY_DT
            n_i = np.linalg.norm(K_I * self.i_xy)
            if n_i > I_MAX:
                self.i_xy *= I_MAX / n_i
        v_xy = v_pad[:2] + pull + K_I * self.i_xy
        n = np.linalg.norm(v_xy)
        if n > scale[0]:
            v_xy *= scale[0] / n

        # -- vertical (TeacherV7.act) --
        if e < E_DESC0 + E_DESC_K * hf:
            vz = K_Z * (H_DROP - hf)
            phase = "hover" if hf < 0.15 else ("glide" if d < 2.0 else "follow")
        elif hf < GO_AROUND_H:
            vz, phase = K_Z * (GO_AROUND_H - hf) + 0.2, "go-around"
        else:
            vz, phase = 0.0, "follow"
        vz_down = min(VZ_DOWN, max(VZ_SLOW0, (hf - H_DROP) / T_BRAKE))
        vz = float(np.clip(vz, -vz_down, VZ_UP))
        if hf < H_MIN:
            vz = max(vz, VZ_LIFT)
        a_along = float(self.pad_a_est[:2] @ u)
        settled = self.a_calm is None or abs(a_along) < self.a_calm
        vrel = v - s["pad_v"]                          # TRUE relative speed (teacher's checks)
        vrel_xy = float(np.hypot(vrel[0], vrel[1]))
        hard_recent = self.timed is not None and self.t_hard < self.timed[3]
        if not settled and hf < H_WAIT + 0.05 and not hard_recent:
            vz = float(np.clip(K_Z * (H_WAIT - hf), -vz_down, VZ_UP))
            phase = "wait"

        # -- timed descent on hard speed changes --
        timed_on = False
        if self.timed is not None:
            h_hold, vz_fast, _, mem = self.timed
            j_al = 0.0 if self.prev_a_along is None else (a_along - self.prev_a_along) / P.POLICY_DT
            self.prev_a_along = a_along
            self.t_hard = 0.0 if abs(a_along) >= self.a_hard else self.t_hard + P.POLICY_DT
            if self.t_hard < mem and e < E_DESC0 + E_DESC_K * hf and hf < h_hold + 0.15:
                timed_on = True
                growing = abs(a_along) >= 0.8 and a_along * j_al > 0.0
                h_t = h_hold if growing else H_DROP
                vz = float(np.clip(4.0 * (h_t - hf), -vz_fast, VZ_UP))
                if hf < H_MIN:
                    vz = max(vz, VZ_LIFT)
                phase = "hold" if growing else "timed"

        # -- lean floor on hard turns / braking --
        if self.floor_amin is not None and tilt >= TILT_SAFE and hf < self.floor_h + 0.05 \
                and float(np.hypot(*self.pad_a_est[:2])) >= self.floor_amin:
            vz = max(vz, float(np.clip(K_Z * (self.floor_h - hf), 0.0, VZ_UP)))
        if hf < H_ABORT and vrel_xy > V_ABORT:
            vz, phase = VZ_ABORT, "abort"

        # -- drop check pieces --
        gate_ok = bool(G.ok(self.gate_cfg, d=d, hf=hf, vxy=vrel_xy, vz=vrel[2], tilt=tilt))
        roll_ok = self.roll_max is None or abs(roll) < self.roll_max

        # -- level-off on gentle turns --
        levelling = False
        if self.level_amax is not None:
            g_nolean = dict(self.gate_cfg)
            g_nolean["tilt"] = np.radians(89.0)
            gentle = float(np.hypot(*self.pad_a_est[:2])) < self.level_amax
            ready = gentle and settled and phase != "abort" and bool(
                G.ok(g_nolean, d=d, hf=hf, vxy=vrel_xy, vz=vrel[2], tilt=tilt))
            if self.cool > 0:
                self.cool -= 1
                self.lv = 0
            elif ready and not (gate_ok and roll_ok) and self.lv < self.level_n:
                self.lv += 1
                levelling = True
                if self.acc is None:
                    v_xy = v[:2] + self.level_k * (v_xy - v[:2])
                phase = "level"
            elif self.lv >= self.level_n or not ready:
                if self.lv >= self.level_n:
                    self.cool = self.level_cool
                self.lv = 0

        # -- acceleration-level command --
        if self.acc is not None:
            c, lead, kv = self.acc
            a_raw = np.array(self._a_obs[:2], float)
            k_f = P.POLICY_DT / (self.acc_tau + P.POLICY_DT)
            self.a_ff_f = a_raw.copy() if self.a_ff_f is None else self.a_ff_f + k_f * (a_raw - self.a_ff_f)
            a_pad = self.a_ff_f
            jerk = np.zeros(2) if self.prev_pad_a is None else (a_pad - self.prev_pad_a) / P.POLICY_DT
            n_j = np.linalg.norm(jerk)
            if n_j > JERK_MAX:
                jerk *= JERK_MAX / n_j
            self.prev_pad_a = a_pad
            a_want = a_pad + lead * jerk + kv * (v_xy - v[:2])
            if levelling:
                a_want = self.level_k * a_want
            v_xy = v[:2] + c * a_want
            n = np.linalg.norm(v_xy)
            if n > scale[0]:
                v_xy *= scale[0] / n

        yaw_rate = float(np.clip(K_YAW * wrap(s["pad_psi"] - yaw), -scale[3], scale[3]))
        cmd = yaw_rotation(yaw).T @ np.array([v_xy[0], v_xy[1], vz])
        move = np.clip(np.array([*cmd, yaw_rate]) / scale, -1.0, 1.0)

        tilt_ok = not timed_on or tilt < np.radians(self.timed[2])
        ok = settled and gate_ok and roll_ok and tilt_ok
        self.gate = self.gate + 1 if ok else 0
        drop = int(self.gate >= self.gate_cfg["hold"])
        if drop:
            phase = "drop"
        self.phase = phase

        # -- view keeping (TeacherV7View.act) --
        move = move.astype(np.float32).astype(np.float64)
        view = ""
        if self.climb:
            need = self.h_needed(d)
            h_cmp = world.gimbal_height(pos) if self.view_map else hf
            if need > h_cmp:
                vz_up = float(np.clip(K_Z * (need - h_cmp), 0.0, scale[2]))
                if vz_up / scale[2] > move[2]:
                    move[2] = vz_up / scale[2]
                    view = "climb"
        if self.yaw_bearing and d > self.d_yaw0:
            w = float(np.clip((d - self.d_yaw0) / (self.d_yaw1 - self.d_yaw0), 0.0, 1.0))
            bearing = float(np.arctan2(rel[1], rel[0]))
            tgt = s["pad_psi"] + w * wrap(bearing - s["pad_psi"])
            yaw_rate = float(np.clip(K_YAW * wrap(tgt - yaw), -scale[3], scale[3]))
            move[3] = yaw_rate / scale[3]
        move = np.clip(move, -1.0, 1.0)
        return ({"move": move.astype(np.float32), "drop": drop},
                dict(phase=phase, d=d, hf=hf, e=e, gate=self.gate, view=view, h_need=self.h_needed(d)))
