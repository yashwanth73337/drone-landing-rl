"""V8 env: LandingEnvV7 (unchanged) + the jerk setting of the PadKF (7 Dec 2026, his "2 yes")
+ the V8-5 PPO reward and the critic's clock (8 Dec 2026, his "rewards seem good")
+ the V8-5b margin bonus and the critic's extra numbers (8 Dec 2026, his "yes" to fix 1 to 4).

LandingEnvV8(kf_q_jerk=None, reward_v8=False, priv_time=False, margin_bonus=False, priv_more=False,
             **v7_keywords): everything is LandingEnvV7; only:
  kf_q_jerk   the filter is built with q_jerk = kf_q_jerk (m/s^3) instead of the module default
              (2.0). Needs kf=True. Replaced in __init__, before the first reset.
  reward_v8   (PPO only; default off = the V7 reward exactly). Three END MARKS change:
                timeout          V7: 0 and the flight "goes on" (truncated, PPO bootstraps)
                                 V8: TIMEOUT_MARK = -5 and a REAL END (terminated, no bootstrap)
                hard landing     V7: -8 - 2 (impact - 1), lowest -10
                                 V8: -8 - 2 (impact - 1), no lowest value
                crash on the ground / into the pad side
                                 V7: -10
                                 V8: -10 - 2 x max(crash speed - 2, 0)
              crash speed = the drone's speed relative to what it hit (ground: its own speed; pad
              side: relative to the pad point it hit), taken just BEFORE the contact (the last
              physics sub-step before it, recorded by a sub-step hook). Why: without a lowest
              value for hard landings, a crash must lose as much at the same speed, or swerving
              into the ground (-10) would beat landing hard (-14 at 4 m/s).
              Unchanged: safe (+10, centre, soft, air-drop bonus), unsafe landing -8, flip -10,
              lost -10, time cost, blind mark, progress, shield block cost.
              The outcome and the referee are NOT changed (a timeout is still "timeout").
  priv_time   (PPO only; default off) the critic's private numbers get one more: the share of
              the flight time left, (horizon - t) / horizon (1 at the start, 0 at the limit).
              Why: with reward_v8 a timeout is a real end with -5; the critic must see the clock
              to predict it (60 s on our paths, 30 s on Shin's). The flying student never sees it.
  margin_bonus (V8-5b, needs reward_v8; default off) a SAFE landing gets up to +4 more, from the
              LANDING MOMENT: the first touch of the pad top with motors on (the physics sub-step
              the referee marks as first touch), or, for a drop from the air without a touch
              before, the state when the drop was accepted (the start of that decision):
                + 2 x max(0, 1 - tilt / 16 deg)          (tilt = angle from upright)
                + 2 x max(0, 1 - v_rel_xy / 1.0 m/s)     (horizontal speed relative to the pad
                                                          point under the drone)
              Why (failure study 8 Dec): shin_rw tip-overs touched at 16 deg and 0.74 m/s, safe
              landings at 11 deg and 0.46 m/s; without it a near-miss scores like a clean one.
  priv_more   (V8-5b, PPO only; default off) the critic's private numbers get 5 more: drone roll
              and pitch [rad], pad acceleration along its travel and sideways (v x turn rate)
              [m/s^2, divided by 5], pad turn rate [rad/s]. Order: V7's 8, then time left (if
              priv_time), then these 5. Why: tilt and pad braking/turning decide a tip-over; the
              critic must see them to judge a touchdown. The flying student never sees them.
"""
import numpy as np
import pybullet as p
from gymnasium import spaces

from v7.envs import pad_kf_v7 as KF
from v7.envs import reward_v7 as RW7
from v7.envs.landing_env_v7 import LandingEnvV7

TIMEOUT_MARK = -5.0
HARD_BASE = RW7.HARD_BASE              # -8 (step R)
HARD_SLOPE = RW7.HARD_SLOPE            # 2 per m/s above 1.0 m/s
V_IMPACT_MAX = 1.0
CRASH_MARK = -10.0
CRASH_FREE = 2.0                       # m/s: crashes up to this speed keep -10
CRASH_SLOPE = 2.0                      # per m/s above CRASH_FREE (= the hard-landing slope)
CRASHES = ("crash_ground", "crash_platform")
MARGIN_TILT_W, MARGIN_TILT_DEG = 2.0, 16.0
MARGIN_V_W, MARGIN_V = 2.0, 1.0
PRIV_MORE = 5
ACC_SCALE = 5.0


def end_mark_v8(outcome, touchdown, crash_speed=None, air_drop_only=True):
    """The V8-5 end mark of a finished flight (without the margin bonus)."""
    if outcome == "timeout":
        return TIMEOUT_MARK
    if outcome == "hard_landing":
        return HARD_BASE - HARD_SLOPE * (float(touchdown["impact"]) - V_IMPACT_MAX)
    if outcome in CRASHES:
        v = 0.0 if crash_speed is None else float(crash_speed)
        return CRASH_MARK - CRASH_SLOPE * max(v - CRASH_FREE, 0.0)
    return RW7.end_mark(outcome, touchdown, air_drop_only)


def margin(tilt_deg, v_rel_xy):
    """V8-5b margin bonus (0 to +4) of a safe landing."""
    return (MARGIN_TILT_W * max(0.0, 1.0 - float(tilt_deg) / MARGIN_TILT_DEG)
            + MARGIN_V_W * max(0.0, 1.0 - float(v_rel_xy) / MARGIN_V))


class LandingEnvV8(LandingEnvV7):
    def __init__(self, kf_q_jerk=None, reward_v8=False, priv_time=False, margin_bonus=False,
                 priv_more=False, **kw):
        assert kf_q_jerk is None or kw.get("kf"), "kf_q_jerk needs kf=True"
        assert not margin_bonus or reward_v8, "margin_bonus needs reward_v8"
        self.priv_time = bool(priv_time)
        self.priv_more = bool(priv_more)
        super().__init__(**kw)
        self.kf_q_jerk = None if kf_q_jerk is None else float(kf_q_jerk)
        if self.kf_q_jerk is not None:
            assert self.kf is not None and self.kf_out is None
            self.kf = KF.PadKF(q_jerk=self.kf_q_jerk)
        self.reward_v8 = bool(reward_v8)
        self.margin_bonus = bool(margin_bonus)
        if self.reward_v8:
            assert self.world.step_hook is None
            self.world.step_hook = self._record_v
        n_extra = int(self.priv_time) + PRIV_MORE * int(self.priv_more)
        if n_extra:
            n = self.observation_space["priv"].shape[0] + n_extra
            self.observation_space.spaces["priv"] = spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self._v_last = np.zeros(3)
        self._touch_state = None
        self._pre_state = None

    # ---- true kinematics (for the reward and the critic only) ----------------------------
    def _drone_v(self):
        v, _ = p.getBaseVelocity(self.world.quad.body, physicsClientId=self.world.cid)
        return np.array(v, float)

    def landing_state(self):
        """(tilt [deg], horizontal speed relative to the pad point under the drone [m/s]) now."""
        s = self.world.true_state()
        tilt = float(np.degrees(np.arccos(np.clip(s["R"][2, 2], -1.0, 1.0))))
        vrel = s["v"] - self.world.pad_point_velocity(s["pos"])
        return tilt, float(np.hypot(vrel[0], vrel[1]))

    def _record_v(self, k):
        """Sub-step hook: the drone's velocity after each sub-step that did not end the flight
        (so after a crash it holds the velocity just before the contact), and the landing
        state at the referee's first touch of the pad top."""
        self._v_last = self._drone_v()
        if self.margin_bonus and self._touch_state is None:
            tr = self.world._tr
            if tr is not None and tr["first_k"] == k:
                self._touch_state = self.landing_state()

    def crash_speed(self, outcome):
        v = self._v_last
        if outcome == "crash_platform":
            v = v - self.world.pad_point_velocity(self.world.true_state()["pos"])
        return float(np.linalg.norm(v))

    # ---- critic's private numbers ---------------------------------------------------------
    def time_left(self):
        h = float(self.world.horizon)
        return max(h - float(self.world.t), 0.0) / h

    def priv_extra(self):
        """roll, pitch [rad], pad acc along / sideways [m/s^2 / 5], pad turn rate [rad/s]."""
        R = self.world.true_state()["R"]
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        pitch = float(-np.arcsin(np.clip(R[2, 0], -1.0, 1.0)))
        pl = self.world.plat
        return np.array([roll, pitch, float(pl.a) / ACC_SCALE, float(pl.v * pl.w) / ACC_SCALE, float(pl.w)],
                        np.float32)

    def _obs(self, img):
        out = super()._obs(img)
        extra = []
        if self.priv_time:
            extra.append(np.array([self.time_left()], np.float32))
        if self.priv_more:
            extra.append(self.priv_extra())
        if extra:
            out["priv"] = np.concatenate([out["priv"]] + extra).astype(np.float32)
        return out

    # ---- gym API ------------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._v_last = self._drone_v()
        self._touch_state = None
        return obs, info

    def step(self, action):
        if self.margin_bonus:
            self._pre_state = self.landing_state()        # used if a drop from the air lands
        obs, reward, term, trunc, info = super().step(action)
        outcome = info.get("outcome")
        if self.reward_v8 and outcome is not None and info.get("reward_terms") is not None:
            terms = info["reward_terms"]
            td = info.get("touchdown")
            cs = self.crash_speed(outcome) if outcome in CRASHES else None
            new = end_mark_v8(outcome, td, cs, self.reward_fn.air_drop_only)
            if self.margin_bonus and outcome == "success":
                st = self._touch_state if (td or {}).get("touched_before_cut") else None
                st = st if st is not None else self._pre_state
                m = margin(*st)
                new += m
                info["landing_state"] = dict(tilt=round(st[0], 2), v_rel_xy=round(st[1], 3), margin=round(m, 3))
            reward += new - terms["end"]
            terms["end_v7"], terms["end"] = terms["end"], new
            if cs is not None:
                info["crash_speed"] = round(cs, 3)
            if outcome == "timeout":
                term, trunc = True, False          # a real end: no bootstrap
        return obs, reward, term, trunc, info
