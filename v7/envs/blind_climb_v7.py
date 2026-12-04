"""v7 F1: the BLIND-CLIMB rule (25 Nov 2026, decided by Yashwanth: "yes").

Why (failure study of T2, study_failures_v7.py, 25 Nov, 400 dev flights, 400/400 reproduced):
  * no safe landing came after 0.5 s or more without a confident camera reading;
    15 of the 47 landing accidents did (13 of them 1 s or more);
  * 35 of the 56 lost flights lost the pad within 1.5 m and below 0.5 m (34: the pad went
    behind or under the camera, 24 when the pad braked for a corner); then the drone stayed
    low and blind, slower than the pad, and never found it again. At 0.1 m skid height the
    camera sees only about 0.5 m ahead; at 3 to 6 m it sees 5 to 11 m ahead.

The rule (like the drop shield: OUTSIDE the network, onboard data only):
  WHEN   no confident camera reading for BLIND_S (0.5 s = 5 decisions) or more, and the skid
         height at the last confident reading was below LOW_M (1 m)
  WHAT   vertical command = +CLIMB_VZ (1 m/s, the top climb speed) and no drop; the
         student's other commands (vx, vy, yaw rate) are kept
  UNTIL  a confident reading comes back, or the estimated skid height reaches TOP_M (3 m,
         where the gimbal starts to tilt up)
  height while blind = last confident camera value + the drone's own vertical speed x time
         (the touch detector's idea, here per decision of 0.1 s)

Onboard data used: the camera measurement of the frame the policy sees (env.last_meas), the
feet height it gives with the drone's own orientation (env.cam_feet), and the drone's own
vertical speed (env.own()). Never the simulator's true state.

Use (one rule object per flight loop):
    rule = BlindClimb(); rule.reset()            # at every env.reset
    act = rule(env, act)                          # before every env.step
    rule.report()                                 # dict for the flight record
"""
import numpy as np

DT = 0.1                 # s, one decision
BLIND_S = 0.5            # s without a confident reading before the rule acts
LOW_M = 1.0              # m, skid height at the last confident reading must be below this
CLIMB_VZ = 1.0           # m/s, climb speed (= the vz command limit)
TOP_M = 3.0              # m, stop climbing at this estimated skid height


class BlindClimb:
    def __init__(self, blind_s=BLIND_S, low_m=LOW_M, climb_vz=CLIMB_VZ, top_m=TOP_M):
        self.blind_n = int(round(blind_s / DT))
        self.low_m, self.climb_vz, self.top_m = float(low_m), float(climb_vz), float(top_m)
        assert self.blind_n >= 1 and self.climb_vz > 0 and self.top_m > self.low_m
        self.reset()

    def reset(self):
        self.age = 0             # decisions since the last confident reading
        self.cam_feet = None     # skid height at the last confident reading
        self.feet_est = None     # estimated skid height now
        self.active = False
        self.n_on = 0            # times the rule switched on in this flight
        self.n_steps = 0         # decisions it changed
        self.n_drop_blocked = 0  # drop presses it removed

    @staticmethod
    def seen(m):
        return bool(m is not None and m.ok and m.confident)

    def observe(self, env):
        """Update the age and the height estimate from the frame the policy sees now."""
        m = env.last_meas
        if self.seen(m):
            self.age = 0
            self.cam_feet = env.cam_feet(m)
            self.feet_est = self.cam_feet
            self.active = False
            return
        self.age += 1
        if self.feet_est is not None:
            self.feet_est += float(env.own()[1][2]) * DT

    def __call__(self, env, act):
        """The action the drone carries out (a new dict when the rule acts; else act itself)."""
        self.observe(env)
        if self.active and self.feet_est is not None and self.feet_est >= self.top_m:
            self.active = False
        if (not self.active and self.age >= self.blind_n and self.cam_feet is not None
                and self.cam_feet < self.low_m and (self.feet_est is None or self.feet_est < self.top_m)):
            self.active = True
            self.n_on += 1
        if not self.active:
            return act
        self.n_steps += 1
        self.n_drop_blocked += int(bool(int(act["drop"])))
        move = np.array(act["move"], dtype=np.float32).copy()
        move[2] = self.climb_vz / float(env.act_scale[2])
        return dict(act, move=np.clip(move, -1.0, 1.0), drop=0)

    def report(self):
        return dict(climb_on=self.n_on, climb_steps=self.n_steps, climb_drop_blocked=self.n_drop_blocked)
