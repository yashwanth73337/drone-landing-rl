"""v7 PadKF: a small Kalman filter that turns the drone's own marker readings into a smooth
estimate of where the pad is and how fast it moves RELATIVE to the drone (6 Dec 2026, Step 1 of
the A7 idea; also the estimator of the planned PID-cam baseline).

Inputs per decision (all onboard, nothing privileged):
  R      drone attitude (body -> world), from the drone's own attitude estimate
  v      drone velocity in the world frame, from the drone's own velocity estimate (the same
         numbers the student already gets in its "state")
  meas   the marker reading of this frame (PadMeasurement: ok, confident, p_body = pad centre in
         the body frame), or None / not confident = no reading
State (world frame): r = pad centre minus drone position (3), u = pad velocity (3),
a = pad acceleration (3) (constant-acceleration model: a turning or braking pad has a steady
acceleration, so a constant-velocity filter would lag; sandbox check 6 Dec: at 1.5 m and a 7 m/s
pad turning 9 deg/s the speed error fell from ~0.3 to ~0.15 m/s).
  predict:  r += (u - v) dt + a dt^2 / 2,  u += a dt,  a += white jerk noise (Q_JERK m/s^3)
  update:   z = R @ p_body (pad centre relative to the drone, world frame), noise
            SIG0 + SIG1 * distance (m, per axis); readings more than GATE (Mahalanobis^2) away
            from the prediction are rejected (wrong marker poses)
The first reading starts the filter with u = v, a = 0 (unknown, large uncertainty).
Outputs (body frame, like the student's other inputs): rel_pos_body, rel_vel_body (pad minus
drone), pad_acc_body, age_s (seconds since the last accepted reading; inf before the first one).
"""
import numpy as np

DT = 0.1          # s, one decision
Q_JERK = 2.0      # m/s^3, how fast the pad's acceleration may change (white-noise model)
SIG0, SIG1 = 0.03, 0.02
U0_SIG = 5.0      # m/s, start uncertainty of the pad speed
A0_SIG = 3.0      # m/s^2, start uncertainty of the pad acceleration
GATE = 16.0       # Mahalanobis^2 (3 axes)


class PadKF:
    def __init__(self, dt=DT, q_jerk=Q_JERK, sig0=SIG0, sig1=SIG1, gate=GATE):
        self.dt, self.q_jerk, self.sig0, self.sig1, self.gate = dt, q_jerk, sig0, sig1, gate
        self.reset()

    def reset(self):
        self.x = None                          # [r (3), u (3), a (3)] world
        self.P = None
        self.v = np.zeros(3)
        self.age_s = np.inf
        self.n_upd = self.n_rej = 0

    def _F_Q(self):
        dt, I = self.dt, np.eye(3)
        F = np.eye(9)
        F[:3, 3:6] = I * dt
        F[:3, 6:] = I * dt * dt / 2
        F[3:6, 6:] = I * dt
        G = np.concatenate([I * dt ** 3 / 6, I * dt ** 2 / 2, I * dt])
        return F, G @ G.T * self.q_jerk ** 2

    def step(self, R, v, meas):
        """One decision: predict with the drone's velocity, then use this frame's reading."""
        R, v = np.asarray(R, float), np.asarray(v, float)
        self.v = v
        if self.x is not None:
            F, Q = self._F_Q()
            self.x = F @ self.x
            self.x[:3] -= v * self.dt                       # r' = u - v (drone part)
            self.P = F @ self.P @ F.T + Q
            self.age_s += self.dt
        ok = meas is not None and getattr(meas, "ok", False) and getattr(meas, "confident", False)
        if not ok:
            return self.output(R)
        z = R @ np.asarray(meas.p_body, float)
        s2 = (self.sig0 + self.sig1 * float(np.linalg.norm(z))) ** 2
        Rm = np.eye(3) * s2
        if self.x is None:                                  # first reading
            self.x = np.concatenate([z, v, np.zeros(3)])
            self.P = np.diag([s2] * 3 + [U0_SIG ** 2] * 3 + [A0_SIG ** 2] * 3)
            self.age_s = 0.0
            self.n_upd += 1
            return self.output(R)
        H = np.zeros((3, 9))
        H[:, :3] = np.eye(3)
        y = z - H @ self.x
        S = H @ self.P @ H.T + Rm
        if float(y @ np.linalg.solve(S, y)) > self.gate:
            self.n_rej += 1
            return self.output(R)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(9) - K @ H) @ self.P
        self.age_s = 0.0
        self.n_upd += 1
        return self.output(R)

    def output(self, R):
        if self.x is None:
            return dict(rel_pos_body=None, rel_vel_body=None, pad_acc_body=None, age_s=np.inf)
        R = np.asarray(R, float)
        return dict(rel_pos_body=R.T @ self.x[:3], rel_vel_body=R.T @ (self.x[3:6] - self.v),
                    pad_acc_body=R.T @ self.x[6:], age_s=float(self.age_s))


# ---- A7: the filter numbers the student gets (10), appended to its "state" ----------------
KF_DIM = 10
POS_SCALE = np.array([4.0, 4.0, 4.0])      # m
VEL_SCALE = np.array([2.0, 2.0, 1.0])      # m/s
ACC_SCALE = 2.0                            # m/s^2
AGE_MAX = 2.0                              # s
CLIP = 3.0


def features(out):
    """PadKF output -> 10 numbers: relative position (3) / 4 m, relative speed (3) / (2, 2, 1)
    m/s, pad acceleration x, y (2) / 2 m/s^2, age min(age, 2 s) / 2 s, has-estimate flag.
    Clipped to +-3. Before the first reading: zeros, age 1, flag 0."""
    if out["rel_pos_body"] is None:
        f = np.zeros(KF_DIM)
        f[8] = 1.0
        return f.astype(np.float32)
    f = np.concatenate([np.asarray(out["rel_pos_body"]) / POS_SCALE,
                        np.asarray(out["rel_vel_body"]) / VEL_SCALE,
                        np.asarray(out["pad_acc_body"])[:2] / ACC_SCALE,
                        [min(out["age_s"], AGE_MAX) / AGE_MAX, 1.0]])
    return np.clip(f, -CLIP, CLIP).astype(np.float32)
