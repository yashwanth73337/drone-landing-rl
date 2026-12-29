"""Extra baseline for the paper: the teacher's fixed rules with ONLY the camera (no true pad values).

The rules are TeacherV8 unchanged. The pad position, velocity and acceleration come from the
Kalman filter (env.kf_out). The orientation and velocity of the drone come from env.own(). The
heading of the pad is the direction of its estimated velocity. These are the senses of the policy.
Nothing was tuned for this version. It flies the same final flights, onboard rules and referee.

Run from the repo root (charger in):
  python -m v8.scripts.final_rules_cam_v8 --workers 8           (5000 flights)
  python -m v8.scripts.final_rules_cam_v8 --compare             (only print the comparison)
Output: v8/results/final/rules_cam_ours_500.* and rules_cam_shin_500.*
A finished suite is not flown again.
"""
import argparse
import json
import math
import os
import types

import numpy as np

from v8.scripts import eval_v8 as E8

KIND = "rules_cam"
FINAL = os.path.join("v8", "results", "final")
SEED0 = {"ours": 40000, "shin": 41000}
N_PATHS = {"ours": 4, "shin": 6}


def make_rules():
    from v7.envs.platform_v7 import PAD_TOP_Z
    from v8.experts.teacher_v8 import TeacherV8

    class EstimatedWorld:
        """World as the drone knows it: the pad center is the origin, all pad values are estimates."""

        def __init__(self, env, psi):
            self.env, self.psi = env, psi

        def gimbal_height(self, pos):
            return self.env.world.gimbal_height(pos)          # only uses the pos we give (an estimate)

        def true_state(self):
            R, v = self.env.own()
            R, v, o = np.asarray(R, float), np.asarray(v, float), self.env.kf_out
            pad_v = v + R @ np.asarray(o["rel_vel_body"], float)
            pad_a = R @ np.asarray(o["pad_acc_body"], float)
            pad_v[2] = pad_a[2] = 0.0
            c = np.array([0.0, 0.0, PAD_TOP_Z])
            return dict(R=R, v=v, pos=c - R @ np.asarray(o["rel_pos_body"], float), pad_center=c,
                        pad_v=pad_v, pad_a=pad_a, pad_psi=self.psi)

    class RulesCam(TeacherV8):
        def __init__(self):
            super().__init__(pad_source="kf")
            self.psi = None

        def reset(self):
            super().reset()
            self.psi = None

        def act(self, env):
            R, v = env.own()
            v = np.asarray(v, float)
            yaw, o = float(np.arctan2(R[1, 0], R[0, 0])), env.kf_out
            if o is None or o["rel_pos_body"] is None:        # nothing read yet: keep the velocity
                c, s = np.cos(yaw), np.sin(yaw)
                cmd = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], 0.0, 0.0])
                move = np.clip(cmd / env.act_scale, -1.0, 1.0).astype(np.float32)
                return {"move": move, "drop": 0}, dict(phase="wait")
            u = v + R @ np.asarray(o["rel_vel_body"], float)
            if np.hypot(u[0], u[1]) > 0.5:
                self.psi = float(np.arctan2(u[1], u[0]))
            elif self.psi is None:
                self.psi = yaw
            return super().act(types.SimpleNamespace(world=EstimatedWorld(env, self.psi), kf=env.kf,
                                                     kf_out=o, act_scale=env.act_scale))
    return RulesCam()


def run_task(task):
    """One worker: the final test's own flight loop with these rules as the pilot."""
    import v7.config as C7
    E8.use_v8_factories()
    C7.make_teacher = lambda kind, setup="v8": make_rules()
    return E8.E7.run_task(task)


def load(name, suite, n=500):
    path = os.path.join(FINAL, f"{name}_{suite}_{n}.jsonl")
    return {(r["mode"], r["seed"]): r for r in map(json.loads, open(path))}


def mcnemar(a, b):
    """Exact two-sided p value on the same flights."""
    x = sum(a[k]["outcome"] == "success" and b[k]["outcome"] != "success" for k in a)
    y = sum(b[k]["outcome"] == "success" and a[k]["outcome"] != "success" for k in a)
    n, m = x + y, min(x, y)
    if n == 0:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
            for i in range(m + 1)]
    top = max(logs)
    return min(1.0, 2 * math.exp(top) * sum(math.exp(q - top) for q in logs))


def compare():
    for suite in ("ours", "shin"):
        me = load(KIND, suite)
        modes = list(dict.fromkeys(k[0] for k in me))
        print(f"\n=== {suite}: safe rate by motion, all, contact rate (percent) ===")
        print(f"{'':12s}" + "".join(f"{m.replace('shin_', ''):>10s}" for m in modes) + f"{'all':>9s}{'contact':>9s}")
        for name in ("pid_cam", KIND, "bc", "r10", "teacher", "ppo_c_s0", "ppo_c_s1", "ppo_c_s2"):
            d = load(name, suite)
            ok = lambda ks: 100 * np.mean([d[k]["outcome"] == "success" for k in ks])
            assert set(d) == set(me), f"{name}: not the same flights"
            print(f"{name:12s}" + "".join(f"{ok([k for k in d if k[0] == m]):10.1f}" for m in modes)
                  + f"{ok(d):9.2f}{100 * np.mean([bool(r['shin_ok']) for r in d.values()]):9.2f}")
        for name in ("pid_cam", "r10", "ppo_c_s0", "ppo_c_s1", "ppo_c_s2"):
            print(f"{KIND} against {name:9s} p = {mcnemar(me, load(name, suite)):.2g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed0", type=int, default=None, help="only for a short check, never for the paper")
    ap.add_argument("--paths", nargs="+", default=None, help="only for a short check (with --suite)")
    ap.add_argument("--suite", default=None, choices=("ours", "shin"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if a.compare:
        return compare()
    from v8 import config_v8 as C8
    C8.TEACHERS_V8[KIND] = "kf"                                # name check of eval_v8, this process only
    E8.run_task = run_task
    for suite in ([a.suite] if a.suite else ["ours", "shin"]):
        base = a.out or os.path.join(FINAL, f"{KIND}_{suite}_{a.n}")
        want = a.n * (len(a.paths) if a.paths else N_PATHS[suite])
        if os.path.exists(base + ".jsonl") and sum(1 for _ in open(base + ".jsonl")) == want:
            print(f"{base}.jsonl is complete ({want} flights), not flown again")
            continue
        E8.main(["--teacher", KIND, "--suite", suite, "--n", str(a.n), "--workers", str(a.workers),
                 "--seed0", str(a.seed0 or SEED0[suite]), "--out", base]
                + (["--paths", *a.paths] if a.paths else []))
    if a.n == 500 and not (a.seed0 or a.paths or a.suite):
        compare()


if __name__ == "__main__":
    main()
