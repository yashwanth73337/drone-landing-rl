"""V8-5c helper (8 Dec 2026, READ-ONLY): how far has a PPO student drifted from the reference?

The REFERENCE student flies (deterministic, as in the dev test, the V8 env with the student
rules); at every decision the OTHER student also looks at the same picture and sensor numbers
(its own memory, reset per flight). Per decision:
    KL(reference || other) = sum over the 4 moves of (mean - ref mean)^2 / (2 std^2)
                             + KL of the two drop chances
with std = the OTHER checkpoint's noise width (= V8-5c's training penalty, train_ppo_v8.kl_to_ref).
Printed per path: mean KL (moves, drop, total) and the mean |difference| of each move in m/s
and deg/s. Why: to set V8-5c's allowed drift from what v8_ppo_b actually drifted.

Run (repo root, ~5 min):
  python -m v8.scripts.drift_v8 --ref v8/results/runs/v8_r10/last.pt \\
         --other v8/results/runs/v8_ppo_b/last.pt --n 25 --workers 4
Seeds: our paths 30000+, shin_rw 34000+ (dev seeds; nothing is chosen on them here).
"""
import argparse
import multiprocessing as mp
import sys

import numpy as np

PATHS = ("random", "straight", "wave", "corners", "shin_rw")
SEED0 = dict(random=30000, straight=30000, wave=30000, corners=30000, shin_rw=34000)


def _ac(ckpt):
    import torch
    from v7.learn.student_v7 import student_from_state
    from v8.scripts.train_ppo_v8 import make_ac
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = make_ac(student_from_state(ck["model"], int(ck["size"]))).eval()
    if "log_std" in ck:
        m.log_std.data.copy_(ck["log_std"])
    return m


def run_task(task):
    import torch
    import torch.nn.functional as F
    from v8.config_v8 import make_env
    from v7.envs.landing_env_v7 import VXY_MAX, VZ_MAX, YAW_RATE_MAX
    torch.set_num_threads(1)
    ref, oth = _ac(task["ref"]), _ac(task["other"])
    std = oth.clamped_log_std().detach().exp()
    scale = np.array([VXY_MAX, VXY_MAX, VZ_MAX, np.degrees(YAW_RATE_MAX)])
    env = make_env(setup="v8", renderer="egl", seed=7)
    rows = []
    try:
        for seed in task["seeds"]:
            obs, _ = env.reset(seed=seed, options=dict(mode=task["mode"]))
            h1, h2 = ref.zero_hc(), oth.zero_hc()
            km, kd, dm, n = 0.0, 0.0, np.zeros(4), 0
            with torch.no_grad():
                while True:
                    img = torch.as_tensor(obs["image"]).reshape(1, 1, *obs["image"].shape)
                    st = torch.as_tensor(obs["state"], dtype=torch.float32).reshape(1, 1, -1)
                    f1, h1 = ref.unroll(img, st, h1, torch.zeros(1, 1))
                    f2, h2 = oth.unroll(img, st, h2, torch.zeros(1, 1))
                    m1, l1 = ref.heads(f1)
                    m2, l2 = oth.heads(f2)
                    m1, m2, l1, l2 = m1[0, 0], m2[0, 0], l1[0, 0], l2[0, 0]
                    km += float((0.5 * ((m2 - m1) / std) ** 2).sum())
                    p1 = torch.sigmoid(l1)
                    kd += float(p1 * (F.logsigmoid(l1) - F.logsigmoid(l2))
                                + (1 - p1) * (F.logsigmoid(-l1) - F.logsigmoid(-l2)))
                    dm += np.abs((m2 - m1).numpy()) * scale
                    n += 1
                    a = {"move": np.clip(m1.numpy(), -1, 1).astype(np.float32), "drop": int(float(p1) > 0.5)}
                    obs, r, term, trunc, info = env.step(a)
                    if term or trunc:
                        break
            rows.append(dict(mode=task["mode"], seed=seed, n=n, kl_move=km / n, kl_drop=kd / n,
                             d=(dm / n).tolist(), outcome=info["outcome"]))
    finally:
        env.close()
    return rows


def main(argv=None):
    from v8.scripts import eval_v8 as EV8
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--other", required=True)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--paths", nargs="+", default=list(PATHS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    EV8.use_v8_factories()
    tasks = [dict(ref=a.ref, other=a.other, mode=m, seeds=[SEED0[m] + i for i in range(k, min(k + 5, a.n))])
             for m in a.paths for k in range(0, a.n, 5)]
    if a.workers <= 1:
        res = list(map(run_task, tasks))
    else:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            res = pool.map(run_task, tasks)
    rows = [r for chunk in res for r in chunk]
    print(f"[drift] reference {a.ref} flies; other {a.other} watches; {len(rows)} flights")
    print("path       flights  KL move  KL drop  KL total |  |d vx|  |d vy| m/s  |d vz| m/s  |d yaw| deg/s")
    out = {}
    for m in a.paths + ["OURS (4 paths)"]:
        rm = [r for r in rows if (r["mode"] == m or (m.startswith("OURS") and r["mode"] != "shin_rw"))]
        if not rm:
            continue
        w = np.array([r["n"] for r in rm], float)
        km = float(np.average([r["kl_move"] for r in rm], weights=w))
        kd = float(np.average([r["kl_drop"] for r in rm], weights=w))
        d = np.average(np.array([r["d"] for r in rm]), axis=0, weights=w)
        out[m] = km + kd
        print(f"{m:15s} {len(rm):3d}  {km:7.3f}  {kd:7.3f}  {km + kd:7.3f} | {d[0]:6.3f}  {d[1]:6.3f}      "
              f"{d[2]:6.3f}      {d[3]:6.2f}")
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
