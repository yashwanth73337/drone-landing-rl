"""v7 Step 1 of the A7 idea (6 Dec 2026): is the marker reading good enough near the pad?

Flies a student on dev flights (read only: nothing is trained, the student flies as always) and
runs the PadKF (v7/envs/pad_kf_v7.py) next to it on the drone's own marker readings. In the
last 2 m above the pad it reports:
  - how often the marker is read (confident reading), by height
  - how far the filter's relative speed (pad minus drone, horizontal) is from the truth
  - at the last decision BEFORE THE FIRST CONTACT with anything (pad top, pad side, ground;
    the end of the flight if there is none): the TRUE horizontal relative speed for safe
    landings vs slides / tip-overs / side crashes (do failures arrive with a speed mismatch?),
    and the filter's error there
Decision rule (agreed before the run, 6 Dec): build A7 if the filter's horizontal speed error
near the pad is small (median about 0.2 m/s or less while the pad was read recently) and failed
landings arrive with clearly larger true mismatch than safe ones.

Run (laptop, ~10 min):
  python -m v7.scripts.diag_kf_v7 --ckpt v7/results/runs/ppo_rbz_s0_a6/r1299.pt --setup rbz
Output: <ckpt folder>/kfdiag_<stem>_<n>.txt and .csv (one row per flight).
"""
import argparse
import csv
import os

import numpy as np

PATHS = ("random", "straight", "wave", "corners")
SEED0 = 30000
NEAR_M = 2.0
BANDS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0))
FRESH_S = 0.3
BAD = ("slide_off", "tip_over", "crash_platform")


def fly(env, model, kf, mode, seed, device="cpu"):
    obs, _ = env.reset(seed=seed, options=dict(mode=mode))
    kf.reset()
    R, v = env.own()
    kf.step(R, v, env.last_meas)
    hc, rows, info = None, [], {}
    i_touch = None                       # index of the last row before the first contact
    while True:
        act, hc, _ = model.act(obs, hc, device)
        obs, _, term, trunc, info = env.step(act)
        if i_touch is None and getattr(env.world, "_first", None) is not None:
            i_touch = max(len(rows) - 1, 0)
        R, v = env.own()
        est = kf.step(R, v, env.last_meas)
        s = env.world.true_state()
        h = float(s["pos"][2] - s["pad_center"][2])
        m = env.last_meas
        seen = bool(m is not None and m.ok and m.confident)
        tv = np.asarray(s["rel_vel_body"])
        row = dict(h=h, seen=seen, age=est["age_s"], true_vh=float(np.hypot(tv[0], tv[1])))
        if est["rel_vel_body"] is not None:
            ev = est["rel_vel_body"] - tv
            row["err_vh"] = float(np.hypot(ev[0], ev[1]))
            row["err_ph"] = float(np.hypot(*(est["rel_pos_body"] - np.asarray(s["rel_pos_body"]))[:2]))
        rows.append(row)
        if term or trunc:
            info = dict(info, i_touch=len(rows) - 1 if i_touch is None else i_touch)
            return rows, info


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def summarize(flights, title):
    L = [f"=== {title} ({len(flights)} flights) ===",
         f"window: true height above the pad < {NEAR_M} m; 'fresh' = read in the last {FRESH_S} s"]
    near = [r for f in flights for r in f["rows"] if r["h"] < NEAR_M]
    L.append(f"{'height':10s} {'steps':>6s} {'read':>6s} {'fresh':>6s}  "
             f"{'speed error, fresh: median / 90%':>34s}  {'speed error, all: median / 90%':>32s}")
    for lo, hi in BANDS + ((0.0, NEAR_M),):
        b = [r for r in near if lo <= r["h"] < hi]
        if not b:
            continue
        fr = [r for r in b if r["age"] <= FRESH_S and "err_vh" in r]
        al = [r for r in b if "err_vh" in r]
        ef, ea = [r["err_vh"] for r in fr], [r["err_vh"] for r in al]
        L.append(f"{lo:.1f}-{hi:.1f} m  {len(b):6d} {100 * np.mean([r['seen'] for r in b]):5.0f}% "
                 f"{100 * len(fr) / len(b):5.0f}%  {pct(ef, 50):15.2f} / {pct(ef, 90):4.2f} m/s"
                 f"{pct(ea, 50):18.2f} / {pct(ea, 90):4.2f} m/s")
    L.append("at the last decision before the first contact (true horizontal relative speed; filter error):")
    for name, sel in (("safe", lambda o: o == "success"), ("slide/tip/side", lambda o: o in BAD),
                      ("other fail", lambda o: o != "success" and o not in BAD)):
        fs = [f for f in flights if sel(f["outcome"])]
        if not fs:
            continue
        tv = [f["last_true_vh"] for f in fs]
        er = [f["last_err_vh"] for f in fs if f["last_err_vh"] is not None]
        L.append(f"  {name:15s} n {len(fs):3d}: true mismatch median {pct(tv, 50):.2f}, 90% {pct(tv, 90):.2f} m/s; "
                 f"filter error median {pct(er, 50):.2f} m/s; read in the last 0.5 s: "
                 f"{100 * np.mean([f['last_read'] for f in fs]):.0f}%")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--setup", default=None)
    ap.add_argument("--n", type=int, default=10, help="flights per path")
    ap.add_argument("--paths", nargs="+", default=list(PATHS))
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--renderer", default="egl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    import torch
    from v6_drop.scripts.eval_student import load
    from v7.config import check_ckpt_setup, make_env
    from v7.envs.pad_kf_v7 import PadKF
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load(a.ckpt, device)
    check_ckpt_setup(ck, a.setup, a.ckpt)
    env = (make_env(setup=a.setup, renderer=a.renderer, seed=0) if a.setup
           else make_env(student_rules=True, renderer=a.renderer, seed=0))
    kf = PadKF()
    flights = []
    try:
        for m in a.paths:
            for i in range(a.n):
                rows, info = fly(env, model, kf, m, a.seed0 + i, device)
                it = info["i_touch"]
                last = rows[it]
                tail = rows[max(0, it - 4):it + 1]
                flights.append(dict(mode=m, seed=a.seed0 + i, outcome=info["outcome"], rows=rows,
                                    last_true_vh=last["true_vh"], last_err_vh=last.get("err_vh"),
                                    last_read=any(r["seen"] for r in tail)))
                print(f"[kf] {m} {a.seed0 + i}: {info['outcome']}, mismatch {last['true_vh']:.2f} m/s, "
                      f"filter error {last.get('err_vh', float('nan')):.2f}", flush=True)
    finally:
        env.close()
    stem = os.path.splitext(os.path.basename(a.ckpt))[0]
    base = a.out or os.path.join(os.path.dirname(a.ckpt), f"kfdiag_{stem}_{a.n}")
    txt = summarize(flights, f"{a.ckpt}, dev seeds {a.seed0}+, PadKF beside the student")
    with open(base + ".txt", "w") as f:
        f.write(txt + "\n")
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "seed", "outcome", "last_true_vh", "last_err_vh", "last_read",
                                          "near_steps", "near_read"])
        w.writeheader()
        for fl in flights:
            nr = [r for r in fl["rows"] if r["h"] < NEAR_M]
            w.writerow(dict(mode=fl["mode"], seed=fl["seed"], outcome=fl["outcome"],
                            last_true_vh=round(fl["last_true_vh"], 3),
                            last_err_vh=None if fl["last_err_vh"] is None else round(fl["last_err_vh"], 3),
                            last_read=fl["last_read"], near_steps=len(nr),
                            near_read=round(float(np.mean([r["seen"] for r in nr])), 3) if nr else None))
    print(txt)
    print(f"[kf] wrote {base}.txt / .csv")
    return flights


if __name__ == "__main__":
    main()
