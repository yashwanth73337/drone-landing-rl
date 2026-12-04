"""v7 R2: the CAMERA STUDY (26 Nov 2026; rebuild design claude/V7_REBUILD_DESIGN_2026-11-25.md, C1).

Question: which camera should the rebuild use? Only the TEACHER flies (no training). Every
candidate flies the SAME seeds (starts are chosen with the old camera geometry, so all
cameras start in exactly the same place) in the rebuild setup "rb" (blind-climb rule, shield,
touch detector, the view teacher adapted to that camera), with camera images.
Candidates (v7.config.CAMERAS):
  now  T2's camera: 90 deg lens, gimbal 60 deg below 3 m, 45 deg above 6 m (h3to6)
  w60  120 deg lens, same gimbal schedule (h3to6)
  w70  120 deg lens, 70 deg below 1 m, 60 deg at 3 m, 45 deg from 6 m (k70to45)
  w70hr  as w70 with a 768 x 480 picture (fx 222 px instead of 148: the wide lens reads the
       markers almost as far as today's; costs render time: the summary shows flights/min)
Per flight: outcome, how it landed, and the share of decisions with a CONFIDENT pad reading
(the frame the teacher acted on): overall, in the last 5 s, while far (> 3 m), while near and
low (< 1.5 m and skid < 1 m); the longest blind stretch near the pad; blind-climb activity.
Seeds: 36000 + i (camera-study seeds, never used elsewhere), the four named paths.
--troubles (default ON): the teacher flies with the DEMO troubles (DART: wobble, pushes,
gusts, ...; v7/experts/troubles_v7.py, kind chosen from the seed as in record_demos_v7). A clean
teacher almost never loses the pad, so the cameras would look the same; the troubles put the
drone in the off-track positions a student reaches (overshoot, lag, low and off-centre).

Run (repo root; ~4 flights/s total with 4 workers on the laptop is a guess; 3 cameras x 4
paths x 50 = 600 flights):
  nohup python -m v7.scripts.camera_study_v7 --n 50 --workers 4 > v7/results/rb/camera_study.log 2>&1 &
Watch: tail -f v7/results/rb/camera_study.log
Output: v7/results/rb/camera_study_<n>.jsonl and .txt
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter

import numpy as np

PATHS = ("random", "straight", "wave", "corners")
SEED0 = 36000
CHUNK = 10
OUT = os.path.join("v7", "results", "rb")


def run_task(task):
    """task: dict(camera, mode, seeds, setup). One env per task (one EGL world per process)."""
    from v7.config import make_env, make_teacher
    from v7.envs import s500
    from v7.envs.platform_v7 import PAD_TOP_Z
    from v7.experts.troubles_v7 import TroublesV7, pick_kind
    env = make_env(setup=task["setup"], camera=task["camera"], renderer="egl", seed=7)
    teacher = make_teacher("view", setup=task["setup"], camera=task["camera"])
    troubles = TroublesV7() if task.get("troubles", True) else None
    out = []
    try:
        for seed in task["seeds"]:
            t_start = time.time()
            obs, info0 = env.reset(seed=seed, options=dict(mode=task["mode"]))
            teacher.reset()
            kind = None
            if troubles is not None:
                rng = np.random.default_rng([seed, 77])
                kind = pick_kind(rng)
                troubles.reset(kind, rng)
            seen, far, near = [], [], []
            while True:
                s = env.world.true_state()
                rel = s["pad_center"] - s["pos"]
                d = float(np.hypot(rel[0], rel[1]))
                feet = float(s500.lowest_z(s["R"], s["pos"]) - PAD_TOP_Z)
                seen.append(env.frame_seen())
                far.append(d > 3.0)
                near.append(d < 1.5 and feet < 1.0)
                a, _ = teacher.act(env)
                if troubles is not None:
                    a, _ = troubles.apply(env, a, bool(seen[-1]))
                obs, _, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            seen, far, near = map(np.array, (seen, far, near))
            blind_near, run = 0, 0
            for k in range(len(seen)):
                run = run + 1 if (near[k] and not seen[k]) else 0
                blind_near = max(blind_near, run)
            td = info.get("touchdown") or {}
            cl = info.get("climb") or {}
            out.append(dict(
                camera=task["camera"], mode=task["mode"], seed=int(seed), trouble=kind,
                outcome=info["outcome"],
                t=int(info["t"]), landed_by=td.get("reason"), impact=td.get("impact"),
                pad_v_max=round(float(info["pad"]["v_max"]), 3),
                read=round(float(seen.mean()), 4),
                read_last5=round(float(seen[-50:].mean()), 4),
                read_far=round(float(seen[far].mean()), 4) if far.any() else None,
                read_near=round(float(seen[near].mean()), 4) if near.any() else None,
                blind_near_s=round(blind_near * 0.1, 1),
                climb_on=cl.get("climb_on", 0), climb_steps=cl.get("climb_steps", 0),
                sec=round(time.time() - t_start, 2)))
    finally:
        env.close()
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _mean(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return f"{100 * np.mean(v):5.1f}%" if v else "    -"


def summarize(recs, title=""):
    from scipy.stats import binomtest
    cams = [c for c in ("now", "w60", "w60m", "w60hr", "w70", "w70hr") if any(r["camera"] == c for r in recs)]
    cams += sorted(set(r["camera"] for r in recs) - set(cams))
    L = [f"=== CAMERA STUDY {title} ({len(recs)} flights, teacher only, setup rb rules) ===",
         "(troubles make some teacher landings fail on purpose; compare the cameras, not the % itself)",
         f"{'camera':7s} {'safe':>9s} {'95% interval':>15s} {'read':>6s} {'last5s':>7s} {'far':>6s} "
         f"{'near':>6s} {'blind near max':>15s} {'climbs':>7s}  failures"]
    for c in cams:
        sub = [r for r in recs if r["camera"] == c]
        k = sum(r["outcome"] == "success" for r in sub)
        lo, hi = wilson(k, len(sub))
        fails = Counter(r["outcome"] for r in sub if r["outcome"] != "success")
        L.append(f"{c:7s} {k:4d}/{len(sub):<4d} ({100 * lo:4.1f} to {100 * hi:5.1f}) {_mean(sub, 'read'):>6s} "
                 f"{_mean(sub, 'read_last5'):>7s} {_mean(sub, 'read_far'):>6s} {_mean(sub, 'read_near'):>6s} "
                 f"{max(r['blind_near_s'] for r in sub):12.1f} s {sum(r['climb_on'] > 0 for r in sub):6d}   "
                 f"{dict(fails)}")
    L.append("per path (safe):")
    for c in cams:
        L.append(f"  {c:7s} " + "  ".join(
            f"{m} {sum(r['outcome'] == 'success' for r in recs if r['camera'] == c and r['mode'] == m)}/"
            f"{sum(r['camera'] == c and r['mode'] == m for r in recs)}" for m in PATHS))
    if "now" in cams:
        A = {(r["mode"], r["seed"]): r for r in recs if r["camera"] == "now"}
        for c in cams:
            if c == "now":
                continue
            B = {(r["mode"], r["seed"]): r for r in recs if r["camera"] == c}
            keys = [k for k in A if k in B]
            i = sum(B[k]["outcome"] == "success" and A[k]["outcome"] != "success" for k in keys)
            j = sum(A[k]["outcome"] == "success" and B[k]["outcome"] != "success" for k in keys)
            p = binomtest(i, i + j, 0.5).pvalue if i + j else 1.0
            L.append(f"paired vs now: {c} better in {i}, worse in {j} flights (McNemar p = {p:.3f})")
    L.append("speed (one worker): " + ", ".join(
        f"{c} {sum(r['t'] for r in recs if r['camera'] == c) / max(sum(r.get('sec', 0) for r in recs if r['camera'] == c), 1e-9):.0f} decisions/s"
        for c in cams))
    L.append("read = share of decisions with a confident pad reading; far = > 3 m; near = < 1.5 m "
             "and skid < 1 m; climbs = flights where the blind-climb rule acted")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="flights per path per camera")
    ap.add_argument("--cameras", nargs="+", default=["now", "w60", "w70", "w70hr"])
    ap.add_argument("--paths", nargs="+", default=list(PATHS))
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--setup", default="rb")
    ap.add_argument("--no-troubles", action="store_true", help="clean teacher (no DART troubles)")
    ap.add_argument("--out", default=None, help="file name without extension")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(argv)
    from v7.config import CAMERAS, SETUPS
    assert a.setup in SETUPS and all(c in CAMERAS for c in a.cameras), (a.setup, a.cameras)
    base = a.out or os.path.join(OUT, f"camera_study_{a.n}")
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    if a.summary_only:
        recs = [json.loads(x) for x in open(base + ".jsonl")]
        print(summarize(recs))
        return recs
    seeds = [a.seed0 + i for i in range(a.n)]
    tasks = [dict(camera=c, mode=m, seeds=seeds[i:i + CHUNK], setup=a.setup, troubles=not a.no_troubles)
             for c in a.cameras for m in a.paths for i in range(0, len(seeds), CHUNK)]
    total = len(seeds) * len(a.paths) * len(a.cameras)
    print(f"[cam] {total} teacher flights, cameras {a.cameras}, {a.workers} workers -> {base}.jsonl", flush=True)
    t0, recs = time.time(), []
    with open(base + ".jsonl", "w") as f:
        if a.workers <= 1:
            results, pool = map(run_task, tasks), None
        else:
            pool = mp.get_context("spawn").Pool(a.workers)
            results = pool.imap_unordered(run_task, tasks)
        for chunk in results:
            for r in chunk:
                f.write(json.dumps(r) + "\n")
            f.flush()
            recs += chunk
            el = time.time() - t0
            print(f"[cam] {len(recs)}/{total} flights, {el / 60:.1f} min, about "
                  f"{el / len(recs) * (total - len(recs)) / 60:.1f} min left", flush=True)
        if pool is not None:
            pool.close()
            pool.join()
    txt = summarize(recs, f"seeds {a.seed0}+" + (", clean teacher" if a.no_troubles else ", teacher WITH troubles"))
    open(base + ".txt", "w").write(txt + "\n")
    print(txt, flush=True)
    return recs


if __name__ == "__main__":
    main(sys.argv[1:])
