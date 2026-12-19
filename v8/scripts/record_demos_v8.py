"""V8-2: record the V8 teacher's demonstrations WITH camera images and troubles (DART).
(7 Dec 2026, his "ok" on the V8-2 plan.)

  setup     v8 (v8/config_v8.py): zoom camera z60, 5 m/s^2, blind-climb rule, STUDENT RULES (shield
            + touch detector), helper targets, PadKF inputs with the faster filter (jerk 50)
  teacher   DEMO_TEACHER = "v8kfa" (pad acceleration from the drone's own PadKF, speed true)
  troubles  V7's TroublesV7 (same kinds, mix and numbers as V6 / V7)
  paths     the TRAINING paths only: attempt e flies our random driver (e even) or Shin's random
            walk shin_rw (e odd); everything else stays test-only
  seeds     900000 + e (V8 demonstrations, never used elsewhere); 1200 attempts by default
  phases    PHASES_V8 = V7's 7 phases + the V8 teacher's "level", "hold", "timed" (appended, so
            the old codes keep their meaning; the phase code is stored, not used for training)
For every attempt: pick a trouble kind from the seed, fly the teacher, disturb the FLOWN action,
save at every decision (V7 R1 format): image uint8, state float32 (21,), priv, move LABEL, drop
LABEL, flown, flag, phase, t, ep, padacc (helper targets), seen. Only SAFE landings are kept;
every attempt is listed in episodes.csv (with its path). Worker w takes the attempts with
e % W == w, so the data does not depend on W. V7's save_chunk / TroublesV7 / folder checks are
imported, not copied; no V7 file changes.

Run (repo root; charger in; `powerprofilesctl set performance`):
  nohup python -m v8.scripts.record_demos_v8 --attempts 1200 --workers 6 > v8/results/demos.log 2>&1 &
Watch:  tail -f v8/results/demos.log | grep --line-buffered -E "^\\[(w|rec)"
Stop:   pkill -f "v8.scripts.record_demos_v8"
Output: v8/results/demos/: demos_w*_*.npz, episodes.csv, summary.txt, teacher.txt, setup.txt

Check (fixed before the run, 7 Dec): kept >= 70 % of the random-path attempts and >= 50 % of
the shin_rw attempts; otherwise report and decide before training.
"""
import argparse
import csv
import glob
import multiprocessing as mp
import os
import time

import numpy as np

from v7.scripts.record_demos_v7 import FLUSH_EVERY, KEYS, PHASES as PHASES_V7, save_chunk

PHASES_V8 = PHASES_V7 + ("level", "hold", "timed")
MODES = ("random", "shin_rw")              # training paths (attempt e: MODES[e % 2])
SEED0 = 900000
OUT = os.path.join("v8", "results", "demos")
EXTRA = ("padacc", "seen")
KEEP_MIN = {"random": 0.70, "shin_rw": 0.50}


def mode_of(e):
    return MODES[e % len(MODES)]


def fly_and_record(env, teacher, troubles, e, seed0=SEED0):
    """One attempt. Returns (steps dict of lists, episode row)."""
    from v7.experts.troubles_v7 import CODE, pick_kind
    seed = seed0 + e
    mode = mode_of(e)
    rng = np.random.default_rng(seed)
    kind = pick_kind(rng)
    obs, info0 = env.reset(seed=seed, options=dict(mode=mode))
    teacher.reset()
    troubles.reset(kind, rng)
    rec = {k: [] for k in KEYS + EXTRA}
    seen, go_around, n_flag, waits = True, False, 0, 0
    phases = set()
    while True:
        act, ti = teacher.act(env)
        flown, flag = troubles.apply(env, act, seen)
        rec["image"].append(obs["image"])
        rec["state"].append(obs["state"])
        rec["priv"].append(obs["priv"])
        rec["move"].append(np.asarray(act["move"], np.float32))
        rec["drop"].append(int(act["drop"]))
        rec["flown"].append(np.asarray(flown["move"], np.float32))
        rec["flag"].append(CODE[flag])
        rec["phase"].append(PHASES_V8.index(ti["phase"]))
        rec["t"].append(env.world.t)
        rec["padacc"].append(obs["padacc"])
        rec["seen"].append(np.uint8(env.frame_seen()))
        phases.add(ti["phase"])
        go_around |= ti["phase"] == "go-around"
        waits += ti["phase"] == "wait"
        n_flag += flag != ""
        obs, r, term, trunc, info = env.step(flown)
        rt = info.get("reward_terms") or {}
        if rt.get("seen") is not None:
            seen = bool(rt["seen"])
        if term or trunc:
            break
    td = info.get("touchdown") or {}
    pad = info["pad"]
    row = dict(ep=e, seed=seed, mode=mode, kind=kind, outcome=info["outcome"],
               kept=int(info["outcome"] == "success"), steps=len(rec["t"]),
               flight_s=round(len(rec["t"]) * 0.1, 1),
               pad_v_start=round(pad["v_start"], 3), pad_v_mean=round(pad["v_mean"], 3),
               pad_v_max=round(pad["v_max"], 3),
               impact=None if td.get("impact") is None else round(td["impact"], 3),
               reason=td.get("reason"),
               offset_cm=None if not td.get("land_xy") else round(100 * float(np.linalg.norm(td["land_xy"])), 1),
               go_around=int(go_around), wait_steps=int(waits), trouble_steps=n_flag,
               v8_phases=int(bool(phases & {"level", "hold", "timed"})))
    return rec, row


def worker(w, n_workers, start, attempts, out, renderer, q, teacher_kind, setup):
    from v7.experts.troubles_v7 import TroublesV7
    from v8.config_v8 import make_env, make_teacher
    env = make_env(setup=setup, renderer=renderer, seed=0)
    teacher, troubles = make_teacher(teacher_kind, setup=setup), TroublesV7()
    assert env.kf is not None and env.padacc, "the V8 demos need the filter inputs and helper targets"
    buf = {k: [] for k in KEYS + EXTRA + ("ep",)}
    n_buf, chunk, rows, t0 = 0, 0, [], time.time()
    mine = [e for e in range(start, start + attempts) if e % n_workers == w]
    try:
        for i, e in enumerate(mine):
            rec, row = fly_and_record(env, teacher, troubles, e)
            rows.append(row)
            if row["kept"]:
                for k in rec:
                    buf[k].extend(rec[k])
                buf["ep"].extend([e] * len(rec["t"]))
                n_buf += 1
                if n_buf >= FLUSH_EVERY:
                    save_chunk(buf, os.path.join(out, f"demos_w{w}_{start}_{chunk:03d}.npz"))
                    chunk += 1
                    buf = {k: [] for k in KEYS + EXTRA + ("ep",)}
                    n_buf = 0
            if (i + 1) % 10 == 0 or i + 1 == len(mine):
                kept = sum(r["kept"] for r in rows)
                print(f"[w{w}] {i + 1}/{len(mine)} attempts, kept {kept}, "
                      f"{(time.time() - t0) / (i + 1):.1f} s/attempt", flush=True)
        if n_buf:
            save_chunk(buf, os.path.join(out, f"demos_w{w}_{start}_{chunk:03d}.npz"))
    finally:
        env.close()
    q.put(rows)


def summarize(rows, out):
    """episodes.csv (appended) + summary.txt: kept per path and per trouble kind, the check."""
    from v7.experts.troubles_v7 import KINDS
    rows = sorted(rows, key=lambda r: r["ep"])
    path = os.path.join(out, "episodes.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            wr.writeheader()
        wr.writerows(rows)
    with open(path) as f:
        allrows = list(csv.DictReader(f))
    teacher = open(os.path.join(out, "teacher.txt")).read().strip()
    setup = open(os.path.join(out, "setup.txt")).read().strip()
    kept_rows = [r for r in allrows if int(r["kept"])]
    lines = [f"V8 demonstrations in {os.path.abspath(out)} (teacher {teacher}, setup {setup})",
             f"attempts {len(allrows)}, kept (safe landings) {len(kept_rows)}, "
             f"samples {sum(int(r['steps']) for r in kept_rows)}"]
    checks = []
    for m in MODES:
        rm = [r for r in allrows if r["mode"] == m]
        if not rm:
            continue
        kept = sum(int(r["kept"]) for r in rm)
        share = kept / len(rm)
        outs = {}
        for r in rm:
            outs[r["outcome"]] = outs.get(r["outcome"], 0) + 1
        ok = share >= KEEP_MIN[m]
        checks.append(ok)
        lines.append(f"path {m:8s} attempts {len(rm):4d}  kept {kept:4d} ({100 * share:5.1f} %)  "
                     f"check >= {100 * KEEP_MIN[m]:.0f} %: {'PASS' if ok else 'LOW'}  outcomes {outs}")
        for k in KINDS:
            rk = [r for r in rm if r["kind"] == k]
            if rk:
                kk = sum(int(r["kept"]) for r in rk)
                lines.append(f"    {k:13s} attempts {len(rk):4d}  kept {kk:4d} ({100 * kk / len(rk):5.1f} %)")
    if kept_rows:
        imp = [float(r["impact"]) for r in kept_rows]
        fl = [float(r["flight_s"]) for r in kept_rows]
        vm = [float(r["pad_v_max"]) for r in kept_rows]
        lines.append(f"impact of kept landings: mean {np.mean(imp):.2f}, max {np.max(imp):.2f} m/s")
        lines.append(f"flight time of kept: median {np.median(fl):.1f} s, max {np.max(fl):.1f} s")
        lines.append("pad top speed in kept flights: " + ", ".join(
            f"{a}-{b} m/s {sum(a <= v < b for v in vm)}" for a, b in ((0, 3), (3, 6), (6, 9.01))))
        lines.append(f"kept flights using a V8 phase (level / hold / timed): "
                     f"{sum(int(r['v8_phases']) for r in kept_rows)}")
    lines.append("CHECK: " + ("PASS" if checks and all(checks) else "LOW: report before training"))
    files = glob.glob(os.path.join(out, "demos_*.npz"))
    lines.append(f"files: {len(files)} .npz, {sum(os.path.getsize(p) for p in files) / 1e9:.2f} GB")
    txt = "\n".join(lines)
    open(os.path.join(out, "summary.txt"), "w").write(txt + "\n")
    print(txt, flush=True)
    return txt


def main(argv=None):
    from v8.config_v8 import DEMO_TEACHER, SETUPS_V8, TEACHERS_V8
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", type=int, default=1200)
    ap.add_argument("--start", type=int, default=0, help="first attempt index (top-ups)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--renderer", choices=["egl", "tiny"], default="egl")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--teacher", default=DEMO_TEACHER, choices=tuple(TEACHERS_V8))
    ap.add_argument("--setup", default="v8", choices=tuple(SETUPS_V8))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    from v7.config import check_setup_file, check_teacher_file
    check_teacher_file(a.out, a.teacher)
    check_setup_file(a.out, a.setup)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    t0 = time.time()
    procs = [ctx.Process(target=worker, args=(w, a.workers, a.start, a.attempts, a.out, a.renderer, q,
                                              a.teacher, a.setup))
             for w in range(a.workers)]
    for pr in procs:
        pr.start()
    rows = []
    for _ in procs:
        rows += q.get()
    for pr in procs:
        pr.join()
    print(f"[rec] {len(rows)} attempts in {(time.time() - t0) / 60:.1f} min", flush=True)
    return summarize(rows, a.out)


if __name__ == "__main__":
    main()
