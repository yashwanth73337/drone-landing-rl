"""V8-4: DAgger data collection, one round (7 Dec 2026, his "yes" on the V8-4 plan).

The STUDENT flies; the TEACHER rides along and says at every step what it would do there; the
picture + sensor numbers are saved with the TEACHER's answer as the label (Ross et al. 2011).
As V7's rebuild (v7/scripts/dagger_collect_v7.py, R1), with the V8 parts:
  setup     v8 (v8/config_v8.py): zoom camera, blind-climb rule, STUDENT RULES (shield + touch
            detector), filter inputs (faster PadKF), helper targets; the student must be a V8
            student (setup v8, filter inputs)
  student   loaded with v7.learn.student_v7.load_student (V7's DAgger loader knows only the old
            11 inputs); acts deterministically (as in the dev test)
  teacher   DEMO_TEACHER "v8kfa" (labels; the same teacher as the demonstrations)
  beta      0.2: at every step the TEACHER's action is flown with chance 0.2 (flag 5), else the
            student's; the coin comes from the flight's own random stream (reproducible)
  paths     the training paths only: flight i of a round flies MODES[(i // 10) % 2]
            (0-9 random, 10-19 shin_rw, ...). Why not i % 2 as the demos: validation is
            "id ending in 0"; with i % 2 every validation flight would be the random driver
            (true for the demos: their validation flights are all random driver).
  ids       round r, flight i: episode id r x 10000 + i; seed 950000 + id (round 1: 960000 to
            960299; V8 DAgger seeds, never used elsewhere; demos are 900000 to 901199)
  phases    PHASES_V8 (V7's 7 + level, hold, timed)
  saved     the demos' keys (image, state, priv, move + drop = LABEL, flown, flag, phase, t, ep,
            padacc, seen): V7's data builder reads them unchanged. ALL flights are kept.
Stop rule (fixed 7 Dec, before any round; V7's rule): after each round the student trains 8
epochs from the last student on all data and flies the 400 dev flights (ours only; Shin's
paths are never used for a choice). Stop after 2 rounds in a row without a gain over the best
dev result before them; at most 10 rounds. --stop-check R prints CONTINUE / STOP for round R
(exit code 0 / 3), from the dev summaries of v8_bc (round 0) and v8_r1 .. v8_rR.

Training seed (1 Jan 2027, three complete chains BC -> DAgger -> PPO): --seed S, default 0.
  S = 0     everything as before: same folders, same flight seeds, same flights
  S >= 1    flight seed = 950000 + 10,000,000 x S + id (S = 1, round 1: 10960000 to 10960299;
            as PPO's 10,000,000 x --seed; no overlap with any other range); the episode ids stay
            r x 10000 + i, so the paths and the validation split are the same in every chain
            folders: v8/results/dagger_seed<S>/r<r>, runs/v8_seed<S>_bc, runs/v8_seed<S>_r<r>

Run one round (v8/scripts/dagger_rounds_v8.sh runs collect -> build -> train -> dev):
  nohup python -m v8.scripts.dagger_collect_v8 --ckpt v8/results/runs/v8_bc/last.pt --round 1 \\
        > v8/results/dagger_r1_collect.log 2>&1 &
Watch:  tail -f v8/results/dagger_r1_collect.log | grep --line-buffered -E "^\\[(w|dag)"
Stop:   pkill -f "v8.scripts.dagger_collect_v8"
Output: v8/results/dagger/r<round>/: dagger_w*.npz, flights.csv, summary.txt, teacher.txt, setup.txt
"""
import argparse
import csv
import glob
import multiprocessing as mp
import os
import re
import sys
import time

import numpy as np

from v7.scripts.record_demos_v7 import save_chunk
from v8.scripts.record_demos_v8 import MODES, PHASES_V8

RESULTS = os.path.join("v8", "results")
OUT = os.path.join(RESULTS, "dagger")
SETUP = "v8"
SEED0 = 950000
SEED_PER_RUN = 10_000_000               # training seed S flies on SEED0 + S x this + id (as PPO)
EP_PER_ROUND = 10000
BETA = 0.2
FLIGHTS = 300
FLUSH_EVERY = 20
FLAG_TEACHER = 5
KEYS = ("image", "state", "priv", "move", "drop", "flown", "flag", "phase", "t", "ep", "padacc", "seen")
MAX_ROUNDS = 10


def episode_id(rnd, i):
    assert 1 <= rnd <= MAX_ROUNDS and 0 <= i < EP_PER_ROUND
    return rnd * EP_PER_ROUND + i


def flight_seed0(train_seed=0):
    """First flight seed of a training seed (0: 950000, as before)."""
    assert 0 <= int(train_seed) < 10, train_seed
    return SEED0 + SEED_PER_RUN * int(train_seed)


def dagger_dir(train_seed=0):
    """Folder of the recorded DAgger flights of a training seed (0: v8/results/dagger)."""
    return OUT if int(train_seed) == 0 else f"{OUT}_seed{int(train_seed)}"


def run_name(rnd, train_seed=0):
    """Run folder of a round (round 0 = the copying student)."""
    pre = "v8" if int(train_seed) == 0 else f"v8_seed{int(train_seed)}"
    return f"{pre}_bc" if rnd == 0 else f"{pre}_r{rnd}"


def mode_of(i):
    return MODES[(i // 10) % len(MODES)]


def fly(env, model, teacher, ep, mode, beta=BETA, seed0=SEED0):
    """One DAgger flight. Returns (rec, row)."""
    import torch
    seed = seed0 + ep
    coin = np.random.default_rng([seed, 5])
    n_teacher = 0
    obs, info0 = env.reset(seed=seed, options=dict(mode=mode))
    teacher.reset()
    rec = {k: [] for k in KEYS}
    hc, p_max, err = None, 0.0, []
    with torch.no_grad():
        while True:
            label, ti = teacher.act(env)
            act, hc, p = model.act(obs, hc, "cpu")
            by_teacher = beta > 0.0 and coin.random() < beta
            flown = {"move": np.asarray(label["move"], np.float32), "drop": int(label["drop"])} \
                if by_teacher else {"move": act["move"], "drop": act["drop"]}
            n_teacher += by_teacher
            rec["image"].append(obs["image"])
            rec["state"].append(obs["state"])
            rec["priv"].append(obs["priv"])
            rec["move"].append(np.asarray(label["move"], np.float32))
            rec["drop"].append(int(label["drop"]))
            rec["flown"].append(np.asarray(flown["move"], np.float32))
            rec["flag"].append(FLAG_TEACHER if by_teacher else 0)
            rec["phase"].append(PHASES_V8.index(ti["phase"]))
            rec["t"].append(env.world.t)
            rec["ep"].append(ep)
            rec["padacc"].append(obs["padacc"])
            rec["seen"].append(np.uint8(env.frame_seen()))
            err.append(np.abs(np.asarray(act["move"]) - label["move"]) * env.act_scale)
            p_max = max(p_max, p)
            obs, r, term, trunc, info = env.step(flown)
            if term or trunc:
                break
    td = info.get("touchdown") or {}
    err = np.array(err)
    pad = info["pad"]
    row = dict(ep=ep, seed=seed, mode=mode, beta=beta, teacher_share=round(n_teacher / len(rec["t"]), 3),
               outcome=info["outcome"], steps=len(rec["t"]), time_s=round(len(rec["t"]) * 0.1, 1),
               pad_v_start=round(pad["v_start"], 3), pad_v_max=round(pad["v_max"], 3),
               reason=td.get("reason"),
               impact=None if td.get("impact") is None else round(td["impact"], 3),
               teacher_drop_labels=int(sum(rec["drop"])), student_max_drop_chance=round(p_max, 3),
               seen_pct=round(100.0 * float(np.mean(rec["seen"])), 1),
               err_vx=round(float(err[:, 0].mean()), 3), err_vy=round(float(err[:, 1].mean()), 3),
               err_vz=round(float(err[:, 2].mean()), 3))
    return rec, row


def worker(w, n_workers, rnd, flights, ckpt, out, renderer, q, beta, teacher_kind, train_seed=0):
    import torch
    torch.set_num_threads(1)
    from v7.config import check_ckpt_setup
    from v7.learn.student_v7 import kf_dim_of, load_student
    from v8.config_v8 import make_env, make_teacher
    model, ck = load_student(ckpt, "cpu")
    check_ckpt_setup(ck, SETUP, "the DAgger student")
    assert kf_dim_of(ck["model"]) > 0, "the DAgger student must have the filter inputs"
    env = make_env(setup=SETUP, renderer=renderer, seed=0)
    teacher = make_teacher(teacher_kind, setup=SETUP)
    buf = {k: [] for k in KEYS}
    n_buf, chunk, rows, t0 = 0, 0, [], time.time()
    mine = [i for i in range(flights) if i % n_workers == w]
    try:
        for j, i in enumerate(mine):
            rec, row = fly(env, model, teacher, episode_id(rnd, i), mode_of(i), beta=beta,
                           seed0=flight_seed0(train_seed))
            rows.append(row)
            for k in KEYS:
                buf[k].extend(rec[k])
            n_buf += 1
            if n_buf >= FLUSH_EVERY:
                save_chunk(buf, os.path.join(out, f"dagger_w{w}_{chunk:03d}.npz"))
                chunk += 1
                buf = {k: [] for k in KEYS}
                n_buf = 0
            if (j + 1) % 10 == 0 or j + 1 == len(mine):
                safe = sum(r["outcome"] == "success" for r in rows)
                print(f"[w{w}] {j + 1}/{len(mine)} flights, safe {safe}, "
                      f"{(time.time() - t0) / (j + 1):.1f} s/flight", flush=True)
        if n_buf:
            save_chunk(buf, os.path.join(out, f"dagger_w{w}_{chunk:03d}.npz"))
    finally:
        env.close()
    q.put(rows)


def summarize(rows, out, ckpt, rnd):
    rows = sorted(rows, key=lambda r: r["ep"])
    with open(os.path.join(out, "flights.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    teacher = open(os.path.join(out, "teacher.txt")).read().strip()
    n, steps = len(rows), sum(r["steps"] for r in rows)
    beta = rows[0]["beta"]
    lines = [f"V8 DAgger round {rnd}: student {os.path.abspath(ckpt)} flew {n} flights "
             f"(seeds {rows[0]['seed']}..{rows[-1]['seed']}), all kept; beta {beta:g} (teacher flew "
             f"{100 * np.mean([r['teacher_share'] for r in rows]):.0f} % of the steps); teacher {teacher}",
             f"samples {steps:,} (mean {steps / n:.0f} per flight)"]
    for m in MODES:
        rm = [r for r in rows if r["mode"] == m]
        outs = {}
        for r in rm:
            outs[r["outcome"]] = outs.get(r["outcome"], 0) + 1
        safe = sum(r["outcome"] == "success" for r in rm)
        lines.append(f"path {m:8s} flights {len(rm):4d}  mixed flights safe {safe} "
                     f"({100 * safe / max(len(rm), 1):.1f} %)  outcomes {outs}")
    safe = [r for r in rows if r["outcome"] == "success"]
    lines += [f"safe by: drop {sum(r['reason'] == 'drop' for r in safe)}, touch detector "
              f"{sum(r['reason'] == 'touch_detect' for r in safe)}",
              f"teacher drop labels: {sum(r['teacher_drop_labels'] for r in rows)} "
              f"(in {sum(r['teacher_drop_labels'] > 0 for r in rows)} flights)",
              f"student's highest drop chance per flight: median "
              f"{np.median([r['student_max_drop_chance'] for r in rows]):.3f}",
              f"student vs teacher move gap [m/s], mean: vx {np.mean([r['err_vx'] for r in rows]):.2f}, "
              f"vy {np.mean([r['err_vy'] for r in rows]):.2f}, vz {np.mean([r['err_vz'] for r in rows]):.2f}",
              f"marker seen: {np.mean([r['seen_pct'] for r in rows]):.1f} % of steps (mean over flights)",
              f"flight time: median {np.median([r['time_s'] for r in rows]):.1f} s"]
    files = glob.glob(os.path.join(out, "dagger_*.npz"))
    lines.append(f"files: {len(files)} .npz, {sum(os.path.getsize(p) for p in files) / 1e9:.2f} GB")
    txt = "\n".join(lines)
    open(os.path.join(out, "summary.txt"), "w").write(txt + "\n")
    print(txt, flush=True)
    return txt


# ---- stop rule ----------------------------------------------------------------------------
def dev_file(rnd, runs=os.path.join(RESULTS, "runs"), train_seed=0):
    return os.path.join(runs, run_name(rnd, train_seed), "dev_last_100_v8.txt")


def dev_safe(path):
    """Safe flights out of 400 from a dev summary (its 'ALL  152/400' line)."""
    for line in open(path):
        m = re.match(r"^ALL\s+(\d+)/(\d+)", line)
        if m:
            return int(m.group(1))
    raise ValueError(f"no ALL line in {path}")


def stop_decision(dev):
    """dev = [round 0 (BC), round 1, ...]. STOP after 2 rounds in a row without a gain over
    the best before them, or after MAX_ROUNDS rounds."""
    r = len(dev) - 1
    if r >= MAX_ROUNDS:
        return "STOP", f"{MAX_ROUNDS} rounds done"
    gains = [dev[k] > max(dev[:k]) for k in range(1, len(dev))]
    if len(gains) >= 2 and not gains[-1] and not gains[-2]:
        return "STOP", "2 rounds in a row without a dev gain"
    return "CONTINUE", "rule not met"


def stop_check(rnd, runs=os.path.join(RESULTS, "runs"), train_seed=0):
    dev = [dev_safe(dev_file(k, runs, train_seed)) for k in range(rnd + 1)]
    best = int(np.argmax(dev))
    verdict, why = stop_decision(dev)
    print(f"[dag] dev safe /400 by round (0 = copying student): {dev}; best round {best} "
          f"({dev[best]}); {verdict}: {why}", flush=True)
    return verdict


def main(argv=None):
    from v8.config_v8 import DEMO_TEACHER, TEACHERS_V8
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="the student that flies this round")
    ap.add_argument("--round", type=int)
    ap.add_argument("--flights", type=int, default=FLIGHTS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--renderer", choices=["egl", "tiny"], default="egl")
    ap.add_argument("--seed", type=int, default=0, choices=range(10), metavar="S",
                    help="training seed of the chain (0 = as before); sets the flight seeds and the folders")
    ap.add_argument("--out", default=None,
                    help="default v8/results/dagger/r<round> (seed S >= 1: v8/results/dagger_seed<S>/r<round>)")
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--teacher", default=DEMO_TEACHER, choices=tuple(TEACHERS_V8))
    ap.add_argument("--stop-check", type=int, default=None, help="print CONTINUE / STOP after this round")
    a = ap.parse_args(argv)
    if a.stop_check is not None:
        return 3 if stop_check(a.stop_check, train_seed=a.seed) == "STOP" else 0
    assert a.ckpt and a.round, "--ckpt and --round are needed"
    assert 0.0 <= a.beta <= 1.0, a.beta
    out = a.out or os.path.join(dagger_dir(a.seed), f"r{a.round}")
    if glob.glob(os.path.join(out, "dagger_*.npz")):
        raise SystemExit(f"{out} already has data; delete it first (rm -rf {out})")
    os.makedirs(out, exist_ok=True)
    import torch
    from v7.config import check_ckpt_setup, check_setup_file, check_teacher_file
    check_ckpt_setup(torch.load(a.ckpt, map_location="cpu", weights_only=False), SETUP, "the DAgger student")
    check_teacher_file(out, a.teacher)
    check_setup_file(out, SETUP)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    t0 = time.time()
    procs = [ctx.Process(target=worker, args=(w, a.workers, a.round, a.flights, a.ckpt, out, a.renderer, q,
                                              a.beta, a.teacher, a.seed))
             for w in range(a.workers)]
    for pr in procs:
        pr.start()
    rows = []
    for _ in procs:
        rows += q.get()
    for pr in procs:
        pr.join()
    print(f"[dag] round {a.round}: {len(rows)} flights in {(time.time() - t0) / 60:.1f} min", flush=True)
    summarize(rows, out, a.ckpt, a.round)
    return 0


if __name__ == "__main__":
    sys.exit(main())
