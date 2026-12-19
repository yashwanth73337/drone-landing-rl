"""V8 STUDY: why do a V8 student's flights fail? (8 Dec 2026, his "first do failure study and we
will decide"). READ-ONLY: it changes no training file, no env file and no setting.

V7's failure study (v7/scripts/study_failures_v7.py: the probe, the flight loop = the dev test's
loop, the per-flight records, the summary tables, the picture) with the V8 parts:
  * the student is loaded with v7.learn.student_v7.load_student (V8 students have the filter
    inputs; V7's study used the old loader) and flies in the V8 env (eval_v8's factories)
  * any paths: ours (random, straight, wave, corners) or Shin's (shin_rw, ...), with --suite and
    --seed0 exactly as eval_v8, so the study flies the SAME flights as a dev file of eval_v8
  * the file names follow eval_v8: study_<stem>_<n>_<setup>[_shin][_s<seed0>], checked against
    dev_<stem>_<n>_<setup>[_shin][_s<seed0>].jsonl next to the checkpoint (reproduction check:
    same outcome, same number of decisions, same "landed by" for every flight)

What it records per flight (V7's study; horizontal numbers in the PAD frame: along = the pad's
travel direction, across = to the pad's left): at first TOUCH of the pad top, at the motor CUT,
at the first contact after a drop (FALL) and at a crash (END), each "now" and "pre" (one physics
step before): offset from the pad centre, speed relative to the pad point under the drone
(along, across, vertical), tilt, skid height, heading error, pad speed, pad braking / speeding,
pad turn rate and sideways acceleration, pad phase; the camera's view before the cut; for lost /
timeout flights, where and when the pad was last seen.

Run (repo root; ~4 s per flight per worker):
  python -m v8.scripts.study_failures_v8 --ckpt v8/results/runs/v8_ppo/last.pt --suite shin \\
         --paths shin_rw --seed0 34000 --n 100 --workers 4
Output next to the checkpoint: study_....jsonl / .csv / .txt / .png
--summary-only re-prints the tables from the .jsonl.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

from v7.scripts import study_failures_v7 as S7
from v8.scripts import eval_v8 as EV8


def run_task(task):
    """The same env call and the same flight loop as eval_v8 (via V7's eval), plus the probe."""
    import torch
    EV8.use_v8_factories()
    from v7.config import check_ckpt_setup, make_env
    from v7.learn.student_v7 import load_student
    torch.set_num_threads(1)
    device = task.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_student(task["ckpt"], device)
    check_ckpt_setup(ck, task["setup"], task["ckpt"])
    env = make_env(setup=task["setup"], renderer="egl", seed=7)
    out = []
    try:
        for seed in task["seeds"]:
            out.append(S7.fly(env, model, task["mode"], seed, device))
    finally:
        env.close()
    return out


def names(a):
    """(study base, dev jsonl) with eval_v8's naming."""
    a2 = argparse.Namespace(setup=a.setup, suite=a.suite, seed0=a.seed0, teacher=None, ckpt=a.ckpt,
                            n=a.n, out=None)
    dev_base = EV8.output_base(a2)
    folder, name = os.path.split(dev_base)
    assert name.startswith("dev_"), name
    return a.out or os.path.join(folder, "study_" + name[4:]), dev_base + ".jsonl"


def main(argv=None):
    from v7.envs.platform_v7 import ALL_MODES, TEST_MODES
    from v7.scripts import eval_student_v7 as E7
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--setup", default="v8")
    ap.add_argument("--suite", default="ours", choices=("ours", "shin"))
    ap.add_argument("--n", type=int, default=100, help="flights per path (as the dev file)")
    ap.add_argument("--paths", nargs="+", default=None)
    ap.add_argument("--seed0", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dev", default=None, help="dev jsonl to compare with (default: eval_v8's file)")
    ap.add_argument("--out", default=None, help="file name without extension")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(argv)
    if a.paths is None:
        a.paths = list(TEST_MODES if a.suite == "shin" else E7.PATHS)
    for m in a.paths:
        assert m in ALL_MODES, m
        assert (m in TEST_MODES) == (a.suite == "shin"), f"path {m} is not in suite {a.suite}"
    if a.seed0 is None:
        a.seed0 = E7.SHIN_SEED0 if a.suite == "shin" else E7.SEED0
    base, dev_path = names(a)
    dev_path = a.dev or dev_path
    S7.PATHS = list(a.paths)              # V7's summary orders and counts by these paths
    title = f"{a.ckpt}, dev seeds {a.seed0}+, student rules, SETUP {a.setup} (V8)" + (
        ", SHIN SUITE (test only)" if a.suite == "shin" else "")
    if a.summary_only:
        rows = [json.loads(x) for x in open(base + ".jsonl")]
        dev, bad = S7.compare_dev(rows, dev_path)
        txt = S7.summarize(rows, title, bad, dev is not None)
        print(txt)
        S7.picture(rows, base + ".png", title)
        return rows
    import torch
    from v7.config import check_ckpt_setup
    check_ckpt_setup(torch.load(a.ckpt, map_location="cpu", weights_only=False), a.setup, a.ckpt)
    seeds = [a.seed0 + i for i in range(a.n)]
    tasks = [dict(ckpt=a.ckpt, mode=m, seeds=seeds[i:i + E7.CHUNK], device=a.device, setup=a.setup)
             for m in a.paths for i in range(0, len(seeds), E7.CHUNK)]
    total = len(seeds) * len(a.paths)
    print(f"[study] {a.ckpt}: {total} flights, {a.workers} workers -> {base}.jsonl; check against "
          f"{dev_path}{'' if os.path.exists(dev_path) else ' (NOT FOUND: no reproduction check)'}", flush=True)
    t0, rows = time.time(), []
    pool = None
    if a.workers <= 1:
        results = map(run_task, tasks)
    else:
        pool = mp.get_context("spawn").Pool(a.workers)
        results = pool.imap_unordered(run_task, tasks)
    for chunk in results:
        rows += chunk
        el = time.time() - t0
        print(f"[study] {len(rows)}/{total} flights, {el / 60:.1f} min, about "
              f"{el / len(rows) * (total - len(rows)) / 60:.1f} min left", flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    rows.sort(key=lambda r: (a.paths.index(r["mode"]), r["seed"]))
    dev, bad = S7.compare_dev(rows, dev_path)
    with open(base + ".jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    S7.write_csv(rows, base + ".csv")
    txt = S7.summarize(rows, title, bad, dev is not None)
    open(base + ".txt", "w").write(txt + "\n")
    S7.picture(rows, base + ".png", title)
    print(txt, flush=True)
    print(f"[study] done in {(time.time() - t0) / 60:.1f} min -> {base}.txt / .csv / .png", flush=True)
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
