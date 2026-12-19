"""V8 dev test (7 Dec 2026): a V8 teacher or a V8 student flies the dev seeds; same records and
tables as v7/scripts/eval_student_v7.py, but with the V8 env and teachers (v8/config_v8.py).

How: the flight loop, the records and the summary tables are V7's own functions (imported, not
copied, not changed). Each worker process first points V7's two factories (v7.config.make_env /
make_teacher) to the V8 ones, IN THAT WORKER ONLY, then calls V7's run_task. No V7 file changes.

Run (repo root; charger in; performance mode):
  python -m v8.scripts.eval_v8 --teacher v8kfa --n 100 --workers 4                (setup v8)
  python -m v8.scripts.eval_v8 --teacher v8kfa --suite shin --n 100 --workers 4
  python -m v8.scripts.eval_v8 --ckpt <student.pt> --n 100 --workers 4            (V8 student)
Output: teachers -> v8/results/teacher_eval/dev_teacher_<kind>_<n>_<setup>[_shin].jsonl/.txt;
students -> next to the checkpoint, dev_<stem>_<n>_<setup>[_shin].jsonl/.txt.
--summary-only re-prints the table from the .jsonl.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

from v7.scripts import eval_student_v7 as E7

RESULTS = os.path.join("v8", "results")


def use_v8_factories():
    """In THIS process: V7's run_task builds the V8 env and teachers."""
    import v7.config as C7
    from v8 import config_v8 as C8           # keeps V7's real builder before the switch
    if not hasattr(C7, "_v7_original_make_env"):
        C7._v7_original_make_env = C7.make_env
        C7._v7_original_make_teacher = C7.make_teacher
    C7.make_env = C8.make_env
    C7.make_teacher = C8.make_teacher


def run_task(task):
    use_v8_factories()
    return E7.run_task(task)


def output_base(a):
    tail = f"_{a.setup}" + ("_shin" if a.suite == "shin" else "") + (
        f"_s{a.seed0}" if a.seed0 not in (E7.SEED0, E7.SHIN_SEED0) else "")
    if a.teacher:
        return a.out or os.path.join(RESULTS, "teacher_eval", f"dev_teacher_{a.teacher}_{a.n}{tail}")
    stem = os.path.splitext(os.path.basename(a.ckpt))[0]
    return a.out or os.path.join(os.path.dirname(a.ckpt), f"dev_{stem}_{a.n}{tail}")


def main(argv=None):
    from v8 import config_v8 as C8
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="V8 student checkpoint (or --teacher)")
    ap.add_argument("--teacher", default=None, help=f"one of {tuple(C8.TEACHERS_V8)}, or a PID baseline "
                    "(pid_cam / pid_true [_kp<v>] [_vd<v>], v8/baselines/pid_v8.py)")
    ap.add_argument("--setup", default="v8", help=f"one of {C8.KNOWN_SETUPS}")
    ap.add_argument("--suite", default="ours", choices=("ours", "shin"))
    ap.add_argument("--n", type=int, default=100, help="flights per path")
    ap.add_argument("--paths", nargs="+", default=None)
    ap.add_argument("--seed0", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="file name without extension")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(argv)
    from v7.envs.platform_v7 import ALL_MODES, TEST_MODES
    assert (a.ckpt is None) != (a.teacher is None), "give --ckpt or --teacher (one of them)"
    assert a.setup in C8.KNOWN_SETUPS, a.setup
    if a.teacher:
        from v8.baselines.pid_v8 import is_pid
        assert a.teacher in C8.TEACHERS_V8 or is_pid(a.teacher), a.teacher
    if a.paths is None:
        a.paths = list(TEST_MODES if a.suite == "shin" else E7.PATHS)
    for m in a.paths:
        assert m in ALL_MODES, m
        assert (m in TEST_MODES) == (a.suite == "shin"), f"path {m} is not in suite {a.suite}"
    if a.seed0 is None:
        a.seed0 = E7.SHIN_SEED0 if a.suite == "shin" else E7.SEED0
    base = output_base(a)
    if os.path.dirname(base):
        os.makedirs(os.path.dirname(base), exist_ok=True)
    who = f"teacher {a.teacher}" if a.teacher else a.ckpt
    title = f"{who}, dev seeds {a.seed0}+, student rules" + (
        ", SHIN SUITE (test only)" if a.suite == "shin" else "") + f", SETUP {a.setup} (V8)"
    if a.summary_only:
        recs = [json.loads(x) for x in open(base + ".jsonl")]
        print(E7.summarize(recs, title))
        return recs
    if a.ckpt is not None:
        import torch
        from v7.config import check_ckpt_setup
        check_ckpt_setup(torch.load(a.ckpt, map_location="cpu", weights_only=False), a.setup, a.ckpt)
    seeds = [a.seed0 + i for i in range(a.n)]
    tasks = [dict(ckpt=a.ckpt, teacher=a.teacher, mode=m, seeds=seeds[i:i + E7.CHUNK], device=a.device,
                  gimbal_schedule="none", blind_climb=False, setup=a.setup)
             for m in a.paths for i in range(0, len(seeds), E7.CHUNK)]
    total = len(seeds) * len(a.paths)
    print(f"[dev] {who}: {total} flights, {a.workers} workers -> {base}.jsonl", flush=True)
    t0, recs = time.time(), []
    with open(base + ".jsonl", "w") as f:
        if a.workers <= 1:
            results = map(run_task, tasks)
        else:
            pool = mp.get_context("spawn").Pool(a.workers)
            results = pool.imap_unordered(run_task, tasks)
        for chunk in results:
            for r in chunk:
                f.write(json.dumps(r) + "\n")
            f.flush()
            recs += chunk
            k = sum(r["outcome"] == "success" for r in recs)
            el = time.time() - t0
            print(f"[dev] {len(recs)}/{total} flights, safe so far {k}/{len(recs)} = "
                  f"{100 * k / len(recs):.1f} %, {el / 60:.1f} min, about "
                  f"{el / len(recs) * (total - len(recs)) / 60:.1f} min left", flush=True)
        if a.workers > 1:
            pool.close()
            pool.join()
    table = E7.summarize(recs, title)
    open(base + ".txt", "w").write(table + "\n")
    print(table, flush=True)
    print(f"[dev] done in {(time.time() - t0) / 60:.1f} min -> {base}.txt", flush=True)
    return recs


if __name__ == "__main__":
    main(sys.argv[1:])
