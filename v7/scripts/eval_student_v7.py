"""v7 S3c: the student's DEV TEST (20 Nov 2026).

The student flies alone (camera + own sensors + its own memory), deterministic: the mean
move, and a drop when its drop chance is above 0.5 (as the V6 exam). Stage 1 rules
(v7.config.make_env(student_rules=True)): camera 45 deg, 3 m/s^2, pad top speed 9 m/s, 60 s,
drop shield 0.8 m/s, the drone's own touch detector, the five landing checks.
Each of the 4 pad paths (random, straight, wave, corners) on the DEV seeds 30000 + i
(the same seed numbers for every path and every student, so students compare flight by
flight). The final test (S7) uses other seeds (40000+); dev numbers are NOT paper numbers.

Per flight: outcome, landed by (drop / touch detector / simulator cut), impact, decisions,
pad start / mean / max speed, drop presses and shield blocks, highest drop chance, share of
steps with a marker seen. Summary: safe % (Wilson 95 %) per path, per pad top-speed band
(0-3, 3-6, 6-9 m/s) and in total, failure kinds, landed-by counts, impact.

Run (repo root; charger in; performance mode):
  python -m v7.scripts.eval_student_v7 --ckpt v7/results/runs/bc_v7/last.pt --n 100 --workers 4
Output next to the checkpoint: dev_<ckpt stem>_<n>.jsonl (one line per flight) and .txt.
--summary-only re-prints the table from the .jsonl.

F1 (25 Nov 2026, "yes"): --blind-climb adds the blind-climb rule (v7/envs/blind_climb_v7.py:
blind 0.5 s or more after a last camera skid height below 1 m -> climb 1 m/s, no drop, until
the pad is read again or 3 m). Files get "_bc"; records get climb_on, climb_steps,
climb_drop_blocked. Without the option every flight and every file is exactly as before.

R1 (26 Nov 2026): --setup rb tests in the rebuild setup (v7.config.SETUPS; its blind-climb rule
runs inside the env, so not together with --blind-climb). The checkpoint must come from the
same setup (refused otherwise). Files get "_rb"; records get the same climb fields.

A1 (4 Dec 2026, paper plan): --suite shin flies the TEST-ONLY scenarios of Shin et al. (RA-L
2026) (v7/envs/platform_v7.py TEST_MODES: their random walk + 5 Table V cases; their start
rule; 30 s). Seeds 32000+ by default (dev; the final test uses 41000+). Files get "_shin".
Every record (any suite) now also has: first (first contact: top / side / ground / None),
first_s, touch_imp (hardest pad-top touch while flying, sensor mode), shin_ok (Shin et al.'s
success: the FIRST contact is on the pad top, before 30 s), shin_soft (shin_ok and the touch
at most 1 m/s; our referee's impact, which is the hardest touch, so this is conservative).
The summary of the shin suite shows three rules side by side: Shin's, Shin's + soft, ours.
Check 2 (5 Dec 2026): every record also has the START and the END: h0 (start height above the
pad top, m), yaw0 (drone heading minus pad heading at the start, deg), d0 (start offset, m),
tries (start draws until the pad was in view), d_end / h_end (drone vs pad centre at the end,
m), blind_end_s (seconds without a confident marker reading at the end of the flight). The
summary adds lost / timeout counts by start height and by start yaw.
A7 (6 Dec 2026): students are loaded with v7.learn.student_v7.load_student (old checkpoints fly
exactly as before; rbzk checkpoints get their filter inputs); --setup rbzk.
--teacher view flies the privileged teacher instead of a checkpoint (no --ckpt; with --setup,
the setup's teacher). Output: v7/results/teacher_eval/dev_teacher_<kind>_<n>[...].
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
SEED0 = 30000
SHIN_SEED0 = 32000                       # A1: dev seeds of the Shin suite (final: 41000+)
V_SOFT = 1.0                             # m/s, our impact limit
CHUNK = 10
BANDS = ((0.0, 3.0), (3.0, 6.0), (6.0, 9.01))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def run_task(task):
    """task: dict(ckpt, mode, seeds, device). One env and one student per task."""
    import torch
    from v7.config import make_env
    from v7.learn.student_v7 import load_student as load      # A7: also widened (rbzk) students
    torch.set_num_threads(1)
    device = task.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    setup = task.get("setup")
    teacher = None
    if task.get("teacher"):                               # A1: the privileged teacher flies
        from v7.config import make_teacher
        teacher = make_teacher(task["teacher"], setup=setup)
    else:
        model, ck = load(task["ckpt"], device)
        from v7.config import check_ckpt_setup
        check_ckpt_setup(ck, setup, task["ckpt"])        # R1: a student flies in its own setup
    if setup is not None:
        env = make_env(setup=setup, renderer="egl", seed=7)
    else:
        env = make_env(student_rules=True, renderer="egl", seed=7,
                       gimbal_schedule=task.get("gimbal_schedule", "none"))
    rule = None
    if task.get("blind_climb"):
        from v7.envs.blind_climb_v7 import BlindClimb
        rule = BlindClimb()
    out = []
    try:
        for seed in task["seeds"]:
            obs, info0 = env.reset(seed=seed, options=dict(mode=task["mode"]))
            sp = info0.get("spawn") or {}
            psi0 = float(env.world.plat.psi)
            last_seen = 0
            if rule is not None:
                rule.reset()
            if teacher is not None:
                teacher.reset()
            hc, n, presses, blocks, p_max, seen, n_seen = None, 0, 0, 0, 0.0, 0, 0
            with torch.no_grad():
                while True:
                    if teacher is not None:
                        act, _ = teacher.act(env)
                        p_drop = 0.0
                    else:
                        act, hc, p_drop = model.act(obs, hc, device)
                    p_max = max(p_max, float(p_drop))
                    if rule is not None:
                        act = rule(env, act)
                    obs, _, term, trunc, info = env.step(act)
                    n += 1
                    presses += int(info.get("drop_requested", False))
                    blocks += int(bool(info.get("shield_veto")))
                    rt = info.get("reward_terms") or {}
                    if rt.get("seen") is not None:
                        seen += int(bool(rt["seen"]))
                        n_seen += 1
                        if rt["seen"]:
                            last_seen = n
                    if term or trunc:
                        break
            td = info.get("touchdown") or {}
            fc = info.get("first_contact") or {}
            tr = getattr(env.world, "_tr", None) or {}
            imp = td.get("impact")
            touch_imp = tr.get("impact_max")
            shin_ok = fc.get("kind") == "top"
            worst = max([x for x in (imp, touch_imp) if x is not None], default=None)
            st = env.world.true_state()
            rel = np.asarray(st["pos"]) - np.asarray(st["pad_center"])
            yaw0 = None if "yaw" not in sp else round(float(np.degrees(
                (float(sp["yaw"]) - psi0 + np.pi) % (2 * np.pi) - np.pi)), 1)
            out.append(dict(
                mode=task["mode"], seed=int(seed), outcome=info["outcome"], t=int(info["t"]),
                landed_by=td.get("reason"), impact=td.get("impact"),
                pad_v_start=round(float(info["pad"]["v_start"]), 3),
                pad_v_mean=round(float(info["pad"]["v_mean"]), 3),
                pad_v_max=round(float(info["pad"]["v_max"]), 3),
                presses=presses, blocks=blocks, p_drop_max=round(p_max, 3),
                seen=round(seen / max(n_seen, 1), 3),
                first=fc.get("kind"), first_s=fc.get("t_s"),
                touch_imp=None if touch_imp is None else round(float(touch_imp), 3),
                shin_ok=bool(shin_ok),
                shin_soft=bool(shin_ok and worst is not None and worst <= V_SOFT),
                h0=None if "H" not in sp else round(float(sp["H"]), 2), yaw0=yaw0,
                d0=None if "dx" not in sp else round(float(np.hypot(sp["dx"], sp["dy"])), 2),
                tries=info0.get("tries"),
                d_end=round(float(np.hypot(rel[0], rel[1])), 2), h_end=round(float(rel[2]), 2),
                blind_end_s=round((n - last_seen) / 10.0, 1)))
            if rule is not None:
                out[-1].update(rule.report())
            elif "climb" in info:
                out[-1].update(info["climb"])
    finally:
        env.close()
    return out


def _line(name, sub):
    k = sum(r["outcome"] == "success" for r in sub)
    lo, hi = wilson(k, len(sub))
    fails = Counter(r["outcome"] for r in sub if r["outcome"] != "success")
    return (f"{name:10s} {k:4d}/{len(sub):<4d} {100 * k / max(len(sub), 1):5.1f} % "
            f"({100 * lo:5.1f} to {100 * hi:5.1f})  {dict(fails)}")


def _pct(sub, key):
    k = sum(bool(r.get(key)) for r in sub)
    lo, hi = wilson(k, len(sub))
    return f"{k:4d} {100 * k / max(len(sub), 1):5.1f} % ({100 * lo:4.1f}-{100 * hi:5.1f})"


def _modes(recs):
    from v7.envs.platform_v7 import TEST_MODES
    return [m for m in (*PATHS, *TEST_MODES) if any(r["mode"] == m for r in recs)]


def three_rules(recs):
    """A1: Shin et al.'s rule (first contact on the pad top), + soft (<= 1 m/s), ours."""
    lines = ["three rules: Shin = first contact on the pad top (their success);"
             " Shin+soft = and impact <= 1 m/s; ours = strict referee",
             f"{'':14s} {'n':>4s}  {'Shin':>24s}  {'Shin+soft':>24s}  {'ours':>24s}"]
    for m in _modes(recs) + ["ALL"]:
        sub = recs if m == "ALL" else [r for r in recs if r["mode"] == m]
        ok = [{**r, "ours": r["outcome"] == "success"} for r in sub]
        lines.append(f"{m:14s} {len(sub):4d}  {_pct(ok, 'shin_ok'):>24s}  "
                     f"{_pct(ok, 'shin_soft'):>24s}  {_pct(ok, 'ours'):>24s}")
    firsts = Counter(str(r.get("first")) for r in recs)
    lines.append(f"first contact: {dict(firsts)}")
    return lines


def start_table(recs):
    """Check 2: lost / timeout / safe by start height and start yaw."""
    lines = ["by start (Check 2):  n   safe  lost  timeout   (lost: median blind at end, s)"]
    def row(name, sub):
        lost = [r for r in sub if r["outcome"] == "lost"]
        bl = np.median([r["blind_end_s"] for r in lost]) if lost else float("nan")
        return (f"  {name:16s} {len(sub):4d} {sum(r['outcome'] == 'success' for r in sub):5d} "
                f"{len(lost):5d} {sum(r['outcome'] == 'timeout' for r in sub):7d}   ({bl:.1f})")
    for lo, hi in ((0, 4), (4, 6), (6, 9)):
        sub = [r for r in recs if lo <= r["h0"] < hi]
        if sub:
            lines.append(row(f"height {lo}-{hi} m", sub))
    for lo, hi in ((0, 20), (20, 40), (40, 61)):
        sub = [r for r in recs if r["yaw0"] is not None and lo <= abs(r["yaw0"]) < hi]
        if sub:
            lines.append(row(f"|yaw| {lo}-{min(hi, 60)} deg", sub))
    for lo, hi in ((0, 3), (3, 6), (6, 9)):
        sub = [r for r in recs if lo <= r["pad_v_start"] < hi]
        if sub:
            lines.append(row(f"pad start {lo}-{hi}", sub))
    return lines


def summarize(recs, title=""):
    lines = [f"=== {title} ({len(recs)} flights) ===",
             f"{'':10s} {'safe':>9s} {'':>7s} {'95% interval':>16s}  failures"]
    for m in _modes(recs):
        sub = [r for r in recs if r["mode"] == m]
        if sub:
            lines.append(_line(m[:10], sub))
    lines.append(_line("ALL", recs))
    lines.append("by pad top speed:")
    for a, b in BANDS:
        sub = [r for r in recs if a <= r["pad_v_max"] < b]
        if sub:
            lines.append(_line(f"{a:g}-{min(b, 9):g} m/s", sub))
    ok = [r for r in recs if r["outcome"] == "success"]
    lb = Counter(r["landed_by"] for r in recs if r["landed_by"])
    lines.append(f"landed by: {dict(lb)}  (drop = motors cut by the student's drop)")
    imp = [r["impact"] for r in ok if r["impact"] is not None]
    if imp:
        lines.append(f"impact of safe landings: mean {np.mean(imp):.2f}, max {np.max(imp):.2f} m/s")
    lines.append(f"drop presses {sum(r['presses'] for r in recs)}, shield blocks "
                 f"{sum(r['blocks'] for r in recs)}; flights with a press "
                 f"{sum(r['presses'] > 0 for r in recs)}")
    if any("climb_on" in r for r in recs):
        lines.append(f"blind-climb rule: on in {sum(r.get('climb_on', 0) > 0 for r in recs)} flights "
                     f"({sum(r.get('climb_on', 0) for r in recs)} times, {sum(r.get('climb_steps', 0) for r in recs)} "
                     f"decisions); drop presses removed {sum(r.get('climb_drop_blocked', 0) for r in recs)}")
    lines.append(f"marker seen: {100 * np.mean([r['seen'] for r in recs]):.0f} % of steps; "
                 f"flight time median {np.median([r['t'] for r in recs]) / 10:.1f} s")
    if all("shin_ok" in r for r in recs):
        lines += three_rules(recs)
    if all(r.get("h0") is not None for r in recs):
        lines += start_table(recs)
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="student checkpoint (or --teacher)")
    ap.add_argument("--teacher", default=None, help="A1: fly the privileged teacher (view)")
    ap.add_argument("--suite", default="ours", choices=("ours", "shin"),
                    help="A1: ours = our 4 paths; shin = Shin et al.'s scenarios (test only)")
    ap.add_argument("--n", type=int, default=100, help="flights per path")
    ap.add_argument("--paths", nargs="+", default=None)
    ap.add_argument("--seed0", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="file name without extension")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--gimbal-schedule", default="none",
                    help="S4g: gimbal tilt by height (h3to6 = 60 deg below 3 m, 45 deg above 6 m)")
    ap.add_argument("--blind-climb", action="store_true",
                    help="F1: blind 0.5 s after a low (< 1 m) reading -> climb 1 m/s until seen or 3 m")
    ap.add_argument("--setup", default=None, help="R1: rb = the rebuild setup (v7.config.SETUPS)")
    a = ap.parse_args(argv)
    from v7.envs.platform_v7 import ALL_MODES, TEST_MODES
    assert (a.ckpt is None) != (a.teacher is None), "give --ckpt or --teacher (one of them)"
    if a.paths is None:
        a.paths = list(TEST_MODES if a.suite == "shin" else PATHS)
    for m in a.paths:
        assert m in ALL_MODES, m
        assert (m in TEST_MODES) == (a.suite == "shin"), f"path {m} is not in suite {a.suite}"
    if a.seed0 is None:
        a.seed0 = SHIN_SEED0 if a.suite == "shin" else SEED0
    if a.setup is not None:
        from v7.config import SETUPS
        assert a.setup in SETUPS, a.setup
        assert not a.blind_climb and a.gimbal_schedule == "none", \
            "--setup fixes the camera and the rule: no --blind-climb / --gimbal-schedule"
    gs = "" if a.gimbal_schedule == "none" else f"_g{a.gimbal_schedule}"
    gs += "_bc" if a.blind_climb else ""
    gs += f"_{a.setup}" if a.setup else ""
    gs += "_shin" if a.suite == "shin" else ""
    gs += f"_s{a.seed0}" if a.seed0 not in (SEED0, SHIN_SEED0) else ""
    if a.teacher:
        who = f"teacher {a.teacher}"
        base = a.out or os.path.join("v7", "results", "teacher_eval", f"dev_teacher_{a.teacher}_{a.n}{gs}")
    else:
        who = a.ckpt
        stem = os.path.splitext(os.path.basename(a.ckpt))[0]
        base = a.out or os.path.join(os.path.dirname(a.ckpt), f"dev_{stem}_{a.n}{gs}")
    if os.path.dirname(base):
        os.makedirs(os.path.dirname(base), exist_ok=True)
    title = f"{who}, dev seeds {a.seed0}+, student rules" + (
        ", SHIN SUITE (test only)" if a.suite == "shin" else "") + (
        f", gimbal schedule {a.gimbal_schedule}" if a.gimbal_schedule != "none" else "") + (
        ", blind-climb rule" if a.blind_climb else "") + (f", SETUP {a.setup}" if a.setup else "")
    if a.summary_only:
        recs = [json.loads(x) for x in open(base + ".jsonl")]
        print(summarize(recs, title))
        return recs
    if a.ckpt is not None:
        import torch
        from v7.config import check_ckpt_setup
        check_ckpt_setup(torch.load(a.ckpt, map_location="cpu", weights_only=False), a.setup,
                         a.ckpt)                              # R1: before any worker starts
    seeds = [a.seed0 + i for i in range(a.n)]
    tasks = [dict(ckpt=a.ckpt, teacher=a.teacher, mode=m, seeds=seeds[i:i + CHUNK], device=a.device,
                  gimbal_schedule=a.gimbal_schedule, blind_climb=a.blind_climb, setup=a.setup)
             for m in a.paths for i in range(0, len(seeds), CHUNK)]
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
    table = summarize(recs, title)
    open(base + ".txt", "w").write(table + "\n")
    print(table, flush=True)
    print(f"[dev] done in {(time.time() - t0) / 60:.1f} min -> {base}.txt", flush=True)
    return recs


if __name__ == "__main__":
    main(sys.argv[1:])
