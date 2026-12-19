"""Tune the PID baseline on OUR dev flights only (10 Dec 2026; rule fixed before tuning).

Rule: PID-cam flies each setting of the grid KP {0.5, 1, 2} x VD {0.3, 0.6} on our 4 paths,
25 flights per path (dev seeds 30000+; the same flights for every setting). The chosen setting
has the most safe flights (strict referee); ties -> lower KP, then lower VD. PID-true uses the
same setting (an upper bound for this design, not tuned on its own). Shin's paths and the final
seeds are never used here.

Run (repo root, ~15 min):  python -m v8.scripts.tune_pid_v8 --workers 4
Output: v8/results/pid_tune/dev_teacher_pid_cam_kp<k>_vd<v>_25_v8.txt/.jsonl per setting and
v8/results/pid_tune/choice.txt (table + chosen setting).
"""
import argparse
import os
import re
import sys

OUT = os.path.join("v8", "results", "pid_tune")
KPS = (0.5, 1.0, 2.0)
VDS = (0.3, 0.6)


def name(kp, vd):
    return f"pid_cam_kp{kp:g}_vd{vd:g}"


def safe_of(txt_path):
    for line in open(txt_path):
        m = re.match(r"^ALL\s+(\d+)/(\d+)", line)
        if m:
            return int(m.group(1)), int(m.group(2))
    raise ValueError(f"no ALL line in {txt_path}")


def choose(results):
    """results: {(kp, vd): safe}. Most safe; ties -> lower kp, then lower vd."""
    return min(results, key=lambda k: (-results[k], k[0], k[1]))


def main(argv=None):
    from v8.scripts import eval_v8 as EV8
    ap = argparse.ArgumentParser()
    ap.add_argument("--kps", type=float, nargs="+", default=list(KPS))
    ap.add_argument("--vds", type=float, nargs="+", default=list(VDS))
    ap.add_argument("--n", type=int, default=25, help="flights per path (our 4 paths)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res, lines = {}, []
    for kp in a.kps:
        for vd in a.vds:
            base = os.path.join(a.out, f"dev_teacher_{name(kp, vd)}_{a.n}_v8")
            if not os.path.exists(base + ".txt"):
                EV8.main(["--teacher", name(kp, vd), "--n", str(a.n), "--workers", str(a.workers), "--out", base])
            k, n = safe_of(base + ".txt")
            res[(kp, vd)] = k
            lines.append(f"{name(kp, vd):24s} {k:4d}/{n}")
            print(f"[tune] {lines[-1]}", flush=True)
    kp, vd = choose(res)
    txt = "\n".join(["PID-cam tuning on our dev flights (seeds 30000+, %d per path); rule: most safe, "
                     "ties -> lower KP, then lower VD" % a.n] + lines +
                    [f"CHOSEN: KP {kp:g}, VD {vd:g} -> final names {name(kp, vd)} and "
                     f"{name(kp, vd).replace('pid_cam', 'pid_true')}"])
    open(os.path.join(a.out, "choice.txt"), "w").write(txt + "\n")
    print(txt, flush=True)
    return kp, vd


if __name__ == "__main__":
    main(sys.argv[1:])
