"""V8: paired comparison of two dev result files (eval_student_v7 .jsonl), keyed by (mode, seed).

python -m v8.scripts.pair_v8 <old.jsonl> <new.jsonl> [--paths shin_circle shin_zigzag shin_rw]

Prints, for the chosen paths together (default: every path in both files): safe flights of each,
flights safe only in old / only in new, and the exact two-sided McNemar p-value. "Safe" = the
strict referee's outcome "success".
"""
import argparse
import json
from math import comb


def mcnemar_p(only_old, only_new):
    """Exact two-sided McNemar (binomial test on the discordant flights)."""
    n = only_old + only_new
    if n == 0:
        return 1.0
    k = min(only_old, only_new)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(path):
    return {(r["mode"], int(r["seed"])): r["outcome"] == "success"
            for r in (json.loads(x) for x in open(path) if x.strip())}


def compare(old, new, paths=None):
    keys = sorted(k for k in old if k in new and (paths is None or k[0] in paths))
    only_old = sum(old[k] and not new[k] for k in keys)
    only_new = sum(new[k] and not old[k] for k in keys)
    return dict(n=len(keys), old=sum(old[k] for k in keys), new=sum(new[k] for k in keys),
                only_old=only_old, only_new=only_new, p=mcnemar_p(only_old, only_new))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--paths", nargs="+", default=None)
    a = ap.parse_args(argv)
    r = compare(load(a.old), load(a.new), a.paths)
    which = "all paths" if a.paths is None else " + ".join(a.paths)
    print(f"{which}: {r['n']} paired flights | old safe {r['old']} | new safe {r['new']} | "
          f"only old {r['only_old']} | only new {r['only_new']} | McNemar p = {r['p']:.3g}")
    return r


if __name__ == "__main__":
    main()
