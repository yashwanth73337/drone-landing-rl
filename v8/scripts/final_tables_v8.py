"""V8 final-test tables (11 Dec 2026, READ-ONLY): reads v8/results/final/<model>_<ours|shin>_500.jsonl
(the 14 files of v8/scripts/final_test_v8.sh) and writes the paper tables as markdown.
Run (repo root):  python -m v8.scripts.final_tables_v8 [folder] [out.md]
Default: folder v8/results/final, out v8/results/final/V8_FINAL_TABLES.md
"""
import os
import sys
import json, math, collections
FOLDER = sys.argv[1] if len(sys.argv) > 1 else os.path.join("v8", "results", "final")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(FOLDER, "V8_FINAL_TABLES.md")
from math import comb
M = [("ppo_c_s0","PPO-c seed 0"),("ppo_c_s1","PPO-c seed 1"),("ppo_c_s2","PPO-c seed 2"),
     ("r10","Round 10 (DAgger, before PPO)"),("teacher","Teacher v8kfa (privileged)"),
     ("pid_true","PID-true (true pad state)"),("pid_cam","PID-cam (camera, fair baseline)")]
OURS = ["random","straight","wave","corners"]
SHIN = ["shin_rw","shin_straight","shin_wave","shin_circle","shin_zigzag","shin_uturn"]
SHIN_NAME = dict(shin_rw="random walk", shin_straight="straight 8 m/s", shin_wave="speed wave",
                 shin_circle="circle", shin_zigzag="zigzag", shin_uturn="U-turn")
SHIN_PAPER = dict(shin_rw="97.0 (full) / 91.0 (ArUco)", shin_straight="98.8", shin_wave="79.1",
                  shin_circle="79.6", shin_zigzag="69.7", shin_uturn="55.0")
D = {}
for k,_ in M:
    for s in ("ours","shin"):
        D[k,s] = {(r["mode"], r["seed"]): r for r in map(json.loads, open(os.path.join(FOLDER, f"{k}_{s}_500.jsonl")))}
strict = lambda r: r["outcome"] == "success"
strict30 = lambda r: r["outcome"] == "success" and r["t"] <= 300
shin = lambda r: bool(r["shin_ok"])
shin30 = lambda r: bool(r["shin_ok"]) and r["first_s"] is not None and r["first_s"] <= 30.0
soft = lambda r: bool(r["shin_soft"])

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return 100*(c-h), 100*(c+h)
def cnt(k, s, f, paths=None):
    rows = [r for (m,_), r in D[k,s].items() if paths is None or m in paths]
    return sum(f(r) for r in rows), len(rows)
def pct(k, s, f, paths=None, ci=True):
    a, n = cnt(k, s, f, paths); lo, hi = wilson(a, n)
    return f"{100*a/n:.1f}" + (f" ({lo:.1f}-{hi:.1f})" if ci else "")
def mean3(s, f, paths=None):
    v = [100*cnt(k, s, f, paths)[0]/cnt(k, s, f, paths)[1] for k in ("ppo_c_s0","ppo_c_s1","ppo_c_s2")]
    return f"{sum(v)/3:.1f} [{min(v):.1f}-{max(v):.1f}]"
def mcnemar(a, b, s, f=strict, paths=None):
    keys = [x for x in D[a,s] if paths is None or x[0] in paths]
    oa = sum(f(D[a,s][x]) and not f(D[b,s][x]) for x in keys)
    ob = sum(f(D[b,s][x]) and not f(D[a,s][x]) for x in keys)
    n = oa + ob
    if n == 0: return oa, ob, 1.0
    k = min(oa, ob)
    p = min(1.0, 2*sum(comb(n, i) for i in range(k+1)) / 2**n)
    return oa, ob, p
fp = lambda p: "< 1e-10" if p < 1e-10 else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")

L = []
P = L.append
P("# V8 final test results (fresh seeds, run once on 10 Dec 2026)")
P("")
P("Computed from v8/results/final/<model>_<ours|shin>_500.jsonl (14 files; every model flew the same flights).")
P("Our 4 paths: seeds 40000 to 40499, 500 flights per path (2000), 60 s limit; '30 s' counts a landing only if the")
P("motors were cut within 30 s (the drone never sees the clock, so the first 30 s are the same flights).")
P("Shin suite: seeds 41000 to 41499, 500 flights per path (3000), Shin's 30 s limit and start rule.")
P("Rules: STRICT = our referee (impact <= 1 m/s, no tip-over, no slide-off, still on the pad 2 s later).")
P("SHIN = Shin et al.'s success (first contact on the pad top). SHIN+SOFT = and that contact <= 1 m/s.")
P("Numbers are % safe with Wilson 95 % intervals in brackets; 3-seed means show [lowest-highest seed].")
P("")
P("## Table 1. Main results")
P("")
P("| Model | Ours strict 60 s | Ours strict 30 s | Ours SHIN rule | Shin suite strict | Shin suite SHIN rule | Shin suite SHIN+SOFT |")
P("|---|---|---|---|---|---|---|")
P(f"| **PPO-c, mean of 3 seeds** | **{mean3('ours',strict)}** | **{mean3('ours',strict30)}** | **{mean3('ours',shin)}** | **{mean3('shin',strict)}** | **{mean3('shin',shin)}** | **{mean3('shin',soft)}** |")
for k, name in M:
    P(f"| {name} | {pct(k,'ours',strict)} | {pct(k,'ours',strict30)} | {pct(k,'ours',shin)} | {pct(k,'shin',strict)} | {pct(k,'shin',shin)} | {pct(k,'shin',soft)} |")
P("")
P("## Table 2. Shin et al.'s scenarios, per scenario (our rebuild in our simulator; their numbers from their paper)")
P("")
P("Shin et al.: random walk from their Table IV (10,000 episodes; full method / ArUco-marker variant); the other")
P("five from their Table V (1000 episodes each, single policy, simulation). Their boat scenario is not rebuilt (our pad is flat).")
P("")
P("| Scenario | Shin et al. (SHIN rule) | PPO-c SHIN rule, 3-seed mean | PPO-c STRICT, 3-seed mean | Round 10 STRICT | Teacher STRICT | PID-true STRICT | PID-cam STRICT | PID-cam SHIN rule |")
P("|---|---|---|---|---|---|---|---|---|")
for m in SHIN:
    P(f"| {SHIN_NAME[m]} | {SHIN_PAPER[m]} | {mean3('shin',shin,[m])} | {mean3('shin',strict,[m])} | {pct('r10','shin',strict,[m],False)} | {pct('teacher','shin',strict,[m],False)} | {pct('pid_true','shin',strict,[m],False)} | {pct('pid_cam','shin',strict,[m],False)} | {pct('pid_cam','shin',shin,[m],False)} |")
P(f"| all six | | {mean3('shin',shin)} | {mean3('shin',strict)} | {pct('r10','shin',strict,None,False)} | {pct('teacher','shin',strict,None,False)} | {pct('pid_true','shin',strict,None,False)} | {pct('pid_cam','shin',strict,None,False)} | {pct('pid_cam','shin',shin,None,False)} |")
P("")
P("## Table 3. Our 4 paths, per path, STRICT (60 s)")
P("")
P("| Path | PPO-c 3-seed mean | Round 10 | Teacher | PID-true | PID-cam |")
P("|---|---|---|---|---|---|")
for m in OURS:
    P(f"| {m} | {mean3('ours',strict,[m])} | {pct('r10','ours',strict,[m],False)} | {pct('teacher','ours',strict,[m],False)} | {pct('pid_true','ours',strict,[m],False)} | {pct('pid_cam','ours',strict,[m],False)} |")
P("")
P("## Table 4. Paired tests (McNemar, exact), STRICT rule, same flights")
P("")
P("'only A' = flights safe for A but not for B. With many tests, read p against a stricter threshold.")
P("")
P("| A | B | Suite | A safe | B safe | only A | only B | p |")
P("|---|---|---|---|---|---|---|---|")
for a in ("ppo_c_s0","ppo_c_s1","ppo_c_s2"):
    for b in ("r10","teacher","pid_cam","pid_true"):
        for s in ("ours","shin"):
            oa, ob, p = mcnemar(a, b, s)
            P(f"| {a} | {b} | {s} | {cnt(a,s,strict)[0]} | {cnt(b,s,strict)[0]} | {oa} | {ob} | {fp(p)} |")
P("")
P("Per Shin scenario, PPO-c seed 0 vs Round 10 (STRICT):")
P("")
P("| Scenario | PPO-c s0 | Round 10 | only PPO-c | only R10 | p |")
P("|---|---|---|---|---|---|")
for m in SHIN:
    oa, ob, p = mcnemar("ppo_c_s0", "r10", "shin", strict, [m])
    P(f"| {SHIN_NAME[m]} | {cnt('ppo_c_s0','shin',strict,[m])[0]} | {cnt('r10','shin',strict,[m])[0]} | {oa} | {ob} | {fp(p)} |")
P("")
P("## Table 5. Failures (counts; PPO-c = 3 seeds together)")
P("")
outs = ["lost","timeout","tip_over","slide_off","not_still","crash_platform","crash_ground","hard_landing","flip"]
for s, n in (("ours", 2000), ("shin", 3000)):
    P(f"{'Our 4 paths' if s=='ours' else 'Shin suite'} ({n} flights per model; PPO-c {3*n}):")
    P("")
    P("| Model | " + " | ".join(outs) + " |")
    P("|---|" + "---|"*len(outs))
    groups = [("PPO-c (3 seeds)", ("ppo_c_s0","ppo_c_s1","ppo_c_s2"))] + [(nm, (k,)) for k, nm in M[3:]]
    for nm, ks in groups:
        c = collections.Counter(r["outcome"] for k in ks for r in D[k,s].values())
        P(f"| {nm} | " + " | ".join(str(c.get(o,0)) for o in outs) + " |")
    P("")
P("## Table 6. Touching the pad is not landing safely (Shin suite, PPO-c 3 seeds together)")
P("")
P("Flights that count as success under Shin's rule, by what our strict referee says:")
P("")
P("| Scenario | SHIN-rule successes | of them strict-safe | timeout after touching | tip-over | slide-off / not still | crash on pad | other |")
P("|---|---|---|---|---|---|---|---|")
for m in SHIN + [None]:
    rows = [r for k in ("ppo_c_s0","ppo_c_s1","ppo_c_s2") for (mm,_), r in D[k,"shin"].items() if (m is None or mm == m) and shin(r)]
    c = collections.Counter(r["outcome"] for r in rows)
    other = len(rows) - c["success"] - c["timeout"] - c["tip_over"] - c["slide_off"] - c["not_still"] - c["crash_platform"]
    P(f"| {SHIN_NAME[m] if m else 'all six'} | {len(rows)} | {c['success']} | {c['timeout']} | {c['tip_over']} | {c['slide_off']+c['not_still']} | {c['crash_platform']} | {other} |")
P("")
imp = [r["impact"] for k in ("ppo_c_s0","ppo_c_s1","ppo_c_s2") for s in ("ours","shin") for r in D[k,s].values() if strict(r) and r["impact"] is not None]
imp.sort()
P(f"Impact speed of PPO-c's strict-safe landings (both suites, 3 seeds, n = {len(imp)}): median {imp[len(imp)//2]:.2f} m/s, "
  f"95th percentile {imp[int(0.95*len(imp))]:.2f} m/s, highest {imp[-1]:.2f} m/s (limit 1.0).")
open(OUT, "w").write("\n".join(L) + "\n")
print(f"wrote {OUT}")
