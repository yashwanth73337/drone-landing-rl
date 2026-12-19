# V8 final test results (fresh seeds, run once on 10 Dec 2026)

Computed from v8/results/final/<model>_<ours|shin>_500.jsonl (14 files; every model flew the same flights).
Our 4 paths: seeds 40000 to 40499, 500 flights per path (2000), 60 s limit; '30 s' counts a landing only if the
motors were cut within 30 s (the drone never sees the clock, so the first 30 s are the same flights).
Shin suite: seeds 41000 to 41499, 500 flights per path (3000), Shin's 30 s limit and start rule.
Rules: STRICT = our referee (impact <= 1 m/s, no tip-over, no slide-off, still on the pad 2 s later).
SHIN = Shin et al.'s success (first contact on the pad top). SHIN+SOFT = and that contact <= 1 m/s.
Numbers are % safe with Wilson 95 % intervals in brackets; 3-seed means show [lowest-highest seed].

## Table 1. Main results

| Model | Ours strict 60 s | Ours strict 30 s | Ours SHIN rule | Shin suite strict | Shin suite SHIN rule | Shin suite SHIN+SOFT |
|---|---|---|---|---|---|---|
| **PPO-c, mean of 3 seeds** | **97.3 [96.8-97.5]** | **95.9 [95.5-96.1]** | **98.6 [98.3-98.8]** | **79.6 [77.7-81.3]** | **99.6 [99.5-99.7]** | **99.4 [99.3-99.5]** |
| PPO-c seed 0 | 97.5 (96.7-98.1) | 96.0 (95.0-96.8) | 98.7 (98.0-99.1) | 79.8 (78.4-81.2) | 99.6 (99.3-99.8) | 99.5 (99.1-99.7) |
| PPO-c seed 1 | 97.5 (96.7-98.1) | 96.1 (95.2-96.9) | 98.8 (98.2-99.2) | 77.7 (76.1-79.1) | 99.7 (99.5-99.9) | 99.5 (99.2-99.7) |
| PPO-c seed 2 | 96.8 (95.9-97.5) | 95.5 (94.6-96.4) | 98.3 (97.6-98.8) | 81.3 (79.8-82.6) | 99.5 (99.2-99.7) | 99.3 (98.9-99.5) |
| Round 10 (DAgger, before PPO) | 97.2 (96.4-97.9) | 93.8 (92.7-94.8) | 98.2 (97.5-98.7) | 68.3 (66.6-69.9) | 99.3 (99.0-99.6) | 99.1 (98.7-99.4) |
| Teacher v8kfa (privileged) | 99.3 (98.8-99.6) | 97.6 (96.8-98.2) | 99.6 (99.2-99.8) | 65.8 (64.0-67.4) | 91.8 (90.8-92.8) | 91.8 (90.8-92.8) |
| PID-true (true pad state) | 79.9 (78.1-81.6) | 72.7 (70.7-74.6) | 84.8 (83.2-86.3) | 52.8 (51.0-54.6) | 70.3 (68.6-71.9) | 70.3 (68.6-71.9) |
| PID-cam (camera, fair baseline) | 53.8 (51.6-56.0) | 50.5 (48.3-52.7) | 58.7 (56.5-60.8) | 37.2 (35.5-39.0) | 42.2 (40.5-44.0) | 42.2 (40.5-44.0) |

## Table 2. Shin et al.'s scenarios, per scenario (our rebuild in our simulator; their numbers from their paper)

Shin et al.: random walk from their Table IV (10,000 episodes; full method / ArUco-marker variant); the other
five from their Table V (1000 episodes each, single policy, simulation). Their boat scenario is not rebuilt (our pad is flat).

| Scenario | Shin et al. (SHIN rule) | PPO-c SHIN rule, 3-seed mean | PPO-c STRICT, 3-seed mean | Round 10 STRICT | Teacher STRICT | PID-true STRICT | PID-cam STRICT | PID-cam SHIN rule |
|---|---|---|---|---|---|---|---|---|
| random walk | 97.0 (full) / 91.0 (ArUco) | 99.3 [99.0-99.6] | 72.8 [70.4-75.6] | 58.8 | 67.2 | 54.4 | 23.0 | 30.4 |
| straight 8 m/s | 98.8 | 99.2 [99.0-99.6] | 99.2 [99.0-99.6] | 99.6 | 99.8 | 98.0 | 36.4 | 36.4 |
| speed wave | 79.1 | 99.7 [99.4-100.0] | 33.8 [24.6-40.0] | 42.8 | 23.6 | 0.0 | 0.0 | 0.0 |
| circle | 79.6 | 100.0 [100.0-100.0] | 93.7 [92.6-95.2] | 50.2 | 97.4 | 36.2 | 71.4 | 80.4 |
| zigzag | 69.7 | 99.5 [99.4-99.8] | 78.8 [76.4-81.4] | 58.2 | 6.6 | 28.2 | 26.4 | 40.0 |
| U-turn | 55.0 | 100.0 [100.0-100.0] | 99.2 [98.8-99.6] | 100.0 | 100.0 | 100.0 | 66.2 | 66.2 |
| all six | | 99.6 [99.5-99.7] | 79.6 [77.7-81.3] | 68.3 | 65.8 | 52.8 | 37.2 | 42.2 |

## Table 3. Our 4 paths, per path, STRICT (60 s)

| Path | PPO-c 3-seed mean | Round 10 | Teacher | PID-true | PID-cam |
|---|---|---|---|---|---|
| random | 97.7 [97.2-98.2] | 97.8 | 99.4 | 96.4 | 71.6 |
| straight | 97.9 [97.2-98.6] | 97.0 | 99.0 | 99.8 | 77.6 |
| wave | 96.1 [95.6-96.6] | 97.2 | 99.0 | 24.8 | 21.2 |
| corners | 97.4 [96.8-97.8] | 97.0 | 99.8 | 98.6 | 44.8 |

## Table 4. Paired tests (McNemar, exact), STRICT rule, same flights

'only A' = flights safe for A but not for B. With many tests, read p against a stricter threshold.

| A | B | Suite | A safe | B safe | only A | only B | p |
|---|---|---|---|---|---|---|---|
| ppo_c_s0 | r10 | ours | 1950 | 1945 | 37 | 32 | 0.630 |
| ppo_c_s0 | r10 | shin | 2395 | 2048 | 617 | 270 | < 1e-10 |
| ppo_c_s0 | teacher | ours | 1950 | 1986 | 10 | 46 | 1.2e-06 |
| ppo_c_s0 | teacher | shin | 2395 | 1973 | 626 | 204 | < 1e-10 |
| ppo_c_s0 | pid_cam | ours | 1950 | 1076 | 884 | 10 | < 1e-10 |
| ppo_c_s0 | pid_cam | shin | 2395 | 1117 | 1351 | 73 | < 1e-10 |
| ppo_c_s0 | pid_true | ours | 1950 | 1598 | 387 | 35 | < 1e-10 |
| ppo_c_s0 | pid_true | shin | 2395 | 1584 | 907 | 96 | < 1e-10 |
| ppo_c_s1 | r10 | ours | 1950 | 1945 | 43 | 38 | 0.657 |
| ppo_c_s1 | r10 | shin | 2330 | 2048 | 586 | 304 | < 1e-10 |
| ppo_c_s1 | teacher | ours | 1950 | 1986 | 12 | 48 | 3.2e-06 |
| ppo_c_s1 | teacher | shin | 2330 | 1973 | 552 | 195 | < 1e-10 |
| ppo_c_s1 | pid_cam | ours | 1950 | 1076 | 890 | 16 | < 1e-10 |
| ppo_c_s1 | pid_cam | shin | 2330 | 1117 | 1278 | 65 | < 1e-10 |
| ppo_c_s1 | pid_true | ours | 1950 | 1598 | 386 | 34 | < 1e-10 |
| ppo_c_s1 | pid_true | shin | 2330 | 1584 | 850 | 104 | < 1e-10 |
| ppo_c_s2 | r10 | ours | 1936 | 1945 | 34 | 43 | 0.362 |
| ppo_c_s2 | r10 | shin | 2438 | 2048 | 636 | 246 | < 1e-10 |
| ppo_c_s2 | teacher | ours | 1936 | 1986 | 9 | 59 | 3.9e-10 |
| ppo_c_s2 | teacher | shin | 2438 | 1973 | 635 | 170 | < 1e-10 |
| ppo_c_s2 | pid_cam | ours | 1936 | 1076 | 876 | 16 | < 1e-10 |
| ppo_c_s2 | pid_cam | shin | 2438 | 1117 | 1391 | 70 | < 1e-10 |
| ppo_c_s2 | pid_true | ours | 1936 | 1598 | 386 | 48 | < 1e-10 |
| ppo_c_s2 | pid_true | shin | 2438 | 1584 | 944 | 90 | < 1e-10 |

Per Shin scenario, PPO-c seed 0 vs Round 10 (STRICT):

| Scenario | PPO-c s0 | Round 10 | only PPO-c | only R10 | p |
|---|---|---|---|---|---|
| random walk | 352 | 294 | 118 | 60 | 1.6e-05 |
| straight 8 m/s | 495 | 498 | 2 | 5 | 0.453 |
| speed wave | 184 | 214 | 101 | 131 | 0.057 |
| circle | 463 | 251 | 228 | 16 | < 1e-10 |
| zigzag | 407 | 291 | 168 | 52 | < 1e-10 |
| U-turn | 494 | 500 | 0 | 6 | 0.031 |

## Table 5. Failures (counts; PPO-c = 3 seeds together)

Our 4 paths (2000 flights per model; PPO-c 6000):

| Model | lost | timeout | tip_over | slide_off | not_still | crash_platform | crash_ground | hard_landing | flip |
|---|---|---|---|---|---|---|---|---|---|
| PPO-c (3 seeds) | 83 | 6 | 73 | 0 | 2 | 0 | 0 | 0 | 0 |
| Round 10 (DAgger, before PPO) | 35 | 6 | 11 | 0 | 2 | 0 | 0 | 1 | 0 |
| Teacher v8kfa (privileged) | 3 | 6 | 4 | 0 | 1 | 0 | 0 | 0 | 0 |
| PID-true (true pad state) | 1 | 359 | 41 | 0 | 1 | 0 | 0 | 0 | 0 |
| PID-cam (camera, fair baseline) | 717 | 159 | 46 | 0 | 0 | 0 | 2 | 0 | 0 |

Shin suite (3000 flights per model; PPO-c 9000):

| Model | lost | timeout | tip_over | slide_off | not_still | crash_platform | crash_ground | hard_landing | flip |
|---|---|---|---|---|---|---|---|---|---|
| PPO-c (3 seeds) | 46 | 865 | 682 | 76 | 30 | 120 | 18 | 0 | 0 |
| Round 10 (DAgger, before PPO) | 18 | 717 | 119 | 34 | 4 | 54 | 5 | 1 | 0 |
| Teacher v8kfa (privileged) | 1 | 840 | 134 | 5 | 9 | 38 | 0 | 0 | 0 |
| PID-true (true pad state) | 0 | 1172 | 239 | 0 | 4 | 1 | 0 | 0 | 0 |
| PID-cam (camera, fair baseline) | 1501 | 282 | 89 | 0 | 2 | 2 | 7 | 0 | 0 |

## Table 6. Touching the pad is not landing safely (Shin suite, PPO-c 3 seeds together)

Flights that count as success under Shin's rule, by what our strict referee says:

| Scenario | SHIN-rule successes | of them strict-safe | timeout after touching | tip-over | slide-off / not still | crash on pad | other |
|---|---|---|---|---|---|---|---|
| random walk | 1489 | 1092 | 117 | 126 | 49 | 74 | 31 |
| straight 8 m/s | 1488 | 1488 | 0 | 0 | 0 | 0 | 0 |
| speed wave | 1496 | 507 | 695 | 287 | 1 | 4 | 2 |
| circle | 1500 | 1406 | 8 | 86 | 0 | 0 | 0 |
| zigzag | 1493 | 1182 | 43 | 171 | 56 | 32 | 9 |
| U-turn | 1500 | 1488 | 0 | 12 | 0 | 0 | 0 |
| all six | 8966 | 7163 | 863 | 682 | 106 | 110 | 42 |

Impact speed of PPO-c's strict-safe landings (both suites, 3 seeds, n = 12999): median 0.28 m/s, 95th percentile 0.65 m/s, highest 0.82 m/s (limit 1.0).
