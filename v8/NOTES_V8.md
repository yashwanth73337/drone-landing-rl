# V8 notes: full restart from teacher demonstrations, with the filter inputs

Started 6 Dec 2026 (his choice "A...v8" after A7). Read `PROJECT_STATUS.md` first; the V7 history
is in `v7/NOTES_V7.md`. **How to add notes:** new dated entry at the END of section 4.

---

## 1. Why V8

- V7 seed 0 reached: our dev 78 % strict (A4), Shin suite 81.5 % under Shin's rule (A6).
- The remaining failures are landing precision (slides, tip-overs, side crashes). Failed
  landings arrive with ~0.8 m/s horizontal speed mismatch, safe ones ~0.5 m/s; the privileged
  teacher lands with ~0.1 m/s.
- The drone's own marker reading + a Kalman filter (PadKF) knows the relative speed to ~0.15 m/s
  near the pad. The V7 student never saw it; adding it in a PPO stage (A7) did not work (PPO too
  slow to learn new inputs: the new layer's largest weight 0.0027).
- V8 rebuilds the student so that it learns from the start, by imitation, to use the filter:
  teacher -> demos -> BC (+ helper) -> DAgger -> PPO, all in ONE setup with the filter inputs.

## 2. V8 plan (proposal, 6 Dec; waits for his OK, step by step)

| Step | What | Who | Time |
|---|---|---|---|
| V8-0 | **Teacher upgrade** (sandbox): (a) knows the zoom camera (view-keeping math with the lens schedule); (b) drop/lean check relative to the lean needed to follow a turning pad (it hovered 3 cm above a circling pad for 19 s); (c) no endless waiting on pads that keep changing speed. Target: >= 98 % strict on our dev paths, clearly better on Shin's circle/zigzag/random walk | Claude | ~0.5 day |
| V8-1 | Teacher check on the laptop (our dev 400 + Shin suite 600, headless where possible) | laptop | ~1 h |
| V8-2 | Setup `v8` = rbzk (zoom, 5 m/s^2, blind-climb, student rules, helper, filter inputs). Demos with troubles (DART) on our paths + shin_rw (Table V stays test only); seeds 900000+ | laptop | ~3 to 4 h |
| V8-3 | Build data + BC with the helper task (21 state numbers) | laptop | ~2 h |
| V8-4 | DAgger rounds (beta 0.2, last.pt; stop after 2 rounds without gain; max 6) | laptop | ~2 days |
| V8-5 | PPO: true-state progress, time cost 0.03, mix random 0.5 + shin_rw 0.5, ~450 rounds (maybe a difficulty phase + polish, decided from the results) | laptop | ~1 day |
| V8-6 | Dev tests both suites; paired comparison with A4 and A6; keep rule fixed before | laptop | ~1 h |
| V8-7 | Seeds 1 and 2, PID baselines (PID-cam with PadKF, PID-true), final tests on fresh seeds | both | ~3 days |

**Timeline (honest):** seed 0 of V8 about 12 Dec; results freeze moves from 13 Dec to about
18 Dec; writing 18 to 28 Dec; supervisor review ~24 Dec; submit by 31 Dec. Safety net: A4 / A6
results stay available for the paper.

## 3. Decisions (with dates)

| Topic | Decision | Date |
|---|---|---|
| Restart | Full restart from demonstrations, called V8 (option A, not the DAgger top-up B) | 6 Dec |
| V8-0 tuning seeds | Teacher tuning in the sandbox uses seeds 37000+ (never used before); the laptop check (V8-1) uses the dev seeds 30000+ / 32000+ | 6 Dec |
| V8-0 keep rule (fixed before runs) | Sandbox: our 4 paths >= 196/200 strict AND circle, zigzag, shin_rw each better than the old teacher. Laptop V8-1: our dev >= 392/400 strict AND circle + zigzag + shin_rw together better than the old teacher on the same seeds (McNemar p < 0.05) | 6 Dec |
| Lean limit | NOT raised (oracle drop test: drops above 8 deg lean tip often; sideways lean is the weak direction). Option 2 chosen: level out before the drop on gentle turns | 6 Dec |
| Option A (tracking controller) | Chosen to beat Shin on the wave. Stop rule: Shin wave >= 25/50 strict AND our 4 paths >= 196/200, by the evening of 7 Dec; otherwise choose B (deadline landing) or C (explain in the paper) | 6 Dec |
| Setup | Stays rbz (zoom, 5 m/s^2) for V8-0; 8 m/s^2 not adopted (not chosen) | 6 Dec |
| V8 teacher | vH2 accepted as THE V8 teacher (his choice "1", 7 Dec 00:01), knowingly NOT better on Shin's random walk (fresh seeds 23 vs 28) although the V8-0 sandbox keep rule asked for it. Repo: v8/experts/teacher_v8.py; config names v8 / v8old / v8kfa / v8kf | 7 Dec |
| V8 setup | New setup "v8" = rbzk + PadKF jerk setting 50 m/s^3 (instead of 2), no parent (full restart). The student uses this filter from V8-2 on (his "2 yes", 7 Dec 06:21) | 7 Dec |
| Demo teacher | "v8kfa" (pad acceleration from the drone's own PadKF, speed true) records the V8 demonstrations: the student can copy what it does (his "ok", 7 Dec 09:50) | 7 Dec |
| Folder layout | ALL V8 code in v8/ (config_v8.py, envs/landing_env_v8.py, experts/, scripts/, tests/, results/). V7 files restored to commit c3acee0 (v7/config.py, v7/envs/landing_env_v7.py); a test checks that V7 does not know V8 (his "ok", 7 Dec 09:50) | 7 Dec |
| Training paths | Demonstrations and training use only our RANDOM driver and Shin's random walk (corrected 7 Dec: as in V7, our straight / wave / corners stay dev test paths); Shin's Table V cases (straight 8 m/s, wave, circle, zigzag, U-turn) stay test-only. The paper says openly that the V8 teacher's rules were designed while looking at those motions (sandbox seeds 37000+, never the dev / final seeds) | 7 Dec |
| Curriculum | None in V8-2 to V8-4 (the teacher's data covers all pad speeds). PPO (V8-5) starts without difficulty levels; added only if a kind of flight stays weak, then with a fixed share for normal flights (V7: levels starved normal flights to ~10 %) (his question, 7 Dec 10:41) | 7 Dec |
| V8-2 check (fixed before the run) | Demonstrations kept (safe) >= 70 % of the random-path attempts and >= 50 % of the shin_rw attempts; otherwise report and decide before training | 7 Dec |
| V8-4 DAgger (fixed before round 1) | Student flies 300 flights per round (flights 0-9 random driver, 10-19 shin_rw, ...); teacher v8kfa labels every step; beta 0.2; all flights kept; seeds 950000 + round x 10000 + flight (round 1: 960000 to 960299). Train 8 epochs from the last student on bc_data + all DAgger rounds. Choose by our 400 dev flights only (Shin paths never used for a choice). Stop after 2 rounds in a row without a gain over the best dev result before them (equal is not a gain); at most 10 rounds. Best round by our dev 400 (his "yes", 7 Dec) | 7 Dec |
| V8-5 reward (fixed 8 Dec before the run) | V7 reward with: time cost 0.03; progress from the true distance and height; timeout -5 as a REAL end (no bootstrap) and the critic sees the share of time left (9th private number; the student does not); hard landing -8 - 2 (impact - 1) with NO lowest value; crash on ground / pad side -10 - 2 x max(crash speed - 2, 0) (speed just before contact, relative to what was hit). Unchanged: safe +10 + centre + soft + air-drop bonus, unsafe -8, flip -10, lost -10, blind -0.05, shield block cost 0, gamma 0.99 (his "we should give negative reward for timeouts and we should not limit penalty for hard landing", values agreed "rewards seem good") | 8 Dec |
| V8-5 PPO and keep rule (fixed 8 Dec before the run) | From v8_r10; training mix random 0.5 + shin_rw 0.5 (no Table V path, no difficulty levels); 300 rounds; V7 PPO settings (actor lr 1e-5 rising over 10 rounds, critic warm-up 5 to 20 rounds); exams every 10 rounds (100 of ours + 50 shin_rw on 34000+); guard 85 %. Keep the LAST checkpoint only if our dev 400 >= 388 AND shin_rw 100 on seeds 34000+ is better than v8_r10 in the paired test (p < 0.05); else v8_r10 stays. Shin suite after the choice, test only | 8 Dec |
| V8-5b (fixed 8 Dec before the run, his "yes" to fix 1 to 4) | From v8_r10, as V8-5 plus: (1) drop exploration in training only: drop chance >= floor, floor 0.05 falling linearly to 0 at round 400, the PPO ratio uses the same floored chance; (2) critic 14 inputs (+ roll, pitch, pad acc along/sideways, pad turn rate); (3) margin bonus on safe landings: + 2 x max(0, 1 - tilt/16 deg) + 2 x max(0, 1 - v_rel_xy/1.0 m/s) at the landing moment (first touch with motors on; for a drop from the air without a touch, the state when the drop was accepted); (4) 600 rounds, actor lr falls linearly to 0 from round 400 to 600. Keep the LAST checkpoint only if our dev 400 >= 388 AND shin_rw 100 on FRESH seeds 35000+ beats v8_r10 on the same seeds (paired, p < 0.05); else v8_r10 stays | 8 Dec |
| V8-5c (fixed 8 Dec night before the run, his "v8-5c first..if that does not work... second option") | V8-5b + "stay close to round 10": PPO loss + beta x KL(v8_r10 || policy) per step (moves with the policy's detached noise width, drops without the floor); beta adaptive (PPO paper: x2 if KL > 1.5 target, /2 if < target/1.5, within [0.01, 100], start 1, fixed during the critic warm-up). TARGET RULE (fixed before measuring): target = half of v8_ppo_b's measured drift from v8_r10 on our 4 paths (drift_v8.py, KL total, OURS line). Keep rule as V8-5b (our dev >= 388 AND shin_rw 35000+ beats v8_r10, p < 0.05); the 35000+ seeds are then used a second time (to be said in the paper). If V8-5c fails: option 2 = training mix with our straight / wave / corner paths | 8 Dec |
| FINAL TEST PLAN (fixed 9 Dec 15:20, before any final run; his "cool") | No further method changes: v8_ppo_c is the V8 recipe. Models: PPO-c seeds 0, 1, 2; v8_r10; teacher v8kfa; baseline controller (camera-only; perfect-knowledge version if time allows). Seeds 1, 2: from the same v8_r10, same settings (target KL 3.2, 600 rounds), own training flights (5,000,000 + 10,000,000 x seed); SAME keep rule per seed (our dev >= 388 AND shin_rw 35000+ beats v8_r10, p < 0.05), else that seed's model is v8_r10. Final seeds never used before: ours 40000+, Shin suite 41000+, 500 flights per path, run ONCE. Headline = mean of the 3 seeds plus each seed; both success rules; our paths at 30 s and 60 s; Wilson 95 % intervals; McNemar paired tests between models. After the final test no model is changed or retrained and tested again on these seeds. | 9 Dec |
| PID baseline (fixed 10 Dec before tuning; his "okay"; supervisor's 19 Nov request) | Classical PID, no learning, same simulator, flights, onboard rules and referee. v_cmd = pad velocity estimate + KP e + KI int(e) + KD (u - v); descend at VD only when lined up (< 0.3 m and < 0.5 m/s), else go to 1 m above the pad; climb 0.5 m/s if the estimate is older than 1 s; drop when lined up and feet < 5 cm; yaw to the pad's travel direction. PID-cam: camera filter (PadKF) + own sensors (fair). PID-true: true relative pad state (upper bound). KI 0.1, KD 0.3 fixed. Tuning: PID-cam only, grid KP {0.5, 1, 2} x VD {0.3, 0.6}, our 4 paths, 25 flights per path, seeds 30000+; most safe, ties -> lower KP then lower VD; PID-true uses the same setting. The privileged teacher (reads the true pad position in every mode) is NOT a baseline: it is reported as the privileged teacher. | 10 Dec |

## 4. Dated log

### 2026-12-06: V8 decided
- A7 failed (our dev 290, Shin strict 351); the filter layer barely moved (largest weight 0.0027).
- He chose option A (full restart) and asked for proper notes in the repo:
  `PROJECT_STATUS.md` (root) + this file.

### 2026-12-06 (evening): V8-0 teacher study in the sandbox (no repo code yet)

**How the sandbox flights were made.** Headless flights: no camera pictures (the teacher reads
the true state), no drop shield, no blind-climb rule, touch by the simulator. rbz dynamics
(5 m/s^2 speed-change limit, pad up to 9 m/s). Seeds 37000 to 37049, 50 flights per path, our 4
paths + the 6 Shin cases = 500 flights per teacher version. Repeat runs gave exactly the same
results (500/500 and 1500/1500). The scratch scripts live only in the sandbox; the final teacher
will be delivered as repo files (`v8/experts/teacher_v8.py` + test) when V8-0 is settled.

**S1. Baseline (V7 view teacher, with the rbz low-height lens 120 deg, climb cap 4 m).**

| Path | Safe (strict) | Main failure |
|---|---|---|
| Our 4 paths | 195/200 | 5 tip-overs (2 drops at 6.9 and 7.9 deg lean; 3 touches while leaning 9.8 to 11.2 deg) |
| shin_rw | 30/50 | 18 of 20 failures: touches with the motors still on, speed mismatch mostly 0.7 to 1.7 m/s |
| shin_straight, shin_uturn | 50, 50 | |
| shin_wave | 0/50 | timeout; it waited 12.2 s on average ("not settled" rule) |
| shin_circle | 0/50 | timeout; only the 8 deg lean check blocked the drop, 15.5 s on average |
| shin_zigzag | 31/50 | 19 timeouts; overshoot at each turn end -> abort; 3 s straight legs too short |

**S2. Reading map of the zoom camera** (confident readings, 20 poses per cell, heights 0.5 to 8 m,
pad 0 to 14 m ahead). Lowest height with >= 90 % readings: 1.5 m at 5 m ahead, 3.5 m at 6 m,
4.5 m at 7 m, 5 m at 8 to 9 m; beyond 10 m no height reaches 90 % (best 70 % at 8 m height). The
old rule (height 0.30 x distance) flies at 2.4 m for a pad 8 m ahead, where about 4 % of frames
read. Map-estimated reading share during far flight, old teacher: 80 % (ours), 89 % (Shin).

**S3. Oracle drop test** (forced motor cuts at chosen lean; 1500 flights, 607 forced drops).

| Lean at the drop | Safe |
|---|---|
| 0 to 8 deg | 101/103 |
| 8 to 10 deg | 99/130 |
| 10 to 12 deg | 60/191 |
| 12 to 15 deg | 43/116 |
| 15 to 18 deg | 31/51 |
| above 18 deg | 0/16 |

- Sideways lean (roll, pitch < 5 deg): 0 to 6 deg 88/89, 6 to 8 deg 19/24. Forward lean (pitch,
  roll < 5 deg): 0 to 8 deg 89/90, 8 to 12 deg 35/43, 12 to 15 deg 37/72.
- "Extra lean" (beyond the lean needed to follow the pad) does not separate safe from unsafe
  (0 to 2 deg extra: 149/249 safe).
- Circle: 19 drops in almost the same state (lean 10.0 to 10.2 deg, mismatch 0.12 to 0.17 m/s):
  6 safe, 13 tipped (traced case: 30 deg tilt within 0.1 s of contact).
- Likely cause: S500 model skids at +-0.11 m, centre 0.22 m high -> sideways tipping margin 0.50 =
  friction 0.5 (`s500.py`: "right at the edge"). The skid width is an assumption (not measured).
- No-wait oracle (8 deg kept): drops with |along-road pad acceleration| >= 1 m/s^2 were 11/13
  safe; but on Shin's wave the teacher never met the drop check (35 timeouts, 15 accidental
  touches; mismatch swings 0.1 to 1.6 m/s); our corners 45/50 vs 48/50 with waiting.
- Conclusion: the lean limit is NOT raised (plan item (b) rejected by the data).

**Teacher changes, one at a time** (the new class with all switches off equals the V7 teacher
action for action: 3850 steps, 0 differences).

| Version | Our 4 | rw | wave | circle | zigzag | Shin strict | Kept? |
|---|---|---|---|---|---|---|---|
| Old teacher | 195 | 30 | 0 | 0 | 31 | 161/300 | |
| a: climb by the reading map (cap 6 m) | 197 | 29 | 0 | 0 | 31 | 160 | yes (reading 80 -> 86 % ours, 89 -> 91 % Shin) |
| + b: drop only if roll < 6 deg | 198 | 29 | 0 | 0 | 31 | 160 | yes |
| + c: hover >= 6 cm while lean >= 8 deg | 200 | 29 | 0 | 0 | 21 | 150 | only on hard turns (below) |
| + d: shorter sideways lead (0.5 s) | 150 | 30 | 0 | 0 | 0 | 130 | no (cannot follow turns) |
| a+b + e: level out before the drop | 189 | 30 | 0 | 50 | 31 | 211 | gentle turns only (below) |
| a+b + e on gentle turns (pad acc < 1.8 m/s^2) | 195 | 30 | 0 | 50 | 31 | 211 | |
| a+b + c on hard turns (>= 1.8) + e on gentle turns ("ve4") | 197 | 30 | 0 | 50 | 24 | 204 | base for A |

- All safe zigzag landings so far were soft touches with the motors still on, never planned
  drops; c removes some of them.
- The 1.8 m/s^2 split was chosen after seeing the circle (1.6) and our corners (2.0) on these
  same seeds.

**Why the wave fails (option A research).** The drone follows a speed command about 0.4 s late
(drone-only sine test: lag 0.39 to 0.46 s). Reason: the inner loop is acceleration = K_vel x
(speed command - speed), K_vel random 2.7 to 3.3 per flight, plus a slow attitude loop. Shin's
wave changes speed by up to 3.9 m/s^2. Speed commands with true feed-forward (0.15 to 0.5 s),
no waiting, climbing away only in calm moments, or an 8 m/s^2 limit: wave 0 safe every time
(speed error near the pad 0.8 to 1.4 m/s).

**Fix: acceleration-level command.** a_want = pad acceleration (0.2 s ahead, using its rate of
change) + kv x (wanted speed - drone speed); speed command = drone speed + c x a_want. c = 0.39 =
0.1 / (1 - e^(-3 x 0.1)) inverts the inner loop. Drone-only test on 6 fresh seeds (c 0.39, lead
0.2 s, kv 4): speed error at the calm moments of the wave 0.18 m/s (90 % of moments).

Then in the teacher (20 flights per path, seeds 37000 to 37019):
- acceleration command: wave speed error 0.9 -> 0.23 m/s; wave 6/20 strict, 20/20 Shin rule;
  14 tip-overs (touches while pitching up to 22 deg when the pad speeds up again).
- + timed descent (pad keeps changing speed: hover 10 cm while the speed change grows, come down
  fast while it fades, drop only with lean < 4 deg): wave 14/20.
- + pad acceleration smoothed 0.1 s (the random walk jumps every 0.1 s): wave 17/20, rw 15/20.
  With 0.2 s smoothing: wave 10/20.

**Full check, 500 flights (seeds 37000 to 37049).**

| Path | Old | New kv 4 | New kv 3 |
|---|---|---|---|
| Our 4 paths | 195/200 | 191/200 | 194/200 |
| shin_rw | 30 | 30 | 33 |
| shin_wave | 0 | 38 | 34 |
| shin_circle | 0 | 50 | 50 |
| shin_zigzag | 31 | 32 | 18 |
| shin_straight, shin_uturn | 50, 50 | 50, 50 | 50, 50 |
| Shin strict | 161/300 | 250/300 | 235/300 |
| Shin rule | 180/300 | 281/300 | 263/300 |

- Paired (kv 3 vs old): Shin cases 100 better, 26 worse (McNemar p = 2e-11); circle + zigzag +
  rw 66 better, 26 worse (p = 4e-5); our paths 4 better, 5 worse (p = 1.0).
- Our-path failures are soft touches while leaning 4.5 to 16 deg in turns and braking.
- Rejected: acceleration command only while the pad changes speed (Shin cases broke: wave 0,
  circle 0); "lean guard" (never low while leaning > 6 deg, level out, fast last 3 cm): our
  paths 185, circle 26.

**Status vs the option A stop rule:** wave >= 25/50 passed (38 or 34); our paths >= 196/200
not yet (191 or 194).

**Risks:** tuned on the same seeds as the table; the wave result needs low-delay knowledge of
the pad acceleration (0.2 s smoothing halves it), and the student only has the filter estimate.

**Next (his OK 6 Dec, 23:15):** (1) fix the soft touches in turns on our paths (target >= 196);
(2) recheck zigzag; (3) test the teacher with filter-quality pad acceleration (marker readings
with pictures, laptop); (4) final check on fresh seeds 38000+.

### 2026-12-06 (late): step 1 done, fresh-seed check (sandbox)
- Cause of the extra failures on our paths: the timed descent switched on after every speed
  change (random path 44/50 with it, 49/50 with the acceleration command alone). Measured
  along-road pad acceleration: our 4 paths at most 2.0 m/s^2 (the design limit A_MAX); Shin's
  random walk and wave median 2.4 to 2.8, peaks 3.9 to 5.0.
- Fix: timed descent and "no 0.25 m wait" only if |along-road acceleration| reached 2.5 m/s^2
  within the last 3 s (following 2.5 m/s^2 needs about 14 deg lean, far above the safe 8 deg).
- Rejected on the way: acceleration command only along the road (our paths 191, zigzag 20).
- Teacher "vH2" = map climb + roll < 6 + floor on hard turns + level-off on gentle turns +
  acceleration command (c 0.39, lead 0.2 s, kv 4, pad acceleration smoothed 0.1 s) + timed
  descent on hard speed changes.

| Path | Old, seeds 37000+ | vH2, seeds 37000+ | Old, fresh 38000+ | vH2, fresh 38000+ |
|---|---|---|---|---|
| Our 4 paths | 195/200 | 196/200 | 195/200 | 197/200 |
| shin_rw | 30 | 30 | 28 | 23 |
| shin_wave | 0 | 38 | 0 | 37 |
| shin_circle | 0 | 50 | 0 | 50 |
| shin_zigzag | 31 | 32 | 31 | 32 |
| shin_straight, shin_uturn | 50, 50 | 50, 50 | 50, 50 | 50, 50 |
| Shin strict | 161/300 | 250/300 | 159/300 | 242/300 |
| Shin rule | 180/300 | 281/300 | 180/300 | 281/300 |

- Fresh seeds, paired: Shin cases 100 better / 17 worse (McNemar p = 2e-15); circle + zigzag + rw
  63 / 17 (p = 2e-7); our paths 4 / 2 (p = 0.69).
- Option A stop rule (wave >= 25/50 AND ours >= 196/200): passed on both seed sets.
- V8-0 sandbox keep rule: NOT fully met. Circle better, zigzag only +1, random walk equal (30 vs
  30) on the tuning seeds and WORSE on fresh seeds (23 vs 28).
- Next: fix the random walk (tip-overs and slides after touch), zigzag timeouts, then the
  filter-quality acceleration test on the laptop.

### 2026-12-07: random walk tries, teacher accepted, repo files, copying test (filter)
**Random walk (sandbox, seeds 37000+).**
- Perfect landing is safe: the S500 placed at rest on the pad (level, pad speed) at a random
  moment: Shin random walk 79/79 safe, circle 100/100, our random / corners all safe; Shin wave
  28/34 (6 tip-overs at the hard speed-change moments). So the random-walk losses come from how
  the drone touches.
- Every random-walk landing of vH2 is a touch with the motors on (no planned drop in 50). Drone
  rotation at the touch < 40 deg/s: 15/16 safe; >= 40 deg/s: 15/33. Sideways mismatch >= 0.5
  m/s: 0/6.
- Tries (random walk safe /50; vH2 = 30): more smoothing on rough pads 0.3 s 32, 0.6 s 25;
  + planned drops without a calm pad 32; + no timed descent on rough pads 33; + softer gain on
  rough pads kv 2 / kv 1: 23 / 22. Wave 38 in all. None kept (gains within chance).
- His choice (7 Dec 00:01): accept vH2 (decision table).

**Repo files (7 Dec).** `v8/experts/teacher_v8.py` (TeacherV8: defaults = vH2;
`TeacherV8.v7_compat()` = all switches off; `pad_source` true / kf_acc / kf), `v7/config.py`
(teacher names v8, v8old, v8kfa, v8kf; zoom camera z60 only; kf names need rbzk),
`v8/scripts/pair_v8.py` (McNemar on two dev .jsonl), `v8/tests/test_v8_0_teacher.py` (8 tests).
Sandbox checks: TeacherV8() == sandbox vH2 (6826 steps, 0 differences); v7_compat == V7 view
teacher with lens 120 / cap 4 (9224 steps, 0 differences); rendered full-setup smoke flights
(pictures, shield, touch detector, blind-climb) run for all four names. The V7 tests need torch
(not in the sandbox): run them on the laptop.

**Copying test, first look (sandbox, rendered rbzk).** Can the wave behaviour be learned from
what the drone itself knows (the PadKF)? With the current filter (jerk setting Q_JERK = 2 m/s^3):
- teacher with the filter's acceleration (v8kfa): Shin wave 0/4 (timeouts), our random 4/4;
  with the filter's speed too (v8kf): wave 0/4 (lost / timeouts).
- Filter error near the pad (< 2 m) while the TRUE teacher flies (readings fresh): Shin wave
  acceleration 2.5 to 2.8 m/s^2 (about the whole wave), speed 0.6 to 0.7 m/s; our random path
  0.01 to 0.7 m/s^2. Cause: the filter assumes the pad acceleration changes slowly (2 m/s^3);
  Shin's wave changes it at up to 7.7 m/s^3.
- Same readings, filter copies with other jerk settings (median near the pad, 4 flights per
  path, acceleration m/s^2 / speed m/s):

| Path | Q 2 (now) | Q 8 | Q 20 | Q 50 |
|---|---|---|---|---|
| Shin wave | 2.58 / 0.62 | 1.41 / 0.24 | 0.88 / 0.17 | 0.52 / 0.16 |
| Shin random walk | 2.79 / 0.50 | 2.76 / 0.33 | 2.61 / 0.26 | 2.47 / 0.22 |
| our random | 0.18 / 0.07 | 0.12 / 0.04 | 0.08 / 0.04 | 0.06 / 0.04 |
| our corners | 0.34 / 0.13 | 0.21 / 0.07 | 0.17 / 0.07 | 0.12 / 0.07 |
| Shin circle | 0.29 / 0.11 | 0.17 / 0.08 | 0.12 / 0.08 | 0.08 / 0.08 |

- With Q 50 (sandbox patch only): v8kfa Shin wave 4/4 touch the top, 2/4 safe; our random 4/4;
  circle 4/4. v8kf: wave 0/4 (3 timeouts, 1 lost), random 4/4, circle 4/4. Far from the pad
  (2 to 8 m) the Q 50 acceleration error is 0.4 to 1.7 m/s^2.
- The random walk's acceleration cannot be predicted by any filter (random jumps).
- Meaning: the student can only copy the wave landing if the filter is faster. Changing Q_JERK
  is a setting change of the student's input (decision for him, before V8-2).

**Next:** V8-1 teacher check on the laptop (v8 and v8old, both suites, setup rbz, dev seeds).
Keep rule (fixed 6 Dec): our dev >= 392/400 strict AND circle + zigzag + random walk together
better than v8old (McNemar p < 0.05). Then the filter decision and the copying test on the laptop.

### 2026-12-07 (morning): V8-1 teacher check on the laptop (pictures, full rbz setup, dev seeds)
Runs: eval_student_v7 --teacher v8 / v8old, --setup rbz, --n 100, ours (seeds 30000+, 400) and
Shin suite (32000+, 600). Log v7/results/teacher_eval/v8_1.log (0 tracebacks).

| Path | v8old strict | v8 strict | v8old Shin rule | v8 Shin rule |
|---|---|---|---|---|
| Our 4 paths | 398/400 | 398/400 | 399 | 400 |
| shin_rw | 65 | 66 | 100 | 99 |
| shin_straight | 100 | 100 | 100 | 100 |
| shin_wave | 0 | 78 | 0 | 100 |
| shin_circle | 0 | 94 | 0 | 100 |
| shin_zigzag | 10 | 0 | 59 | 63 |
| shin_uturn | 100 | 100 | 100 | 100 |
| Shin suite | 275/600 (45.8 %) | 438/600 (73.0 %) | 359 (59.8 %) | 562 (93.7 %) |

- v8 our paths: failures 2 tip-overs (wave); landed by drop 392, touch detector 8; impact of
  safe landings mean 0.67, max 0.79 m/s. Paired vs v8old: 2 / 2, McNemar p = 1.
- v8 Shin suite failures: timeout 128 (zigzag 100, wave 9, circle 6, rw 13), tip-over 20,
  side crash 9 (rw), slide 4, not still 1. Drop presses 858, shield blocks 561.
- Paired circle + zigzag + rw: v8old 75, v8 160; only old 27, only new 112; McNemar p = 1.68e-13.
- **V8-1 keep rule (fixed 6 Dec): PASSED** (our dev 398 >= 392; circle + zigzag + rw p < 0.05).
- Zigzag: v8 0/100 strict, all 100 timeouts, although 63 flights touched the pad top first (Shin
  rule 63). In the headless sandbox zigzag was 32/50, but every one of those landings was the
  simulator's automatic motor cut at the first touch. With the real touch detector a brush on
  the pad does not end the flight (likely reason; not yet checked flight by flight). v8old 10.
- Random walk equal (65 vs 66), as accepted on 7 Dec.
- These are TEACHER numbers, not the student's.

### 2026-12-07 (morning): zigzag check and the faster filter
**Zigzag check** (sandbox, pictures, full rbz setup, teacher v8, dev seeds 32000 to 32009):
- 10/10 timeouts. 6 flights touched the pad top (1 to 3 soft touches, 0.04 to 0.12 m/s), stayed
  on the pad 0.3 to 0.5 s and lifted off again: the touch detector did not fire (motors still on).
  In the headless sandbox the simulator cut the motors at such touches, which is why it showed
  32/50. Confirmed.
- The teacher never asked to drop (0 presses, 0 shield blocks). While low over the pad (< 0.6 m
  away, < 8 cm high) the lean was >= 8 deg about 82 % of the time (zigzag turns need about 18 deg)
  and it was climbing away (speed mismatch > 0.35 m/s) about half of the time.
- Not fixed; zigzag remains open.

**Faster filter (his "2 yes").** New option `kf_q_jerk` in LandingEnvV7 (default = old value 2)
and new setup "v8" in v7/config.py (= rbzk + kf_q_jerk 50, parent None). Teacher names v8 / v8old /
v8kfa / v8kf work in setup v8. Tests: v8/tests/test_v8_0_teacher.py 10 passed (sandbox); related
V7 tests pass (test_s1d_env 19, test_s2v_view_teacher 9, test_s2a_teacher 11, test_a1_shin 7 of
8: the 8th needs torch, fails the same way on the old code; test_kf_diag needs torch). End-to-end:
v8kfa in setup v8 on Shin wave seeds 32000 / 32001 = tip-over / safe, the same as the earlier
sandbox patch.

**Next:** copying test on the laptop: teachers v8kfa and v8kf in setup v8 (Shin suite + ours),
compared with v8 (true pad state).

### 2026-12-07 (morning): copying test on the laptop, folder fix
**Copying test** (laptop, pictures, setup v8 = faster filter; dev seeds; 0 tracebacks).

| Path | v8 (true) | v8kfa (filter acceleration) | v8kf (filter acceleration + speed) |
|---|---|---|---|
| Our 4 paths | 398/400 | 398/400 | 342/400 (58 lost) |
| shin_rw | 66 | 70 | 39 |
| shin_straight | 100 | 100 | 71 (29 lost) |
| shin_wave | 78 | 26 | 1 |
| shin_circle | 94 | 96 | 97 |
| shin_zigzag | 0 | 3 | 22 |
| shin_uturn | 100 | 100 | 100 |
| Shin suite strict | 438/600 | 395/600 | 330/600 |
| Shin suite, Shin rule | 562 | 551 | 492 |

- Shin's wave under Shin's rule: v8 100, v8kfa 91, v8kf 47 (Shin et al. 79.1).
- Paired Shin suite vs v8: v8kfa 30 better / 73 worse (McNemar p = 2.7e-5); v8kf 38 / 146
  (p = 4.0e-16). The v8kfa loss is nearly all the wave (timed descent needs the exact moment the
  speed change fades). v8kf loses fast pads (6 to 9 m/s) during the approach: the filter's speed
  far from the pad is weak (lost flights: blind about 5 s at the end).
- (v8 numbers are from the V8-1 run in setup rbz; the filter does not change the flight.)

**Folder fix (his remark: "this is v8").** I had put V8 into V7 files (v7/config.py: teacher names
and setup v8; v7/envs/landing_env_v7.py: kf_q_jerk). Moved to v8/: v8/config_v8.py (setups v8 /
rbz / rbzk, teachers, DEMO_TEACHER), v8/envs/landing_env_v8.py (LandingEnvV8 = LandingEnvV7 +
kf_q_jerk), v8/scripts/eval_v8.py (V7's flight loop and tables, imported; each worker points
V7's two builders to V8's, in that worker only). Results now in v8/results/; the V8-1 and copying
test files moved from v7/results/teacher_eval/ to v8/results/teacher_eval/ (same names).
Found and fixed while testing eval_v8: make_env(setup="rbz") called itself after the switch
(config_v8 now keeps V7's original builder). Tests: 12 passed (sandbox, with the ORIGINAL V7
files); eval_v8 end to end for v8 / v8old (rbz) and v8kfa / v8kf (v8): same outcomes as before.

**Next:** V8-2 (demonstrations with v8kfa in setup v8, our 4 paths + shin_rw), after his OK on
the V8-2 plan.

### 2026-12-07: V8-2 recorder (his "ok" on the plan)
- v8/scripts/record_demos_v8.py: teacher v8kfa, setup v8, V7's troubles (TroublesV7), attempt e
  flies our random driver (e even) or shin_rw (e odd), seeds 900000 + e, 1200 attempts, output
  v8/results/demos/. Phase list PHASES_V8 = V7's 7 + "level", "hold", "timed" (appended; the
  phase code is stored but not used by training). V8-4 (DAgger) must use PHASES_V8 too.
- Reused from V7 by import (no V7 change): save_chunk (R1 format with padacc + seen), TroublesV7,
  pick_kind, check_setup_file / check_teacher_file. Own: the flight loop (path per attempt, new
  phases) and the summary (kept per path and per trouble kind, the check line).
- Sandbox: v8/tests/test_v8_2_demos.py 4 passed; 12-attempt trial: random 6/6 kept, shin_rw 4/6
  (1 timeout, 1 tip-over); state 21 numbers with the filter part filled in every step; phases
  0 to 9 seen; 7 of 10 kept flights used a V8 phase. The V7 data builder (build_data_v7) only
  copies setup.txt / teacher.txt, so it reads these files.

### 2026-12-07 (afternoon): V8-2 demonstrations recorded (laptop)
`python -m v8.scripts.record_demos_v8 --attempts 1200 --workers 6`: 1200 attempts in 30.0 min.

| Path | Attempts | Kept (safe) | Check |
|---|---|---|---|
| our random driver | 600 | 598 (99.7 %; 2 tip-overs) | >= 70 %: PASS |
| shin_rw | 600 | 401 (66.8 %) | >= 50 %: PASS |
| total | 1200 | 999 landings, 145,032 samples, 51 files, 0.80 GB | CHECK: PASS |

- shin_rw failures: timeout 93, tip-over 50, side crash 44, not still 8, slide 3, ground 1.
- Kept per trouble kind: 53 to 165 flights each (clean, wobble, gust, pad_lost, bad_approach).
- Impact of kept landings: mean 0.50, max 0.80 m/s; flight time median 13.2 s, max 43.3 s.
  Pad top speed in kept flights: 0-3 m/s 152, 3-6 m/s 340, 6-9 m/s 507. Kept flights using a V8
  phase: 628.
- The kept data is 60 % random driver and 40 % shin_rw (the teacher lands less often on shin_rw).

### 2026-12-07 (afternoon): V8-3 tool (his OK on the plan)
- Build: V7's builder unchanged (`v7.scripts.build_data_v7`), checked on V8 data: state 21,
  extras padacc + seen, setup.txt "v8". Full data: about 6 GB (145,032 x 41 KB); laptop 46 GB free.
- v8/scripts/train_bc_v8.py: V7's helper trainer (train_aux_v7: loss, helper head, epoch loop;
  train_bc_v7.DemosV7) imported unchanged; the student is StudentV7(256, kf_dim=10) FROM THE
  START (filter net trained by copying). Refuses data not from setup v8, state width not 21,
  data without padacc, and --init without the filter inputs. Logs the filter net's largest
  last-layer weight each epoch. Settings (V7 rebuild values): 20 epochs, blind mask 3 s, 11
  helper targets, lr 3e-4, batch 16 clips, size 256, seed 0.
- Sandbox (PyTorch now installed there, CPU only): v8/tests/test_v8_3_bc.py 4 passed (record 2
  -> build -> train -> load -> fly once in eval_v8); all V8 tests + V7 filter tests 24 passed.
  Trial on the 12-attempt data (batch 2: the sandbox has 8 GB RAM; batch 16 ran out of memory on
  CPU), 4 epochs: train move 0.140 -> 0.081, drop 0.54 -> 0.30, helper 0.18 -> 0.15; filter net
  max weight 0.005 -> 0.015 (smooth; A7 PPO reached 0.0027 in 250 rounds).
- Laptop test run (15:51): 1 passed, 3 errors (ZeroDivisionError). Cause: the test recorded only
  2 attempts; on the laptop attempt 1 (shin_rw) timed out (in the sandbox it landed: renderers
  differ), so the only kept flight (attempt 0, id ending in 0) went to validation and training had
  0 flights. Fix: the test records 4 attempts (0 and 2 fly the random driver); train_bc_v8 now
  stops with a plain message when training or validation has 0 flights (check_split). Sandbox:
  5 passed.

### 2026-12-07 (evening): V8-3 copying student on the laptop
- Laptop test: 5 passed (after the fix above). Training on the full demonstrations.
- Dev (our 400 flights, seeds 30000+): 152/400 safe (38.0 %).
- Most failures are "lost" (187 of 400 flights). The student drops in only 32 flights.
  Validation drop recall moved between 55 and 80 % across epochs (unstable).
- Reading: copying alone is not enough; the student loses the pad on its own mistakes. This is
  the classic copying gap (the student visits states the teacher never showed). DAgger is the
  fix in the plan.

### 2026-12-07 (evening): V8-4 DAgger tool (his "yes" on the plan)
- v8/scripts/dagger_collect_v8.py: as V7's collector (v7/scripts/dagger_collect_v7.py), with the
  V8 env and teacher (v8.config_v8), the V8 student loader (v7.learn.student_v7.load_student;
  V7's collector used the old v6 loader, which does not know the filter inputs), PHASES_V8, the
  extras padacc + seen, and the stop rule (--stop-check R: exit code 0 = CONTINUE, 3 = STOP).
- Paths per flight: MODES[(i // 10) % 2], not i % 2. Reason: validation = id ending in 0; with
  i % 2 every validation flight would be the random driver. With blocks of 10, validation is
  15 random + 15 shin_rw per round. (The demos use i % 2, so their validation is all random
  driver. Known; not changed.)
- v8/scripts/dagger_rounds_v8.sh: collect -> build (V7 builder) -> train (8 epochs, --init the
  last student) -> dev 400 -> stop check, per round; set -e.
- The stop check reads the "ALL k/400" line of runs/<name>/dev_last_100_v8.txt
  (v8_bc = round 0).
- Sandbox: v8/tests/test_v8_4_dagger.py 6 passed (ids and seeds, stop rule, dev-file reader on
  the real line maker, chain: record 4 -> build -> train -> DAgger 2 flights -> build -> train
  from it on both parts, refuses an existing round, script text). All V8 tests: 27 passed.


### 2026-12-07 to 08: V8-4 DAgger rounds 1 to 10 (laptop)
- Run: rounds 1-3 (7 Dec 17:48 to 20:11), then rounds 4-10 (21:21 to 03:52). About 45 to 64 min
  per round (collect 8 to 11 min; build, train 8 epochs, dev 400). Stop rule: STOP after
  round 10 (10 rounds done). The "2 rounds without a gain" rule never fired (round 8 was the
  only round without a gain).
- Dev (our 400 flights, seeds 30000+, strict referee):

| Round | Safe /400 | % | 95 % interval | Pad 6-9 m/s | Move gap vx / vy (m/s) |
|---|---|---|---|---|---|
| 0 (copying) | 152 | 38.0 | - | - | - |
| 1 | 210 | 52.5 | 47.6 to 57.3 | 80/201 | 1.28 / 1.18 |
| 2 | 307 | 76.8 | 72.4 to 80.6 | 128/196 | 0.70 / 0.78 |
| 3 | 354 | 88.5 | 85.0 to 91.3 | 149/191 | 0.60 / 0.59 |
| 4 | 367 | 91.8 | 88.6 to 94.1 | 159/189 | 0.56 / 0.45 |
| 5 | 373 | 93.2 | 90.4 to 95.3 | 166/192 | 0.46 / 0.41 |
| 6 | 386 | 96.5 | 94.2 to 97.9 | 176/188 | 0.42 / 0.36 |
| 7 | 389 | 97.2 | 95.1 to 98.5 | 173/184 | 0.40 / 0.33 |
| 8 | 383 | 95.8 | 93.3 to 97.3 | 172/188 | 0.38 / 0.27 |
| 9 | 392 | 98.0 | 96.1 to 99.0 | 179/187 | 0.37 / 0.27 |
| 10 | 394 | 98.5 | 96.8 to 99.3 | 182/188 | 0.33 / 0.26 |

  (Move gap = mean |student move - teacher move| in the collection flights of the round, flown
  by the student of the round before.)
- Best round by the fixed rule: round 10, v8/results/runs/v8_r10/last.pt.
  Per path: random 99, straight 99, wave 98, corners 98. Failures: lost 5, tip-over 1.
  Shin's rule on the same flights: 396/400. Teacher v8kfa on the same seeds: 398/400.
- Honesty: round 10 was chosen on these dev flights, so 98.5 % is slightly optimistic. Rounds 7,
  9 and 10 are inside each other's intervals. The paper number comes from the final seeds
  (40000 to 40249), run once at the end.
- shin_rw in the collection flights (student 80 % + teacher 20 % of the steps): 34 % (r1) to
  61 % (r10); timeouts 35 of 58 failures in r10. Teacher alone: about 66 to 70 %.
- Disk: 33 GB free after round 3, 18 GB after round 10, so about 2 GB per round. (My note on
  7 Dec evening that rounds were much smaller was wrong: the 35 GB reading was taken during
  round 2, not after round 1 collection.)

### 2026-12-08 (morning): Shin suite test of v8_r10 (dev seeds 32000+, test only)

| Path | Teacher v8kfa strict | Student r10 strict | Paired test (teacher vs student) | Student, Shin's rule |
|---|---|---|---|---|
| shin_rw | 70 | 50 | only teacher 32, only student 12, p = 0.004 | 100 |
| straight | 100 | 99 | - | 99 |
| wave | 26 | 39 | 13 / 26, p = 0.053 (not proven) | 99 |
| circle | 96 | 55 | 43 / 2, p < 1e-10 | 95 |
| zigzag | 3 | 51 | 0 / 48, p < 1e-14 | 100 |
| U-turn | 100 | 100 | - | 100 |
| Total | 395/600 | 394/600 (65.7 %) | 4 paths together: 88 / 88, p = 1 (opposite effects cancel) | 593/600 (98.8 %) |

- With 4 tests, the fair threshold is p < 0.0125: teacher better on shin_rw and circle, student
  better on zigzag; wave not proven. The student goes BEYOND the teacher on zigzag.
- Failures: timeout 158 of 206. Two looked at (circle seed 32000, shin_rw seed 32023): soft first
  touch of the pad top at ~11.5 s (0.13 / 0.33 m/s), then hovering 0.27 to 0.38 m above and
  ~0.2 m from the centre until 30 s; drop pressed once (shield blocked) / never. The student can
  follow the pad; it does not commit. Circle: never trained (Table V paths are test only, as in
  Shin et al., who trained on their random walk only); the teacher's level-off rule was designed
  looking at circle (to be disclosed).
- Shin et al. (their rule): random walk 91 (ArUco) / 97, straight 98.8, wave 79.1, circle 79.6,
  zigzag 69.7, U-turn 55.0. Student r10 under their rule, dev seeds: 100, 99, 99, 95, 100, 100.
  Paper numbers only from the final seeds (41000 to 41249).
- More DAgger rounds were discussed (his question) and not run: dev is 394 of the teacher's 398
  (no room a 400-flight test can measure), the 10-round limit was fixed before round 1, and the
  open gaps are on Shin paths, where copying cannot beat the teacher's own habits.

### 2026-12-08 (morning): V8-5 PPO tool (his OK on the reward)
- v8/envs/landing_env_v8.py: two switches, both OFF by default (all earlier V8 code unchanged):
  reward_v8 (the V8-5 end marks above; a timeout becomes terminated, not truncated; crash speed
  from a sub-step hook = the velocity after the last sub-step before the contact) and priv_time
  (9th private number = share of time left; 60 s ours, 30 s Shin's).
- v8/scripts/train_ppo_v8.py: V7's PPO by import (PPO maths, student, exam, mix); new: the V8
  env with both switches, a 9-input critic (CriticV8), training seeds 5,000,000+, defaults =
  the fixed settings, refuses a non-V8 student and a non-V8 PPO checkpoint on --resume.
- One reward term was missing from my list to him: the shield block cost (V6 option). It is 0 in
  every V7 and V8 run and stays 0.
- Sandbox: v8/tests/test_v8_5_ppo.py 8 passed (end marks; timeout real end + clock vs V7
  behaviour with the switches off; crash speed; 9-input critic; chain: 4 demos -> build -> tiny
  student -> PPO 3 rounds -> resume -> eval_v8 flies the PPO checkpoint; refuses another setup).
  All V8 tests: 35 passed.

### 2026-12-08 (midday): V8-5 PPO result (v8_ppo, 300 rounds, laptop ~5 h)
- Critic warm-up done at round 5 (explained variance 0.55). Guard never fired; our exam 94 to
  98 / 100 all through. shin_rw exam (50, seeds 34000+) by rounds: 14-94 mean ~29, 104-194 ~33,
  204-299 ~37 (still rising); single exams 25 to 42 (noise).
- Keep rule on the LAST checkpoint: our dev 387/400 (needed >= 388: FAIL by 1); shin_rw 100 on
  34000+: 72 vs v8_r10 66, only-old 16 / only-new 22, p = 0.42 (FAIL). v8_r10 stays.
  (Not chosen: round 204 had the best shin_rw exam, 42/50; choosing among 30 noisy exams, half on
  the keep seeds, would be biased.)
- What changed (same seeds): shin_rw timeouts 21 -> 5, crashes on pad + tip-overs 11 -> 18;
  our dev tip-overs 1 -> 9 (7 on corners). Under Shin's rule our dev 396 for both.

### 2026-12-08: failure study (v8/scripts/study_failures_v8.py, read-only; V7's study with the
V8 loader and env, any path, eval_v8 file names; all flights reproduced the dev files exactly)
- Runs: v8_ppo last on shin_rw 34000+ (100) and our dev (400); v8_r10 on shin_rw 34000+ (100).
- Main finding: the drone reaches the pad top but does not finish. shin_rw failures that touched
  the pad top first: v8_r10 32 of 34 (all 21 timeouts: bouncing just above the pad, 13 ended
  within 10 cm of it), PPO 27 of 28 (10 of the 11 "crashes on pad" rode on the pad top with
  motors on for 0.8 to 15 s and slid off an edge, mostly sideways while the pad turned 15 to
  30 deg/s).
- Even safe landings: time from first touch to the motor cut, median 2.7 s (v8_r10; 36 of 66 over
  1 s, up to 16 s) and 0.4 s (PPO; 25 of 72 over 1 s). The touch detector needs 0.1 s still
  (feet < 1 cm, |vz| < 0.05 m/s); on the jerky random-walk pad that comes late or never.
- Drop is almost never used on shin_rw: safe by drop 3/66 (v8_r10), 7/72 (PPO); median highest
  drop chance in failed flights 0.00 (our paths: 95 of 387 safe landings by drop). The teacher's
  drop rules need a calm, level drone; the student copied that; PPO cannot try what it never
  samples.
- Tip-overs (both students): touch while the pad brakes (about -2.7 m/s^2), drone ~0.7 m/s faster
  than the pad, tilt ~16 deg (safe landings: ~11 deg, ~0.46 m/s). Our paths (PPO): 9 tip-overs at
  ~0.6 m/s mismatch, 6 when the pad speeds up out of a corner.
- Not chosen now: changing the touch detector (part of the drone = a setup change; every earlier
  result would need re-running, 4 days before the freeze).

### 2026-12-08 (afternoon): V8-5b tool
- v8/envs/landing_env_v8.py: + margin_bonus (needs reward_v8; first-touch state from the sub-step
  hook at the referee's first_k; drop from the air without a touch: the state at the start of
  that decision; info["landing_state"]) and priv_more (5 critic numbers). Both off by default.
- v8/scripts/train_ppo_v8.py: defaults are now V8-5b (600 rounds, floor 0.05 -> 0 at 400, critic
  14, margin on, lr fall 400 -> 600); the floored drop is in sampling (act_floor), in the PPO
  log-probability (log_prob_floor; floor 0 = V6 exactly) and stored per step; --resume refuses
  other V8-5b settings than the run's. v8_ppo was made with the V8-5 file (md5 3fa1e6c6...).
- Sandbox: test_v8_5_ppo.py 11 passed (end marks, timeout, clock, crash speed, critic 9/14,
  margin values, the teacher's real landings get the margin added, floor maths: probabilities sum
  to 1 and floor 0 = V6, floor and lr schedules, chain with floor 0.5: drop tries all blocked by
  the shield in the air, resume refuses other settings). All V8 tests: 40 passed.

### 2026-12-08 (night): V8-5b result (v8_ppo_b, 600 rounds, laptop ~9 h)
- Critic warm-up done at round 6 (EV 0.60). Guard never fired. Exams: ours 92 to 98 (block means
  97.0, 97.0, 95.9, 95.1, 95.9, 95.0); shin_rw /50 (34000+) block means 32.2, 32.9, 35.2, 36.9,
  36.3, 37.9; last exam 97 / 39; shin_rw timeouts per exam fell from up to 10 to 0 to 2.
- Baseline v8_r10 on shin_rw 35000+: 44/100 (timeout 33, crash on pad 11, tip 7; 71 of 100 flights
  with pad top speed 6 to 9 m/s).
- Keep rule on the LAST checkpoint: our dev 380/400 (needed >= 388: FAIL; vs v8_r10 paired: only
  r10 16, only ppo_b 2, p = 0.001: a real loss; lost 5 -> 10, tip-overs 1 -> 9, wave 93, corners
  92); shin_rw 35000+: 68 vs 44, only r10 9, only ppo_b 33, p = 0.0003 (PASS). Not kept.
- Fix 1 did not work as designed: shin_rw landed by drop 4 (v8_r10: 6). The shin_rw gain came from
  timeouts (33 -> 5) becoming touch-detector landings. Safe impacts harder (mean 0.53, max 0.81).
- Reading: PPO trades our paths for Shin's random walk; nothing in its practice keeps our wave and
  corner skills. Under Shin's rule, our dev: 396 (r10) vs 390.

### 2026-12-08 (night): V8-5c tool
- train_ppo_v8.py: + reference (default = --init) run in every worker with its own memory; stored
  per step: its move mean and drop logit; loss + beta x KL (kl_to_ref); adapt_beta per PPO round;
  beta saved in the config (ref_beta_now) for --resume; --resume refuses another ref_kl_target.
  Metrics: kl_ref, beta. Defaults now V8-5c (target 0.5 until set by the rule above).
- drift_v8.py (read-only): the reference flies (deterministic, V8 env), the other student watches;
  per path the mean KL (the training penalty's formula, other's noise width) and mean |move diff|.
- Sandbox: test_v8_5_ppo.py 12 passed (+ KL maths: 0 for equal outputs, 0.5 for one noise width in
  one move, the noise width gets no push; adaptive beta; chain: KL ~0.001 at the start, beta
  halves, resume keeps beta). drift_v8: 0 between equal students.

### 2026-12-09: V8-5c result (v8_ppo_c, target KL 3.2, 600 rounds, laptop ~8 h). KEPT.
- Drift rule (fixed before measuring): drift_v8.py, v8_r10 flies, v8_ppo_b watches, 25 flights per
  path: KL total ours 6.393 (random 6.94, straight 6.29, wave 5.89, corners 6.50; shin_rw 7.34);
  mean |move diff| ours: vx 0.33, vy 0.18, vz 0.10 m/s, yaw 3.0 deg/s. Target = 6.393 / 2 = 3.2.
- Exams (block means of rounds 0-99 ... 500-599): ours 96.6, 96.6, 97.3, 97.1, 97.3, 96.4
  (V8-5b: 97.0 ... 95.0); shin_rw /50 28.2, 31.1, 32.0, 31.9, 34.7, 33.3 (V8-5b up to 37.9);
  shin_rw timeouts per exam 10.6 -> 5.4 (V8-5b 0 to 2); drop landings on ours 36 to 43 per exam
  (V8-5b fell to ~20). Last exam 92 / 36. Speed ~105 dec/s.
- Keep rule on the LAST checkpoint: our dev 390/400 (>= 388: PASS; vs v8_r10 paired only-r10 5,
  only-c 1, p = 0.22: no real loss); shin_rw 35000+ 62 vs 44, only-r10 11, only-c 29, p = 0.006
  (PASS; the 35000+ seeds were used for 2 attempts, b and c: with 2 attempts p < 0.025 still
  passes). v8_ppo_c/last.pt is the V8 student.
- shin_rw 35000+: timeouts 33 -> 18, tip-overs 7 -> 13; landed by drop 5. Under Shin's rule our dev
  394 (v8_r10 396).
- Shin suite (test only, dev seeds 32000+), strict: shin_rw 66, straight 100, wave 33, circle 93,
  zigzag 81, U-turn 100 = 473/600 (78.8 %); Shin's rule 600/600; Shin+soft 599. vs v8_r10 (394):
  rw +16 (p = 0.023), straight +1, wave -6 (p = 0.48), circle +38 (p < 1e-8), zigzag +30
  (p < 1e-5), U-turn same. With 6 tests the fair threshold is p < 0.0083: circle and zigzag pass;
  rw alone does not (but agrees with the keep test). vs teacher v8kfa (395): the student is better
  on zigzag (81 vs 3) and wave (33 vs 26), lower on rw (66 vs 70) and circle (93 vs 96).
- Circle and zigzag were never trained on (Table V paths are test only): generalisation.
- Remaining weak spot: wave (timeout 46, tip-over 20). Fix 1 did not make the drone drop on
  shin_rw; the gains come from fewer timeouts.
- Shin et al. (their rule): rw 91 (ArUco) / 97, straight 98.8, wave 79.1, circle 79.6, zigzag 69.7,
  U-turn 55.0. v8_ppo_c (their rule, dev seeds): 100 on all six. Strict: above their numbers on
  straight, circle, zigzag, U-turn. Different simulator, drone and marker; paper numbers only from
  the final seeds (41000 to 41249).

### 2026-12-09 (afternoon): decisions and checks
- His questions: our paths at 30 s (as Shin's limit): v8_ppo_c 390 safe at 60 s, 6 of them after
  30 s -> 384/400 = 96.0 % at 30 s (exact: the student never sees the clock, the first 30 s are
  the same). Shin suite already uses 30 s and Shin's start rule.
- Speed limits (for the paper): pad ours <= 9 m/s, speed change <= 2 m/s^2, sideways <= 2 m/s^2;
  Shin paths <= 8 m/s (random walk +-0.5 m/s and +-3 deg/s per 0.1 s, turn rate cap 30 deg/s =
  our assumption; straight 8; wave 6 +- 2 m/s, period 3.2 s; circle 4 m/s, R 10 m; zigzag 6;
  U-turn 5). Drone commands: horizontal <= 10 m/s (speed change <= 5 m/s^2), vertical <= 1 m/s,
  yaw <= 60 deg/s.
- Decided: no further improvement attempt (remaining weak spots, for "limitations": Shin's wave
  33 % strict, Shin's random walk 62 to 66 % strict, tip-overs 47 of 127 Shin-suite failures,
  riding on the pad without a motor cut; a touch-detector change = setup change, not done).
- train_ppo_v8.py: training flight seeds + 10,000,000 x --seed (seed 0 unchanged). Sandbox:
  test_v8_5_ppo.py 13 passed (+ seeds per run, no overlap).

### 2026-12-10: seeds 1 and 2 of PPO-c (laptop, ~16 h)
- Own training flights confirmed: training_seed0 15000000 (s1), 25000000 (s2).
- Keep rule per seed (same as seed 0): s1 our dev 392 (vs r10 paired p = 0.73), shin_rw 35000+ 65
  (vs 44, only-r10 10, only-s1 31, p = 0.0015): KEPT. s2 our dev 389 (p = 0.30), shin_rw 66
  (only-r10 11, only-s2 33, p = 0.0013): KEPT.
- Three seeds: our dev 390 / 392 / 389; shin_rw 35000+ 62 / 65 / 66 (round 10: 394 and 44).
  The 35000+ seeds have now been used for 4 PPO decisions (b, c, c_s1, c_s2).

### 2026-12-10: PID baseline tool
- v8/baselines/pid_v8.py (PIDV8, names pid_cam / pid_true [_kp<v>] [_vd<v>]); config_v8.make_teacher
  builds it by name (PID-cam needs the filter setup); eval_v8 accepts the names (--teacher).
- v8/scripts/tune_pid_v8.py: the tuning grid and rule above; writes v8/results/pid_tune/choice.txt.
- Checked: the teacher (teacher_v8.py) reads world.true_state() for the pad position in every
  pad_source mode; only pad velocity / acceleration come from the filter. So it is privileged.
- Sandbox sanity (5 flights per path, before tuning, not a result): PID-true 14/20 (wave 0/5,
  timeouts), PID-cam 9/20 (wave and corners: lost).
- Sandbox tests: test_v8_pid.py 5 passed (names, both versions fly through eval_v8, PID-cam does
  not read the true state, tie rule, tiny tuning run).

### 2026-12-10 (morning): PID tuning result (laptop, our dev, 25 per path, seeds 30000+)
| setting | KP 0.5 | KP 1 | KP 2 |
|---|---|---|---|
| VD 0.3 | 27 | 51 | 36 |
| VD 0.6 | 34 | 53 | 35 |
- Rule -> CHOSEN: KP 1, VD 0.6. Final names: pid_cam_kp1_vd0.6 (fair baseline) and
  pid_true_kp1_vd0.6 (upper bound for this design). KP 1 beats both neighbours clearly.

### 2026-12-10: FINAL TEST script (v8/scripts/final_test_v8.sh; fixed before running)
- Order: ppo_c_s0, pid_cam, r10, ppo_c_s1, ppo_c_s2, teacher (v8kfa, privileged), pid_true.
- Each: our 4 paths seeds 40000 to 40499 (500 per path, 60 s) and Shin suite seeds 41000 to 41499
  (500 per path, 30 s, Shin's start rule). Output v8/results/final/<name>_<ours|shin>_500.*
- A part whose .txt exists is skipped on a restart (an unfinished part is flown again from its
  start: the same flights). The number of workers does not change any flight.
- Sandbox: bash -n; full run with N=1 and stand-in students: all 14 parts ran, a restart skipped all.

### 2026-12-10/11: FINAL TEST RESULTS (v8/scripts/final_test_v8.sh, 8 workers, 10 Dec 11:05 to 23:40)
- All 14 parts complete: 2000 flights per model on our paths (seeds 40000-40499), 3000 on Shin's
  (41000-41499), the same flights for every model. Tables: v8/scripts/final_tables_v8.py ->
  v8/results/final/V8_FINAL_TABLES.md (copy: V8_FINAL_TABLES_2026-12-11.md).
- PPO-c, 3-seed mean [lowest-highest seed]: ours strict 60 s 97.3 [96.8-97.5], 30 s 95.9
  [95.5-96.1], ours Shin rule 98.6; Shin suite strict 79.6 [77.7-81.3], Shin rule 99.6
  [99.5-99.7], Shin+soft 99.4. Dev (seed 0) was 97.5 / 78.8 / 100: dev choices did not inflate.
- Others (strict ours / strict Shin suite / Shin rule Shin suite): round 10 97.2 / 68.3 / 99.3;
  teacher (privileged) 99.3 / 65.8 / 91.8; PID-true 79.9 / 52.8 / 70.3; PID-cam 53.8 / 37.2 /
  42.2.
- Paired (strict): PPO-c vs round 10: ours no difference (p 0.36 to 0.66 per seed), Shin suite
  better for every seed (p < 1e-10). vs teacher: ours teacher better (p ~1e-6 to 4e-10), Shin
  suite PPO-c better (p < 1e-10). vs both PIDs: PPO-c better everywhere (p < 1e-10).
- Per Shin scenario, PPO-c seed 0 vs round 10: random walk +58 (p 1.6e-5), circle +212, zigzag
  +116 (p < 1e-10), wave -30 (p 0.057, not proven), U-turn -6 (p 0.031), straight -3 (p 0.45).
- Shin et al. per scenario (their rule) vs PPO-c (their rule, 3-seed mean): random walk 97 / 91
  (ArUco) vs 99.3; straight 98.8 vs 99.2; wave 79.1 vs 99.7; circle 79.6 vs 100.0; zigzag 69.7 vs
  99.5; U-turn 55.0 vs 100.0. PPO-c STRICT: 72.8, 99.2, 33.8, 93.7, 78.8, 99.2 (above their
  touchdown numbers on straight (about equal), circle, zigzag, U-turn; below on random walk, wave).
- Touching is not landing: of PPO-c's 8966 Shin-rule successes (9000 flights), 7163 are strict-safe;
  speed wave 507 of 1496 (695 timeouts after touching, 287 tip-overs).
- Failures PPO-c (3 seeds): ours lost 83, tip-over 73 of 6000; Shin suite timeout 865, tip-over 682
  of 9000. PID-cam: mostly lost (717 of 924 failures ours; 1501 of 1883 Shin).
- Impact of PPO-c's strict-safe landings (n 12999): median 0.28 m/s, 95th pct 0.65, highest 0.82.
- Claims allowed (simulation only, our rebuild of Shin's simulated scenarios, different simulator /
  drone / marker): see the tables; never "better than Shin et al." without these qualifiers.


### 2026-12-19: FILMS of final test flights (v8/scripts/film_v8.py; his "ok... as you say")
- Choice (his OK to the suggestion): PPO-c seed 0 only; per path one safe landing and one
  "touched but not safe" flight; one mp4 per flight plus one reel.
- Pick rule (fixed before filming, in the script): safe = among safe flights no longer than the
  median safe time, the impact closest to the median safe impact (ties: lowest seed); fail = Shin's
  rule success but strict failure, the most common such outcome on the path, its lowest seed.
  No fail video for straight and shin_straight (no such flight). PPO-c seed 0: 18 videos.
- Exact replay: the final test's own loop (eval_v8.run_task), and the same CHUNK of 10 seeds per
  env. FOUND (sandbox): a flight depends a little on the earlier flights in the same env
  (teacher, shin_uturn 41016 alone: impact 0.732, 2 presses; after 41010..41015: 0.703). The
  cause was not studied. Final test numbers are reproducible: same chunks, same machine. The film
  flies chunk start .. seed and films only the last flight.
- Each video is checked against its final test record (all fields): MATCH / MISMATCH in the file
  name and in videos_<name>.txt. Another machine cannot match (the sandbox draws the camera
  pictures differently: other start tries, other impacts); films must be made on the laptop.
- Filming only reads and renders (hooks after each physics step). Test: the final test loop and
  the film give the same record (end-to-end test, MATCH). Tests: v8/tests/test_v8_film.py (5).

### 2026-12-22 to 23: BC student on the final seeds (added after the final test; his OK 23 Dec)
- Why: a pipeline row for the paper (BC -> DAgger -> PPO). The BC student (round 0,
  v8/results/runs/v8_bc/last.pt, saved 7 Dec, unchanged since) was NOT in the 10 Dec final test.
  It was flown later on the SAME final flights, with the same command as final_test_v8.sh
  (eval_v8, seeds 40000+ / 41000+, 500 per path, 8 workers). final_test_v8.sh is unchanged.
  Files: v8/results/final/bc_ours_500.* and bc_shin_500.*. Say in the paper that it was tested later.

| Rule | Our 4 paths (2000) | Shin's 6 (3000) |
|---|---|---|
| strict | 739 = 37.0 % (34.9-39.1) | 344 = 11.5 % (10.4-12.7) |
| Shin's rule | 1301 = 65.0 % | 1270 = 42.3 % |
| Shin + soft | 1287 = 64.3 % | 1254 = 41.8 % |

- Per path, strict: random 38.4, straight 57.8, wave (left-right) 30.4, corners 21.2; shin_rw 13.4,
  straight 2.0, speed wave 0.6, circle 19.4, zigzag 8.2, U-turn 25.2. Shin's 5 never-trained: 277/2500
  = 11.1 %.
- Failures, ours: lost 922, timeout 173, crash on pad 82, slide 43, ground 29, tip-over 11, not still 1.
  Shin's: timeout 1207, lost 1203, crash on pad 150, slide 43, ground 29, tip-over 19, not still 4, hard 1.
- Landed by touch detector 695 / drop 117 (ours); 404 / 29 (Shin's). Median flight time 22.8 s / 26.6 s.
- Reading: matches dev (152/400 = 38.0 %). BC is below the camera PID (53.8 % / 37.2 %). DAgger is the
  big step (37.0 -> 97.2 %; 11.5 -> 68.3 %); PPO adds on Shin's paths (68.3 -> 79.6 %). BC mostly
  loses the pad (the copying gap). Paired test vs r10 not computed yet (needs the jsonl files).

### 2026-12-26: static tip-over test (v8/scripts/tip_angle.py)
- Drone with motors off on a still pad, put down with a tilt. It recovers from 27 degrees and falls
  over from 28 degrees, sideways and forward. The strict limit stays 30 degrees.

### 2026-12-29: Teacher camera (rules_cam) on the final seeds (added after the final test)
- Why: a reviewer can ask "why learn, if the teacher's rules could use the camera?". The rules are
  TeacherV8, unchanged. Pad position, velocity and acceleration all come from the Kalman filter, the
  drone's own state from env.own(). Nothing was tuned for it. It never taught the student.
- Tool: v8/scripts/final_rules_cam_v8.py. Same final flights (seeds 40000+ / 41000+, 500 per path),
  same onboard rules and referee, flown once on the laptop.
  Files: v8/results/final/rules_cam_ours_500.* and rules_cam_shin_500.*

| Rule | Our 4 paths (2000) | Shin's 6 (3000) |
|---|---|---|
| strict | 1701 = 85.1 % (83.4-86.5) | 1677 = 55.9 % (54.1-57.7) |
| Shin's rule | 1716 = 85.8 % | 2428 = 80.9 % |

- Per path, strict: random 88.8, straight 87.8, wave (left-right) 85.8, corners 77.8; shin_rw 36.8,
  straight 80.6, speed wave 0.8, circle 98.2, zigzag 19.6, U-turn 99.4.
- Failures, ours: lost 286, tip-over 8, timeout 3, crash on pad 2. Shin's: timeout 797, lost 415,
  crash on pad 60, tip-over 30, slide 8, ground 7, not still 5, hard 1.
- By pad speed (straight + left-right): 7-8 m/s 95/127 = 74.8 % (PPO-c 374/381 = 98.2 %); 8-9 m/s
  47/129 = 36.4 % (PPO-c 324/387 = 83.7 %).
- Paired (strict): PPO-c is better in every seed on both sets (p < 1e-47). Teacher camera is clearly
  better only on circle (98.2 vs 93.7, p < 0.006 per seed); U-turn no clear difference.
- Reading: this is the strongest baseline with the same camera. The same rules lose 14 points on our
  paths when the true pad state is taken away. The rules must not be changed after this run.

### 2026-12-29: figures from the laptop
- v8/scripts/trace_v8.py flies two final flights again (PPO-c seed 0, zigzag 41372 safe, 41010
  tip-over; both MATCH the final record). v8/scripts/plot_landing_figure.py draws them.
- v8/scripts/plot_pad_figures.py draws the pad and one camera picture (teacher flight, straight,
  tuning seed 37003, not a final seed).

### 2027-01-01: three complete seeds (BC -> DAgger -> PPO), seed option, BC of seed 1
- Decided: three complete chains. Seed 0 = v8_bc, v8_r10, v8_ppo_c. Seeds 1 and 2 have their own BC,
  DAgger and PPO. Same teacher, same 999 landings. Only the seed changes. All seeds are reported.
- Rule for a PPO run that fails one of its two checks (fixed before the new runs): its last model is
  reported anyway, with the number of runs that passed. This replaces the 9 Dec fallback to DAgger.
- Code: dagger_collect_v8.py has --seed (flight seeds 950000 + 10,000,000 x seed + id), and
  dagger_rounds_v8.sh has the seed as its third argument. Own folders: runs/v8_seed<S>_*,
  dagger_seed<S>, dagger_data_seed<S>. Seed 0 is the default. Sandbox: 10 tests passed; the old and
  the new collector gave the same 12 flights for seed 0 (every saved number).
- BC of seed 1 (v8_seed1_bc, --seed 1, other settings as v8_bc): 20 epochs, 22 min.
  Dev (our 400 flights, seeds 30000+): 130/400 safe = 32.5 % (28.1 to 37.2). Seed 0: 152 = 38.0 %.
  Per path: random 35, straight 44, wave 28, corners 23. Failures: lost 174, timeout 62, crash on
  pad 16, slide 10, ground 4, tip-over 3, not still 1.

### 2027-01-02: PPO of seed 1 (v8_seed1_ppo_c), final test script for new seeds
- `python -m v8.scripts.train_ppo_v8 --init v8/results/runs/v8_seed1_r7/last.pt --name v8_seed1_ppo_c
  --seed 1 --ref-kl-target 3.2`: all 600 rounds, 1,843,200 steps, no guard stop. Settings as v8_ppo_c.
- Check 1, our dev 400 (seeds 30000+): 388/400 = 97.0 % (limit 388): PASS. Random 97, straight 99,
  wave 98, corners 94. Failures: tip-over 7, lost 4, not still 1.
- Check 2, shin_rw 100 (seeds 35000+): v8_seed1_r7 50, v8_seed1_ppo_c 69, p < 0.05: PASS. Timeouts
  35 -> 9, tip-overs 7 -> 12.
- New: v8/scripts/final_test_seeds_v8.sh <seed> <best DAgger round> [workers]. Same final flights and
  command as final_test_v8.sh (unchanged). Output v8/results/final/seed<S>_<bc|dagger|ppo>_*.
