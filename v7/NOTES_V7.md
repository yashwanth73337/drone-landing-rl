# V7 notes: moving pad with speed changes, waves and corners (after v6_drop)

Living notes for Stage 2 (V7). Newest results at the end of section 4 (the dated log).
**How to add notes:** add a new dated entry at the END of section 4 (`### YYYY-MM-DD ...`),
update the results table (section 5) and the open problems (section 8). Keep old entries:
they are the history. Simulation only. Numbers are from Yashwanth's laptop unless marked
"sandbox" (Claude's cloud copy of the code).

Repo: github.com/yashwanth73337/drone-landing-rl. V7 code lives in `v7/` (it imports the
unchanged V6 modules from `v6_drop/`; no V6 file was edited). Results live in `v7/results/`
(git-ignored, laptop only).

---

## 1. Where V7 started

**Stage 1 (V6, `v6_drop/`, done and reported 19 Nov 2026):** vision-only landing on a pad
moving in a STRAIGHT line at a constant 0 to 4 m/s. Pipeline: privileged teacher, demos with
DART troubles, behaviour cloning (BC), DAgger 4 rounds, PPO 300 rounds with an asymmetric
critic, drop shield 0.8 m/s, onboard touch detector, referee with 5 safety checks. Final
test (fresh seeds 20000 to 20499, 3 training seeds): 1497/1500 = 99.80 %.

**Supervisor meeting, 19 Nov 2026 (for the AIR paper):** faster pad, zigzag (wave) motion,
90 deg turns (corners), a PID baseline for comparison. Simulation only. Experiments until
10 Dec, paper from 11 Dec (AIR last date 31 Dec 2026).

---

## 2. Settings (decisions, with dates)

| Topic | Decision | Date |
|---|---|---|
| Method | Same pipeline as V6 (teacher, demos, BC, DAgger, PPO, shield, touch detector, referee) | 19 Nov |
| Pad motion | Random driver: keep speed, speed up, slow down, smooth wave, 90 deg corners (brake, turn, speed up). Speed changes and sideways acceleration at most 2 m/s^2 | 19 Nov |
| Named test paths | (1) straight, (2) wave, (3) corners (left and right); plus "random" (the driver) | 19 Nov |
| Pad top speed | 9 m/s (lab drone max 10 m/s; must be faster than the pad) | 19 Nov; confirmed 20 Nov |
| Drone start | Almost at rest (+-1 m/s), as Stage 1. No running start (he rejected it) | 19 Nov |
| Flight time limit | 60 s (600 decisions) | 20 Nov |
| Drone | S500 size (skids, standing height 0.22 m); LMF2 mass/motors kept | 19 Nov |
| Camera | 2-axis gimbal (steady in pitch and roll, yaw follows the drone). 45 deg first, **60 deg from 20 Nov 22:00**; **tilt by height from 25 Nov** (section 4) | 19 to 25 Nov |
| Drone speed limits | vx, vy +-10 m/s; vz +-1 m/s; yaw +-60 deg/s | 19 Nov |
| Speed-change limit | 3 m/s^2 (rate 0.3 m/s per decision) | 20 Nov |
| Referee check 5 | Against the pad point velocity under the drone (turning pad) | 20 Nov |
| Reward (step R) | V6 reward, except unsafe landing -8 (was -3) and hard landing -8 - 2 x (impact - 1), floor -10 | 24 Nov |
| PID baseline | PID-cam (camera + IMU, fair) and PID-true (true state, upper bound). NOT built yet | 19 Nov |
| Rebuild of seed 0 | "Fix once, from scratch": one setup "rb" for EVERY stage (design `claude/V7_REBUILD_DESIGN_2026-11-25.md`) | 25 Nov 23:42 |
| rb camera | Lens 120 deg (ASSUMPTION, lab camera not measured) + gimbal schedule; default k70to45 (70 deg below 1 m, 60 at 3 m, 45 from 6 m); final choice from the camera study | 25 Nov |
| rb blind-climb rule | Blind 0.5 s after a camera skid height below 1 m -> climb 1 m/s, no drop, until read again or 1.5 m; inside the env (like the shield), in every stage | 25 Nov |
| rb student rules everywhere | Shield 0.8 + touch detector also in demos and DAgger (T2's demos/DAgger used the perfect touch and a fixed 60 deg camera) | 25 Nov |
| rb helper | Also predicts pad acceleration (body x, y) and turn rate ("padacc", training only) | 25 Nov |

**Seeds (never reuse):** dev 30000+; final test 40000 to 40499; teacher study grid 32000+,
check 33000+, images 34000+, sandbox tuning 31000+, 35000+; demos 500000+; DAgger round N:
600000 + 10000 x N (610000, 620000, ...); PPO training flights 3,000,000 + 1,000,000 x run
seed + 100,000 x worker + k (the per-seed part from 25 Nov, S4s; NOT on the laptop yet, waits
for seeds 1 and 2). Rebuild rb: demos 700000+, DAgger 800000 + 10000 x round + i, camera
study 36000+, failure study and dev 30000+ (paired with T2).

---

## 3. Code map (`v7/`)

| File | What |
|---|---|
| `config.py` | Fixed settings; `make_env(student_rules=...)`; `make_teacher("v7"|"view")`; one teacher per data folder (`teacher.txt`) |
| `envs/platform_v7.py` | Pad driver (random + named paths), up to 9 m/s |
| `envs/s500.py`, `assets/s500.urdf` | S500 shape (skids, 0.22 m standing height) |
| `envs/gimbal_camera.py` | Gimbal camera, marker reading; `set_pitch()` (25 Nov) |
| `envs/world_v7.py` | World: pad, drone, camera, referee; `GIMBAL_SCHEDULES` (25 Nov) |
| `envs/landing_env_v7.py` | Gym env (actions +-10 m/s, 600 steps, priv for the critic) |
| `envs/reward_v7.py` | V6 reward with the 0.22 m height and the step R end marks |
| `experts/teacher_v7.py` | Privileged teacher (S2a) |
| `experts/teacher_view_v7.py` | View-keeping teacher (S2', 21 Nov) |
| `experts/troubles_v7.py` | DART troubles for demos |
| `scripts/teacher_study_v7.py` | Teacher study (grid / check / images; `--teacher view`) |
| `scripts/record_demos_v7.py` | Demos with images (`--teacher`) |
| `scripts/train_bc_v7.py` | BC (V6 trainer, V7 numbers), `--blind-mask` |
| `scripts/train_aux_v7.py` | BC/DAgger training with the HELPER task (S4h, 22 Nov) |
| `scripts/dagger_collect_v7.py` | DAgger collection (`--beta`, `--teacher`) |
| `scripts/eval_student_v7.py` | Dev test: 4 paths, student rules (`--gimbal-schedule`) |
| `scripts/train_ppo_v7.py` | PPO (V6 PPO pieces; `--reward-source`, `--critic-rewarm`, `--gimbal-schedule`, `--seed`) |
| `scripts/diag_student_v7.py` | Flight diagnostic, student vs teacher every 0.5 s (`--teacher`, `--mode`, `--pad-speed`, `--tag`; output `diag_<ckpt stem><tag>.txt`) |
| `scripts/diag_view_v7.py`, `diag_inputs_v7.py` | Error by visibility; input check |
| `scripts/study_failures_v7.py` | Failure study: re-flies the dev test read-only, records landings at the cut/crash, camera before it, where the pad left the picture (25 Nov) |
| `envs/blind_climb_v7.py` | F1 blind-climb rule (25 Nov); inside the env with `blind_climb=` (R1) |
| `scripts/build_data_v7.py` | V6 dataset builder + extras.npz (padacc, seen) + setup.txt (R1) |
| `scripts/camera_study_v7.py` | Camera study: teacher with troubles, 3 cameras, same seeds (R2) |
| `config.py` SETUPS, CAMERAS | Setup "rb"; `make_env(setup=)`, `make_teacher(kind, setup=)`, setup files and checkpoint setups (R1) |
| `tests/test_s*.py` | One test file per step; run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v7/tests/...` |

---

## 4. Dated log

### 2026-11-19: plan, S0, S1a to S1c (build)
- Plan `claude/V7_PLAN_2026-11-19.md` (project). S0: code check of every V6 place that
  assumed a straight line, constant speed, 0 to 4 m/s, +-6 m/s, 30 s, fixed camera, old legs.
- S1a pad driver (71ba57d), S1b S500 shape (0f462f7), S1c gimbal camera (ef03479).
- Findings: S500 can TIP on a forward/backward speed mismatch at touch (0.3 m/s rocks 7 deg,
  1.0 m/s flips); gimbal at 60 deg sees ~1.9 x height ahead; pad friction holds a landed drone
  up to 4.9 m/s^2 (pad max 2 m/s^2).

### 2026-11-20: S1d, teacher study, settings fixed, demos, BC, DAgger at 45 deg, switch to 60 deg
- S1d world + env (ac45f88): 44 decisions/s with images, 870 headless (laptop).
- S2a teacher (e2e7bbd): speed-change learning 0.2 s, lead 0.3 s, lowest-point height,
  safe30m drop rule, wait/abort.
- S2b teacher study (d4cf8d1, af71b90): 3 m/s^2 / 9 m/s 791/800 = 98.9 %; 5 m/s^2 worse.
  Fresh check 1977/2000 = 98.85 %; with images + detector + shield 100/100 at 45 and 60 deg.
  **Settings fixed** (section 2).
- S3a demos (2834b39): 1200 attempts, 1174 kept, 197,004 samples. S3b BC (0951c03): val
  MAE vx 0.64 m/s. S3c dev test (7fe3f4a). BC dev 0/400.
- S3 diagnostic (e04054c): student memory fine; it overshoots, then flies away blind.
- S4a DAgger collector (88121c8), S4b beta mixing (b3ff6b9), S4c blind mask (fda1a76:
  no loss after 3 s without the pad in view), input check (b0aaf0e: the student really uses
  the camera, not a copycat).
- DAgger at 45 deg: r1 1, r2 0, r2m (blind mask) 0, r3m 1 /400. Failure: small overshoot
  or swing at low height, the pad goes under the 45 deg camera, no recovery.
- **Camera to 60 deg** (f8fc550, 22:15). p60: BC 0, r1 1, r2 2 /400.

### 2026-11-21: root cause, view-keeping teacher, helper task proposed
- Heading diagnostic (55fe03f): **the teacher flies where the camera cannot see.** From
  rest it falls 6 to 16 m behind a fast pad (beyond the camera's reach) and acts on turns
  and speed changes out of view. Labels there are impossible for a camera-only student.
- **S2' view-keeping teacher** (6caeb00), his "yes view keeping": only while far, (1) climb
  to 0.625 x distance (cap 6 m, 1 m/s) so the pad stays below the top edge of the picture,
  (2) nose toward the pad beyond 6 m. Near the pad exactly the old teacher.
  Sandbox: markers read to ~8 to 9 m slant (so the 6 m cap). Laptop check 1978/2000 = 98.9 %;
  images 100/100; pad in view while far 75.7 % (old ~50 %).
- S3v (8140bcf): `--teacher view` in demos, DAgger, diagnostic.
- p60v (60 deg + view teacher): demos 1170 kept (206,514 samples), BC 0, r1 1, r2 5, r3 7.
  Collection got much better (mixed safe 58 -> 75 -> 81 %, gap to teacher vx 1.60 -> 0.61).

### 2026-11-22: helper task works, beta 0.2 works, disk full
- **S4h helper task** (33d86e0): during training only, an extra head predicts the pad's
  position and speed relative to the drone (the recorded "priv"); loss + 0.1 x MSE. The
  flying network and its inputs do not change.
  Control test (same data r1 to r3, same start, 8 epochs): control 2 vs helper 15 /400,
  McNemar 15 vs 2, **p = 0.0023**.
- r4aux (beta 0.5): 9 (vs 15, p = 0.31). Diagnostic: reaches the pad, swings +-1 m along
  the path, sits 0.3 to 0.7 m to the side, never drops.
- Disk full (111 MB left): dataset build crashed ("Bus error"). Old built datasets
  (45 deg, old p60) proposed for deletion (raw recordings kept). Check `df -h ~`.
- **beta 0.2** (student flies 80 %): r5aux 41, r6aux 59, r7aux 96 /400.

### 2026-11-23: DAgger plateau
- r8aux 125, r9aux 125 /400 (31.2 %). Drop recall in training falls each round (44 -> 28 %).
- Wave diagnostic (r8aux): follows the pad well for up to 50 s, but the drop gate never holds
  (sideways lag 0.5 to 1.4 m in turns): timeouts. Remaining gap = precision near the pad.

### 2026-11-24: step R, PPO
- **Step R** ("yes R"): he asked for a more negative hard landing. Final: unsafe -8, hard
  -8 - 2 x (impact - 1) floor -10; rest as V6. Order: success > timeout > unsafe > hard > crash.
- **S4p PPO** (df103a7): V6 PPO pieces; V7 env with student rules and air-drop bonus;
  12 workers, 256 steps, 300 rounds, ~182 decisions/s, ~2 h.
- **ppo_p60v_s0 (from r9aux), r0299: 263/400 = 65.8 %** (61.0 to 70.2): slow pads 90.5 %,
  medium 80.7 %, fast 46.4 %; timeouts 124 -> 8; lost 87 (73 on fast pads).
- Diagnostic r0299: on fast pads the pad gets ~15 m ahead from rest; at 60 deg the camera
  sees ~11 m ahead even at 6 m height; the blind student wobbles (yaw +-50 deg/s) instead of
  chasing straight. Corners: lands while the pad brakes (slide) or drifts ahead (pad under
  the camera), then turns the wrong way.
- S4q (1ec504c): `--reward-source true` (progress from the simulator truth; training only),
  `--critic-rewarm N`, `--resume X --name NEW`.

### 2026-11-25: A/B, gimbal tilt, one-phase recipe, 98 % target
- A/B, 150 more rounds from r0299: A camera reward 234 (worse, p = 0.008 vs r0299);
  B true-state progress 258 (vs A p = 0.03; vs r0299 p = 0.71). Lesson: stop at 300 rounds
  with the camera reward; true-state progress keeps longer training stable; fast pads not fixed.
- **S4g gimbal tilt by height** (0b0a12f), his "yes gimbal": 60 deg below 3 m, 45 deg above
  6 m, linear between (height = body above the pad top minus 0.22 m). At 15 m behind and 6 m
  high, the pad is in the picture only with the tilt. Starts are chosen at 60 deg, so every
  seed starts at exactly the same place (paired tests). 3 of 60 starts begin with the pad
  outside the first picture.
  - T1 r0299 with the tilt, no training: 276 (69.0 %), fast pads 55 % (p = 0.29 vs r0299).
  - **T2 ppo_p60v_s0_true_g r0449 (r0299 + 150 rounds, true-state progress, tilt): 290/400
    = 72.5 %** (67.9 to 76.6). vs B (same but no tilt): 80 vs 48, **p = 0.006**. vs r0299:
    p = 0.02. Slow 93.5 %, medium 79 %, fast 60 %; corners 50 %.
  - One-phase recipe ppo_p60v_g_s0 (450 rounds from r9aux, tilt + true-state): 274 (68.5 %);
    vs T2 68 vs 52, p = 0.17; medium 88 % but fast 46 % with 30 fast-pad timeouts.
- S4s seed fix (sent, not yet committed): `--seed N` also moves the training flights.
- **Target set by Yashwanth: at least 98 % with ONE seed before training seeds 1 and 2.**
  Next: a failure study of T2's 110 failed dev flights (section 8).

### 2026-11-25 (evening): failure study, F1 rule, visibility map, rebuild decided
- **Failure study** (`study_failures_v7.py`, all 400 dev flights of T2, his choice; 400/400
  reproduced). Failures happen in the LAST METRE: 35 of 56 lost flights lost the pad within
  1.5 m and below 0.5 m (34: pad behind or under the camera; 24 began with corner braking);
  crash into the pad 17/17 and slide off 13/14 camera-blind at the last decision. No safe
  landing came after >= 0.5 s without a reading; 15 of 47 accidents did. Accidents were
  mostly behind and slower than the pad; lost flights ahead of it. A camera speed rule
  ("go around above X m/s") separates badly (X = 1.0: 15/47 accidents, 13/290 safe blocked).
  Drop landings 95 % safe, touch-detector landings 88 %.
- **F1 blind-climb rule on T2, no training** (`--blind-climb`, his "yes"): 282/400 (40 fixed,
  48 broken, p = 0.46). Landing accidents 47 -> 23 (crash into the pad 17 -> 2), but lost
  56 -> 71, timeout 7 -> 24; the rule acted in 279 flights. T2 never practised with it.
- He: "let's train it properly", "whatever rules we add now, use them from scratch",
  "anticipate mistakes, do proper research, fix once and for all".
- **Visibility map** (sandbox, level drone, standing pad): the 60 deg / 90 deg-lens camera is
  blind whenever the drone is > ~0.4 m AHEAD of the pad centre, at ANY height (bottom edge
  2 deg behind straight down): climbing cannot fix the lost case. A 120 deg lens at 70 to 75 deg
  reads the pad from 1.2 m behind to ~1 m ahead at 1 m height. Cost: markers smaller (fx
  256 -> 148 px), far reading ~4 to 6 m instead of ~4 to 8 m. Shin et al.'s real drone also
  loses the pad when the platform brakes, climbs to see it, then lands.
- **Design** `claude/V7_REBUILD_DESIGN_2026-11-25.md` (project): C1 wide lens + gimbal schedule
  (camera study first), C2 blind-climb in every stage (climb to 1.5 m), C3 teacher for the new
  camera + check, C4 helper also predicts pad braking/turning; T2's recipe; gates per stage.
  He: "ok, your take, assume" (all C1 to C4; 1.5 m; 120 deg lens as an assumption).
- **R0 code check**: T2 learned in three setups (demos/DAgger: fixed 60 deg + perfect touch,
  no shield; PPO phase 1 fixed 60; phase 2 + tests: tilt + touch detector + shield). Decision:
  ONE setup "rb" in every stage, recorded in each data folder and checkpoint.

### 2026-11-26: R1 build (sandbox; tests in `tests/test_r1_rebuild.py`)
- Gimbal camera lens setting (default 90 = old); schedules with points (`k70to45`); starts
  always chosen with the old geometry (60 deg, 90 deg lens) so rb flights pair with T2.
- Blind-climb rule inside the env (`blind_climb=`); flies exactly like the F1 loop (test).
- `padacc` observation (training only); helper predicts 11 numbers when the data has it.
- `config.SETUPS["rb"]`, `make_env(setup=)`, `make_teacher("view", setup=)`; setup.txt per
  data folder; checkpoints store their setup; every script refuses mixing (old students in
  rb, rb students in old tests).
- View teacher: top-edge math uses the lens and the schedule; height cap 4 m for the wide lens.
- `--setup rb` in record_demos, dagger_collect, train_ppo, eval_student, study_failures;
  `build_data_v7` (extras.npz: padacc, seen); blind mask from the recorded camera reading.
- `camera_study_v7.py`: teacher WITH demo troubles, cameras now / w60 / w70, same seeds.

---

## 5. Dev results (eval_student_v7, 400 flights: 4 paths x 100, seeds 30000+)

| Student | Camera | Safe /400 | % | slow 0-3 / mid 3-6 / fast 6-9 m/s | lost / timeout |
|---|---|---|---|---|---|
| Teacher (true state, headless check) | n/a | 1977/2000 | 98.85 | | |
| BC 45 deg, DAgger r1 to r3m | 45 | 0 to 1 | ~0 | | |
| BC 60, r1, r2 (old teacher) | 60 | 0, 1, 2 | ~0 | | |
| p60v BC, r1, r2, r3 (view teacher) | 60 | 0, 1, 5, 7 | ~1 | | |
| r3aux (helper) / r3c control | 60 | 15 / 2 | 3.8 / 0.5 | 10/50, 5/149, 0/201 | 329 / 46 |
| r4aux (beta 0.5) | 60 | 9 | 2.2 | | 282 / 97 |
| r5aux, r6aux, r7aux (beta 0.2) | 60 | 41, 59, 96 | 10.2, 14.8, 24.0 | r7: 43/52, 34/142, 19/206 | r7: 145 / 147 |
| r8aux, r9aux | 60 | 125, 125 | 31.2 | r9: 39/50, 48/142, 38/208 | r9: 143 / 124 |
| PPO s0 r0299 (camera progress) | 60 | 263 | 65.8 | 57/63, 117/145, 89/192 | 87 / 8 |
| A: +150 camera | 60 | 234 | 58.5 | | 88 / 5 |
| B: +150 true-state | 60 | 258 | 64.5 | | 90 / 4 |
| T1: r0299 with tilt, no training | tilt | 276 | 69.0 | 58/64, 113/145, 105/191 | 69 / 17 |
| **T2: +150 true-state with tilt** | tilt | **290** | **72.5** | 58/62, 118/149, 114/189 | 56 / 7 |
| One-phase 450 rounds, tilt + true | tilt | 274 | 68.5 | 57/62, 127/144, 90/194 | 66 / 34 |
| F1: T2 + blind-climb rule (3 m), no training | tilt | 282 | 70.5 | 48/59, 118/143, 116/198 | 71 / 24 |

T2 by path: straight 89, random 73, wave 78, corners 50. T2 failures (110): lost 56
(corners 34), crash into the pad 17, slide off 14, tip over 12, timeout 7, crash ground 3,
not still 1. Landed by touch detector 213, own drop 107; mean impact 0.32 m/s, max 0.75.

---

## 6. What we learned (keep)

1. **A privileged teacher must not rely on what the camera cannot show.** The old teacher
   chased far behind and reacted to things out of view; the student could not copy that.
2. **The helper task (predict the pad's position and speed) is a big gain** for a
   camera-only student (p = 0.0023 in a controlled test).
3. **Let the student fly in DAgger** (beta 0.2 instead of 0.5) once it can follow the pad:
   its own mistakes then get labels (9 -> 41 -> ... -> 125).
4. **DAgger alone plateaued at ~31 %**; PPO took it to ~66 % (timeouts 124 -> 8).
5. **Longer PPO with the camera-based progress reward made it worse**; true-state progress
   (training only) keeps it stable but did not fix fast pads by itself.
6. **The camera's reach limits fast pads.** Tilting the gimbal up when high is a clear gain
   (p = 0.006).
7. About 60 flights switch between safe and unsafe from one student to another: use paired
   tests on the same seeds, and several training seeds for the paper.
8. **Failures are in the last metre** (T2 failure study): a forward-looking camera cannot see a
   pad that is behind the drone, and the student never learned to recover when blind and low.
9. **Train as you test.** T2 learned with a different camera and different landing rules than
   it was tested with. A rule added after training (F1) halved accidents but broke recovery.
10. Practical: files sent from the phone go to the phone; `nohup` hides output (read the
   summary files); run dependent commands one at a time; watch the disk.

---

## 7. How to run (laptop, repo root, venv active)

```
# dev test (400 flights, ~10 min); add --gimbal-schedule h3to6 for the tilt
python -m v7.scripts.eval_student_v7 --ckpt <ckpt.pt> --n 100 --workers 4 [--gimbal-schedule h3to6]
# PPO from a student (~2 h for 300 rounds)
nohup python -m v7.scripts.train_ppo_v7 --init <student.pt> --name <run> --workers 12 --rounds 300 > v7/results/p60v/<run>.log 2>&1 &
# continue a PPO checkpoint into a new folder (T2 recipe)
nohup python -m v7.scripts.train_ppo_v7 --resume <run>/r0299.pt --name <new> --workers 12 --rounds 450 --critic-rewarm 5 --reward-source true --gimbal-schedule h3to6 > v7/results/p60v/<new>.log 2>&1 &
# flight diagnostic (3 flights, student vs teacher)
python -m v7.scripts.diag_student_v7 --ckpt <ckpt.pt> --teacher view --skip-a --mode straight --pad-speed 8 --tag _fast
```
Paired check (McNemar) between two dev result files: load both `dev_*.jsonl`, key by
(mode, seed), count flights safe in only one, `scipy.stats.binomtest(i, i + j, 0.5)`.

---

## 8. Open problems and next steps (as of 26 Nov)

- **Goal (his): >= 98 % on dev with one seed** before seeds 1 and 2. Now 72.5 % (T2).
  The privileged teacher itself is 98.85 %.
- **Rebuild of seed 0 in setup rb** (design `claude/V7_REBUILD_DESIGN_2026-11-25.md`):
  R2 camera study -> choose the camera; R3 teacher check (>= 98.5 %); R4 demos + build + helper
  BC; R5 DAgger (beta 0.2, last.pt, stop after 2 rounds without gain, max 10); R6 PPO 300
  (camera progress) + 150 (true-state progress, critic rewarm 5); R7 dev test + failure study +
  McNemar vs T2. Decision point 1 Dec: the paper uses the better of T2 and rb.
- Recipe for seeds (when allowed): two-phase as T2 (300 rounds camera progress fixed 60,
  then 150 rounds true-state + tilt), with the S4s seed fix.
- Not started: S5 PID baseline (PID-cam, PID-true); final test on seeds 40000 to 40499;
  update of `claude/V7_PLAN_2026-11-19.md`.

## 9. Do not claim
- Not "works on a real drone" (simulation only). Not "better than Shin et al.".
- No speed or path result before a test on fresh seeds (dev numbers are development only).
- Paper numbers only from `eval_student_v7` dev/final tests, never from training exams.

---

## 10. 26 Nov to 4 Dec: rebuild rb, Shin et al. check, paper plan, A1

**Rebuild rb (seed 0), done.** Setup rb (v7/config.py SETUPS): 120 deg lens, 640 x 400 picture,
gimbal 60 deg below 3 m and 45 deg above 6 m, blind-climb rule (top 1.5 m), student rules in
every stage, padacc helper targets, view teacher with height cap 4 m. Demos, BC with helper,
DAgger rounds r1 to r9 (kept r7), PPO 300 rounds (camera progress) + 150 rounds (true-state
progress, critic rewarm 5).
- Dev test (seeds 30000+, 400 flights, strict rule): `runs/ppo_rb_s0_true/r0449.pt` 299/400 =
  74.8 % (r0299: 297). T2 290/400. McNemar rb vs T2: p = 0.45 (not significant).
- Lost flights 56 (T2) -> 8 (rb): the wide lens and the blind-climb rule work.
- rb failures: timeout 44 (40 on fast pads 6 to 9 m/s: the drone follows 0.5 to 1 m behind,
  low, sees the pad, presses drop in almost none), tip over 21, slide off 19, crash 9, lost 8.
- Checked 4 Dec: the teacher's "wait" rule does NOT explain the timeouts. Fast pads stay at
  ~60 % in every version: a precision limit at high speed, not a simple bug.

**Shin et al. (RA-L 2026), read in their PDF.** Table I: altitude U(2, 8) m, sideways U(-3, 3) m,
yaw misalignment U(-60, 60) deg, pad start speed U(0, 8) m/s; every 0.1 s speed +U(-0.5, 0.5)
m/s and turn rate +U(-3, 3) deg/s. Table II: drone start speed U(-1, 1) m/s, turn rate
+-10 deg/s. 30 s limit. Success = first contact with the pad's upper surface (no impact limit,
no after-touch check). Table IV: 97 % (full), 91 % (ArUco variant). Table V (1000 episodes):
straight 8 m/s 98.8, linear acceleration wave 79.1, circle 79.6, zigzag 69.7, U-turn 55.0,
boat 99.5. Speed cap and turn-rate cap are NOT stated.

**Paper plan (agreed 4 Dec, "1..ok"):** `claude/V7_PAPER_PLAN_2026-12-04.md`. Target AIR, submit
by 31 Dec. Track A: Shin benchmark (A1 build, A2 dev eval, gate G1 ~6 Dec, maybe A3 fine-tune).
Track B: PID baselines, seeds 1 and 2, final test on fresh seeds (40000 to 40249 ours,
41000 to 41249 Shin suite), figures. Track C: writing from 14 Dec. Sharing with the
supervisor: later ("we will see").

**A1 (4 Dec): Shin et al. test-only scenarios.** Never used in training.
- `platform_v7.py`: TEST_MODES = shin_rw (their random walk; our assumptions: speed in [0, 8],
  turn rate within +-30 deg/s), shin_straight (8 m/s), shin_wave (speed 6 +- 2 m/s, period
  3.2 s), shin_circle (4 m/s, radius 10 m), shin_zigzag (6 m/s, heading +-45 deg, 30 deg/s turns,
  legs 3 s), shin_uturn (5 m/s, 1.5 s straight, 180 deg at ~25 deg/s). Table V numbers are READ
  FROM THEIR FIG. 9 (approximate; say so in the paper). Boat skipped (our pad is flat).
- `world_v7.py`: reset(start, horizon). shin_* modes use their start rule and 30 s; our paths
  keep ours and 60 s. Every flight records its first contact (info["first_contact"]).
- `eval_student_v7.py`: `--suite shin` (seeds 32000+, files "_shin"), `--teacher view`, new
  record fields first, first_s, touch_imp, shin_ok, shin_soft; three-rules table (Shin, Shin +
  impact <= 1 m/s, ours).
- Checked: our 4 pad paths give the same tracks as before A1 (pinned in the test); 24 teacher
  flights (rb and old setup, 4 paths x 3 seeds) identical step by step before and after A1.
- Tests: `v7/tests/test_a1_shin.py` (8 tests).

## 11. Do not claim (added 4 Dec)
- Not "same simulator as Shin et al.": same scenario numbers and success rule, different code,
  drone, markers. Table V paths are approximations from their Fig. 9.
- Never put our strict rule number next to their touchdown number as if they were the same rule.

## 12. 4 Dec: A2 (Shin suite dev test) and A3 (fine-tune design)

**A2** (`eval_student_v7 --suite shin --n 100`, seeds 32000+, 600 flights per model):

| Model | Shin's random walk, their rule | All 6, their rule | All 6, our strict rule |
|---|---|---|---|
| rb seed 0 (r0449) | 50 % | 55.5 % | 38.3 % |
| T2 (r0449) | 48 % | 63.3 % | 37.3 % |
| teacher (rb camera) | 61 % | 43.5 % | 39.7 % |
| Shin et al. | 91 % (ArUco), 97 % (full) | | |

- Gate G1 FAILED (rb 50 % < 91 %) -> A3.
- rb failures: timeout 201, lost 127 (of 600). Speed wave 0 % for every model (our wave is read
  from their Fig. 9: 4 to 8 m/s, period 3.2 s, up to 3.9 m/s^2; maybe harsher than theirs).
- The teacher scores 0 % on wave, circle, zigzag. Sandbox check: on the circle it hovers 3 cm above
  the pad for 19 s and never drops (following a 4 m/s, 10 m circle needs ~9 deg lean; its drop
  gate allows 8 deg); on the wave it waits forever (the pad never stops speeding up / slowing down,
  A_CALM 1 m/s^2); on the zigzag it cannot match the pad's speed in the turns. The students copied
  this caution.
- Same flights, two rules: T2 circle 88 % (Shin) vs 43 % (ours), zigzag 56 vs 9; rb zigzag 65 vs 28.
  Touchdown success overstates safe landing (paper claim 3).
- Shin et al. train PPO from scratch on exactly the random walk (curriculum on platform motion,
  asymmetric critic, learned estimator), 3.5 h on an RTX 4090 with many parallel simulators. Our
  students never saw their starts (8 m, +-60 deg) or their pad motion (5 m/s^2, always turning).

**Reward flaw found (4 Dec, my mistake in the step R note):** with gamma 0.99, hovering near the pad
forever is worth only ~-1 (not -6), so PPO tries to land only when P(safe) > ~1/3. This explains the
timeouts behind fast pads (dev 40 of 44; Shin suite 201 of 600). Correction written in reward_v7.py.

**A3 design (his "yes", 4 Dec):** PPO fine-tune of rb, from r0449 (--resume), setup rb, true-state
progress, critic re-warm 5, 200 more rounds:
- training mix: random 0.5 + shin_rw 0.5 (shin_rw brings their start rule and 30 s);
  Table V cases stay test only;
- time cost 0.01 -> 0.03 per step (one reward change; hovering forever ~-3, try when P > ~1/4);
- exams also fly 25 shin_rw flights on seeds 34000+ (dev 32000+ and final 41000+ untouched).
- Decided before the result: use the LAST checkpoint; keep it only if it is better on the Shin
  suite (dev seeds 32000+) and not worse than 290/400 on our dev test (30000+). If timeouts stay
  high: add a real timeout penalty with "time left" for the critic (option B).
- Code: train_ppo_v7 --train-mix / --time-penalty / --exam-shin; reward_v7 time_penalty;
  landing_env_v7 time_penalty. Tests: v7/tests/test_a3_mix.py (6 tests). Defaults = as before.

## 13. 5 Dec: A3 result (kept), Check 2, A4 design

**A3 result** (last checkpoint `runs/ppo_rb_s0_a3/r0649.pt`, decided before the run). KEPT (both parts
of the agreed rule):

| Test (paired, same seeds) | rb r0449 | A3 r0649 | McNemar p |
|---|---|---|---|
| our dev 30000+, strict | 299/400 | 318/400 (79.5 %) | 0.059 |
| Shin suite 32000+, strict | 230/600 | 272/600 | 0.0006 |
| Shin suite, Shin's rule | 333/600 | 378/600 | < 0.0001 |

- Our dev under Shin's rule: 374/400 = 93.5 % (random path 100 %). Shin's random walk: 64 % (their
  rule), 31 % (ours); wave 0 %. Dev flight time median 13.6 s (was ~20 s).
- Exams (25 shin_rw flights, seeds 34000+): top touch 68 % (rounds 459 to 549) -> 78 % (559 to 649);
  strict safe flat 32 -> 39 %; our 4 paths flat 75 to 81 / 100. Most of the gain came in the first
  10 rounds (the time cost).

**Check 2** (eval records start and end; re-fly of A3 gave the same totals): 110 of the 112 lost
Shin-suite flights start above 6 m (6 to 8 m: 240 flights, 66 safe, 110 lost; below 6 m: 2 lost).
Start yaw hardly matters. Lost high starts: marker seen in 7 % of steps (safe ones 70 %), lost after
3 to 10 s, still 4 to 9 m high. Sandbox: the pad is in the first picture in every high start and
~80 % give a confident reading. So the drone sees the pad, but the pad (6 to 8 m/s) drives out of
reading range while the drone (almost at rest) speeds up. Timeouts (157) follow fast pads instead.
Note: the sandbox renderer picks different starts than the laptop for some seeds (marker reading
in the start check differs), so sandbox flights are not the laptop's flights.

**A4 design (his "sure", 5 Dec):** setup rb5 = rb with the speed-change limit 5 m/s^2 (rate_xy 0.5).
Measured (full forward command from rest, the drone's ~0.5 s lag included): extra gap until it
matches the pad: 6 m/s pad 9.3 m -> 6.8 m; 8 m/s pad 15.2 m -> 10.7 m (reading range ~9 m). So it
helps, but at 8 m/s the gap is still past the reading range. PPO --resume from A3 r0649 into rb5,
same mix and time cost, critic re-warm 5, 200 rounds. Decided before the result: last checkpoint;
keep only if Shin suite strict > 272/600 AND our dev >= 310/400. Risk: the S2b teacher study found
5 m/s^2 a little worse on our paths.

## 14. 5 Dec: A4 result (kept), A5 design (zoom + difficulty levels)

**A4 result** (`runs/ppo_rb5_s0_a4/r0849.pt`, setup rb5). KEPT (Shin suite strict 336 > 272; our
dev 313 >= 310):

| Test (paired) | A3 | A4 | McNemar p |
|---|---|---|---|
| our dev, strict | 318/400 | 313/400 (78.2 %) | 0.70 |
| Shin suite, strict | 272/600 | 336/600 | < 0.0001 |
| Shin suite, Shin's rule | 378/600 | 417/600 (69.5 %) | < 0.0001 |

Shin's rule per path (ours vs Shin et al.): random walk 81 vs 91 (ArUco) / 97; straight 73 vs 98.8;
wave 0 vs 79.1; circle 92 vs 79.6; zigzag 82 vs 69.7; U-turn 89 vs 55.0. Our dev under Shin's rule
94.5 %. Lost 83 (81 from starts above 6 m); timeouts 106 (83 on the wave).
- Wave re-checked in their Fig. 9: same wave as ours (4 to 8 m/s, period ~3.2 s); their drone
  touches down after ~6.6 s with its speed ~1.5 m/s off the pad's (read from the figure). Our
  drone refuses such landings (shield / strict reward) -> timeouts. Paper point (touchdown rule).
- He: "but we did not get good results right?" -> honest: not yet (no 98 %, below Shin on their
  random walk, straight and wave). He proposed difficulty training ("make our student familiar
  with all kinds of difficulties"); decision: "both (difficulty training + zoom)".

**Sandbox reading map** (400 poses, heights 4 to 8 m, sideways +-2 m, yaw +-20 deg; confident
marker reading by how far the pad is ahead):

| camera | -1 to 2 m | 2 to 5 | 5 to 8 | 8 to 11 | 11 to 16 |
|---|---|---|---|---|---|
| rb now (120 deg, tilt 60 -> 45) | 39 % | 91 % | 39 % | 3 % | 0 % |
| 90 deg, tilt 60 (Shin's camera) | 32 % | 100 % | 99 % | 64 % | 3 % |
| 105 deg, tilt 60 | 65 % | 99 % | 87 % | 35 % | 4 % |

**A5 design:**
- Setup rbz = rb5 + zoom camera: 120 deg at <= 3 m (exactly rb's picture there: test), 90 deg at
  >= 5 m, linear between; tilt fixed 60 deg. PPO only (the view teacher refuses it).
- Difficulty levels for TRAINING flights (`train_ppo_v7 --difficulty`): 5 levels (start height
  and yaw, random-walk strength 0.5 to 1.5 x Shin's, fast pad starts at levels 3 and 4); level 2
  of shin_rw = Shin's scenario; adaptive weights 0.15 + 4p(1-p) per path and level (p = smoothed
  strict safe rate). Table V paths stay test only.
- Run: --resume A4 r0849 into rbz, --difficulty, mix random 0.5 + shin_rw 0.5, time cost 0.03,
  critic re-warm 5, 300 rounds (850 to 1149). Decided before the result: last checkpoint; keep
  only if Shin suite strict > 336/600 AND our dev >= 305/400.
- Tests: `v7/tests/test_a5_zoom_difficulty.py` (8 tests; sandbox reading 5 to 9 m ahead at 5 to
  8 m height: rb 3/60, rbz 18/60).

## 15. 6 Dec: A5 (failed rule), A6 (failed rule narrowly), Step 1 filter check, A7 design

**A5** (`runs/ppo_rbz_s0_a5b/r1149.pt`; power cut at round 978, resumed into `_a5b`): Shin suite
strict 361/600 (A4 336, p 0.085), Shin's rule 484/600 (80.7 %); our dev 273/400 (A4 313,
p 0.0002) -> FAILED the rule (>= 305). Lost on the Shin suite 83 -> 1 (the zoom works). Dev
failures: slides 50, side crashes 32, tip-overs 31 (the difficulty trainer gave our dev-like
flights only ~10 % of the practice).

**A6** (polish: `--resume` A5 r1149, difficulty OFF, 150 rounds, `runs/ppo_rbz_s0_a6/r1299.pt`):

| Test | A4 | A5 | A6 |
|---|---|---|---|
| our dev, strict | 313 | 273 | 299 (vs A4 p 0.21) |
| Shin suite, strict | 336 | 361 | 370 (vs A4 p 0.017) |
| Shin suite, Shin's rule | 417 | 484 | 489 (81.5 %) |

A6 under Shin's rule: random walk 91 (Shin 91 ArUco / 97), straight 97 (98.8), wave 2 (79.1),
circle 100 (79.6), zigzag 99 (69.7), U-turn 100 (55.0); our dev 96.2 %. FAILED the rule by 6
flights (299 < 305). Decision on A4 vs A6 postponed: he asked for a further improvement first.

**Step 1 (filter check, `v7/scripts/diag_kf_v7.py`, A6, 40 dev flights).** The student sees only
the 256 x 160 picture + its own state; the full-resolution marker reading went only to the safety
rules. PadKF (constant-acceleration Kalman filter on the drone's own readings): speed error near
the pad (< 2 m) median 0.13 to 0.16 m/s when read (90 %: ~0.4); marker read 100 % at 1 to 2 m,
95 % at 0.5 to 1 m, 63 % below 0.5 m. Just before the first contact: safe landings arrive with
0.47 m/s true horizontal mismatch (filter error 0.12), failed ones (slide / tip / side) with 0.82
(90 %: 1.64; marker read in the last 0.5 s only 64 %). Both parts of the agreed rule hold ->
build A7. (Teacher preview in the sandbox: read 99 %, error 0.08, safe mismatch 0.10.)

**A7 design:** setup rbzk = rbz + the filter's 10 numbers appended to the student's state (11 -> 21:
relative position, relative speed, pad acceleration x/y, age, flag). StudentV7: the numbers go
through a new small net (10 -> 64 -> 256, last layer starts at zero, output x 10) added to the
picture features; widened from A6 it first flies exactly like A6. Not privileged: the same onboard
marker readings the safety rules already use. Run: --resume A6 r1299 into rbzk, difficulty off,
same mix and time cost, 250 rounds (1300 to 1549). Tests: `v7/tests/test_a7_kf_student.py`.

## 16. 6 Dec: A7 result (failed), V7 ends -> V8

**A7** (`runs/ppo_rbzk_s0_a7/r1549.pt`, setup rbzk, 250 rounds from A6): our dev 290/400 (A6 299,
A4 313), Shin suite strict 351/600 (A6 370), Shin's rule 488/600 (A6 489). FAILED the rule on
both parts; no significant change vs A6 (p 0.20 to 1.0). The filter layer barely moved: largest
weight 0.0027 (norm 0.087) -> PPO alone is too slow to teach new inputs.

**Decision (his, 6 Dec): "A...v8"** = full restart from teacher demonstrations with the filter
inputs (upgraded teacher first). V7 notes end here; continue in `v8/NOTES_V8.md`. One-page state:
`PROJECT_STATUS.md` (repo root).
