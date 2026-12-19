# MTP full notes: vision-only drone landing on a fast moving platform

Written 19 Dec 2026, after the V8 final test and the films. This file collects the whole project in
one place, for the AIR paper, the thesis and the viva. Detailed day-by-day logs stay in their own
files (section 14). If this file and a detailed log disagree, the detailed log wins; tell Claude.

Owner: Ch. Yashwanth Kumar (roll 2025AIM1003), MTech AI, IIT Ropar.
Supervisor: Dr. Shashi Shekhar Jha.
Repo: github.com/yashwanth73337/drone-landing-rl (laptop: `~/mtp/drone-landing-rl`).
Paper target: AIR (Advances in Robotics), last date 31 Dec 2026, simulation only.

---

## 0. The result in five lines

1. A drone with only a camera and its own sensors lands on a pad moving up to 9 m/s, in PyBullet.
2. Final test, never-used seeds, 3 training seeds: **97.3 % strict-safe on our 4 paths** (2000
   flights per seed, 60 s limit), **79.6 % strict-safe on Shin et al.'s 6 scenarios** (3000 per seed).
3. Under Shin et al.'s own success rule (first touch of the pad top): **99.6 %** on their scenarios;
   their paper reports 55.0 to 98.8 % per scenario (different simulator, drone and marker).
4. **Touching is not landing**: of 8966 flights that succeed under Shin's rule, only 7163 are safe
   under our strict rule; on the speed wave only 507 of 1496.
5. Learning clearly beats a classical PID with the same camera (97.3 vs 53.8 %; 79.6 vs 37.2 %).

---

## 1. The task and the goal

- Long-term goal (his): any real drone lands safely on moving or still things, like a bird.
- MTP scope: simulation only. The lab drone (S500 frame, gimbal camera, ArduPilot) is future work.
- Supervisor's requirements (28 Oct and 19 Nov 2026):
  - simple to complex (Stage 1 straight pad, then faster, turning, unpredictable pads);
  - only what a real drone has: camera + its own velocity and orientation (IMU/EKF);
  - reward ideas from the camera (marker visibility, marker distance);
  - expert trajectories recorded in simulation to learn faster;
  - landing by a **drop**: line up close above the pad, match its speed, cut the motors;
  - pad faster than 8 m/s if possible, zigzag and 90 deg turns, a **PID baseline**.

---

## 2. Project history (all versions)

| Version | Dates | What | Outcome |
|---|---|---|---|
| Setup | Aug to Sep | AirSim/Colosseum on Unreal Engine 5.4 (Windows) tried first | dropped; everything later is PyBullet |
| Strand A | Sep | exploratory PPO on gym-pybullet-drones | superseded |
| Strand B | Sep | faithful rebuild of Lander.AI (Peter et al., ICUAS 2024): TD3, 15-D privileged state, PID-mediated action, 12-level curriculum | 100.0 % static pad, 98.7 % at 0.25 m/s (3 seeds); privileged |
| V1 | Sep | camera attached, observes only | marker seen only ~half of a landing; blind mostly in the final approach |
| V2 | Sep | cost of vision measured | |
| V3a | Sep | TD3 retrained on ArUco + dead reckoning | learned to hover (input cannot be verified) |
| V3b | Sep | dead reckoning replaced by an offline LSTM estimator | estimator better when blind long; CV better when visible |
| V4 | Sep | Shin et al.'s full method (recurrent PPO, joint estimator, asymmetric critic, active-perception reward) | estimator worked; policy never landed (chicken-and-egg) |
| V5 | Oct | `v5_shin/`: from-scratch faithful re-implementation of Shin et al. in raw PyBullet (LMF2 drone of AerialGym), D1 to D33 | Shin-style "success" up to ~83 to 90 %, but **0 to 0.7 % safe**, touchdown ~3.3 to 4.2 m/s |
| V6 | 28 Oct to 19 Nov | `v6_drop/`: restart from scratch with the supervisor's ideas: teacher, demos, BC, DAgger, PPO, drop landing | **99.80 % safe** (1497/1500), straight pad 0 to 4 m/s |
| V7 | 19 Nov to 6 Dec | `v7/`: pad up to 9 m/s, waves, 90 deg corners, S500 + gimbal, Shin et al. benchmark | best dev ~78 % strict ours, 81.5 % Shin rule on Shin's suite |
| **V8** | 6 Dec to 19 Dec | `v8/`: full restart from demos with the filter (PadKF) inputs; PPO with a "stay close" penalty | **final paper results** (section 9) |

Key lessons that shaped the final method (each found in an earlier version):
- V5: contact-only "success" hides hard landings. Always report a safe-landing metric.
- V5: vision RL from reward alone was very slow (26 M steps); copying an expert + RL worked better.
- V6: copying alone (BC) gives 28 %; DAgger fixes the copying gap (28 -> 63 -> 80 -> 95 -> 98).
- V6: the teacher's drop gate was far stricter than safety needs; a wider physics gate gave real drops.
- V6: the drop shield and the onboard touch detector made landings safe without the simulator's help.
- V7: a teacher must not rely on what the camera cannot show (view-keeping teacher).
- V7: the helper task (predict pad position, speed, acceleration) is a big gain.
- V7: reward flaw: with gamma 0.99, hovering forever cost almost nothing; time cost 0.01 -> 0.03 fixed it.
- V7: speed-change limit 3 -> 5 m/s^2 let the drone keep up with fast pads.
- V7: a zoom camera (120 deg low, 90 deg high) fixed lost flights after high starts (83 -> 1).
- V7 (A7): PPO alone could not learn to use new filter inputs (new layer's largest weight 0.0027
  after 250 rounds). This is why V8 restarted from demonstrations with the filter inputs.
- V8: PPO fine-tuning forgets skills it does not practise; a KL "stay close" penalty fixed it.

---

## 3. Simulator and drone (final V8 setup "v8")

| Part | Setting |
|---|---|
| Simulator | PyBullet, physics 100 Hz, decisions 10 Hz (10 physics steps each), EGL GPU rendering |
| Drone body | S500 frame size (skids at +-0.11 m, standing height 0.22 m); mass, inertia, motors and Lee controller of the LMF2 drone (AerialGym); controller gains random per flight (K_vel 2.7 to 3.3) |
| Drone limits | horizontal speed <= 10 m/s, speed change <= 5 m/s^2 (0.5 m/s per decision), vertical <= 1 m/s, yaw rate <= 60 deg/s |
| Camera | gimbal: always 60 deg below the horizon, yaw follows the drone; mount 0.15 m ahead, 0.10 m below the centre (assumed); 640 x 400 grey; zoom lens 120 deg at <= 3 m height, 90 deg at >= 5 m, linear between ("z60"); network gets the picture shrunk to 256 x 160 |
| Pad | 1.5 m square box, top 1.0 m above the ground; markers L70_09: one 0.70 m ArUco (far range) + 30 small 0.09 m markers (close range), DICT_4X4_50 |
| Marker reading | detect, then one solvePnP over all visible corners -> pad centre and heading in the body frame; "confident" if a used marker is >= 10 px |
| Friction | pad 1.0 x drone 0.5 (PyBullet multiplies: effective 0.5) |
| Ground | plain grey, 4 km x 4 km |
| Lost | > 40 m from the pad horizontally or > 12 m above it |

The pad's own driver keeps its own random stream, so the pad motion never shifts the drone's start.

---

## 4. Pad paths and start rules

### 4.1 Our 4 paths (designed by him, 19 Nov)

| Path | Motion | Limits |
|---|---|---|
| random (random driver) | picks again and again: hold speed, speed up, slow down, turn | up to 9 m/s; speed change <= 2 m/s^2; sideways <= 2 m/s^2 |
| straight | straight line, steady speed | up to 9 m/s |
| wave | straight line, speed rises and falls | up to 9 m/s, <= 2 m/s^2 |
| corners | straight roads joined by sharp 90 deg turns (brake, turn, speed up) | up to 9 m/s, <= 2 m/s^2 |

Start (ours): drone 2 to 5 m above the pad top, offset +-3 m, yaw +-10 deg from the pad heading,
speed +-1 m/s per axis, turn rate +-10 deg/s; the pad centre in view and >= 1 marker read.
Flight limit 60 s (results also given at 30 s: the drone never sees the clock).

### 4.2 Shin et al.'s 6 scenarios (test only, rebuilt by us)

| Scenario | Motion (our rebuild) | Source |
|---|---|---|
| random walk (shin_rw) | start speed U(0, 8) m/s; every 0.1 s speed + U(-0.5, 0.5) m/s and turn rate + U(-3, 3) deg/s | their Table I; speed kept in [0, 8] and turn rate cap 30 deg/s are **our assumptions** |
| straight | 8 m/s | their Table V / Fig. 9 |
| speed wave | 6 +- 2 m/s, period 3.2 s, up to ~3.9 m/s^2 | read from their Fig. 9 (approximate) |
| circle | 4 m/s, radius 10 m | read from their Fig. 9 |
| zigzag | 6 m/s, sharp left-right turns | read from their Fig. 9 |
| U-turn | 5 m/s, then turns back 180 deg | read from their Fig. 9 |

Their boat scenario (vertical heave) is not rebuilt: our pad is flat.
Start (Shin's rule): height 2 to 8 m, offset +-3 m, yaw +-60 deg, speed +-1 m/s, turn rate
+-10 deg/s, pad in view (+ our >= 1 marker). Flight limit 30 s (theirs).
Training used only our random driver and Shin's random walk. The other 5 Shin scenarios and our
straight, wave and corners were never trained on.

---

## 5. Judging a landing

### 5.1 Our strict referee (simulator only; the drone never uses it)
After the motors go off (drop, or touch detector), the simulator watches for 2 s:
1. first contact on the pad top (else crash on the pad side / ground);
2. impact <= 1.0 m/s relative to the pad (else hard landing);
3. tilt <= 30 deg (else tip-over);
4. the drone's centre stays over the pad (else slide-off);
5. after 2 s, speed relative to the pad point under the drone <= 0.1 m/s (else not still).
Flight failures: crash, flip (tilt > 80 deg), lost, timeout.

### 5.2 Shin et al.'s rule
Success = the first contact is on the pad top (their episode ends there). No impact limit, no
after-touch check. We also report "Shin + soft" (that contact <= 1 m/s).

Every test prints all three rules on the same flights.

---

## 6. Onboard rules (part of the drone, used in training and all tests)

| Rule | What it does |
|---|---|
| Drop shield | a drop is allowed only if the impact predicted from the camera height and the IMU sink speed is <= 0.8 m/s (drops from higher than about 3 cm are blocked) |
| Touch detector | cuts the motors when the camera feet height < 1 cm and own vertical speed < 0.05 m/s, both for 0.1 s; the last camera height is carried by integrating own speed for at most 0.5 s |
| Blind-climb rule | blind 0.5 s after a low reading -> climb 1 m/s, no drop, until the pad is read again (setup rb: up to 1.5 m) |

---

## 7. The method (V8 pipeline)

```
privileged teacher (v8kfa) -> 1200 demo attempts with troubles -> BC with helper task
   -> DAgger 10 rounds (round 10 = "r10") -> PPO with "stay close to r10" penalty (PPO-c)
```

### 7.1 Student network (what flies)
- Eyes: CNN on the 256 x 160 grey picture -> 256 numbers.
- Own state (21 numbers): body velocity, orientation (quaternion), the last applied command, and 10
  numbers from the PadKF filter.
- Memory: LSTM, 256.
- Outputs: move (vx, vy, vz, yaw rate) and a drop chance (separate yes/no output).
- Helper head (training only): predicts 11 pad numbers (position, speed, acceleration...).
- About 2.19 M parameters (+ 34 k helper). Deterministic in tests: mean move; drop if chance > 0.5.

### 7.2 PadKF (the drone's own filter)
Constant-acceleration Kalman filter on the marker readings (10 Hz), with the drone's own velocity.
Jerk setting q_jerk = 50 m/s^3 (V7 used 2). Why 50: near the pad the acceleration error on Shin's
wave fell from 2.58 to 0.52 m/s^2 (sandbox, 4 flights per path). Output to the student: relative
pad position and velocity, pad acceleration (body frame), age of the last reading.

### 7.3 Teacher (vH2, privileged; `v8/experts/teacher_v8.py`)
Reads the simulator's true pad position (in every mode). Rules:
- climb by the camera's reading map (cap 6 m) so the markers stay readable;
- drop only with roll < 6 deg; hover >= 6 cm while leaning >= 8 deg on hard turns; level out before
  the drop on gentle turns (pad acceleration < 1.8 m/s^2);
- acceleration-level speed command: a_want = pad acceleration 0.2 s ahead + kv (wanted speed - drone
  speed), command = drone speed + 0.39 a_want (0.39 inverts the inner loop's ~0.4 s lag); kv 4;
  pad acceleration smoothed 0.1 s;
- timed descent on hard speed changes (only if |along-road acceleration| >= 2.5 m/s^2 in the last 3 s).
Demo version **v8kfa**: pad acceleration from the drone's own PadKF, speed true (the student can copy
it). Disclosure: these rules were designed while looking at Shin's motions on sandbox seeds 37000+
(never the dev or final seeds). The teacher is reported as a privileged teacher, not a baseline.

### 7.4 Demonstrations (V8-2)
- 1200 attempts (600 our random driver, 600 shin_rw), seeds 900000+; troubles (DART-style: wobble,
  gusts, pad pushed out of view, bad approach); the label is always the teacher's correct action.
- Kept only safe landings: random 598/600, shin_rw 401/600 -> 999 landings, 145,032 samples.

### 7.5 BC with helper task (V8-3)
20 epochs, lr 3e-4, batch 16 clips, blind mask 3 s, 11 helper targets. Dev: 152/400 (38 %).
Most failures "lost": the student meets states the teacher never showed.

### 7.6 DAgger (V8-4)
300 flights per round (blocks of 10: random, shin_rw), teacher labels every step, beta 0.2 (the
teacher's action flies 20 % of steps), all flights kept, seeds 950000 + 10000 x round + i; train 8
epochs from the last student on all data. Choose by our dev 400 only; at most 10 rounds.

| Round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dev safe /400 | 152 | 210 | 307 | 354 | 367 | 373 | 386 | 389 | 383 | 392 | 394 |

Round 10 (r10) chosen. Teacher on the same flights: 398/400.

### 7.7 PPO (V8-5, the final recipe "PPO-c")
- Starts from r10. Training mix: our random driver 0.5 + shin_rw 0.5. 600 rounds (~8 h).
- Asymmetric critic: sees 14 private true numbers (pad state, time left, roll, pitch, pad
  accelerations, turn rate) + the actor's LSTM output (detached). Discarded after training.
- Reward (fixed 8 Dec before the run):
  - step: progress from the true distance/height (potential -max(d, h_feet), no gamma), time cost
    -0.03, no confident marker -0.05;
  - safe landing +10 + centre bonus + softness bonus + air-drop bonus + margin bonus up to +4
    (2 x max(0, 1 - tilt/16 deg) + 2 x max(0, 1 - v_rel_xy/1.0 m/s) at the landing moment);
  - hard landing -8 - 2 (impact - 1), no lower limit; unsafe landing (tip, slide, not still) -8;
  - crash -10 - 2 x max(crash speed - 2, 0); flip -10; lost -10;
  - timeout -5 and a real end; shield block cost 0; gamma 0.99.
- Drop exploration (training only): drop chance >= floor 0.05, falling to 0 at round 400.
- Actor learning rate falls to 0 from round 400 to 600.
- **"Stay close" penalty**: loss + beta x KL(r10 || policy) per step; beta adaptive (x2 if KL > 1.5
  target, /2 if < target/1.5, within [0.01, 100]); target 3.2 = half of the measured drift of the
  plain-PPO run (V8-5b) from r10 (6.393 on our paths).
- Keep rule (fixed before): our dev >= 388/400 AND shin_rw 100 on seeds 35000+ better than r10
  (McNemar p < 0.05). Exact settings of each run: `v8/results/runs/<run>/config.json`.

### 7.8 PPO tries (dev results = ablation evidence, must be called dev results)

| Run | Change | Our dev /400 | shin_rw keep test | Kept? |
|---|---|---|---|---|
| r10 | DAgger only | 394 | 44/100 (35000+) | base |
| V8-5 (v8_ppo) | plain PPO, new reward | 387 | 72 vs 66 (34000+), p 0.42 | no |
| V8-5b (v8_ppo_b) | + drop floor, 14-input critic, margin bonus, 600 rounds | 380 (vs r10: -14, p 0.001) | 68 vs 44, p 0.0003 | no |
| **V8-5c (v8_ppo_c)** | + stay-close KL penalty (target 3.2) | 390 (p 0.22, no loss) | 62 vs 44, p 0.006 | **yes** |
| PPO-c seed 1 | same recipe | 392 | 65 vs 44, p 0.0015 | yes |
| PPO-c seed 2 | same recipe | 389 | 66 vs 44, p 0.0013 | yes |

Reading: plain PPO trades our wave/corner skills for Shin's random walk; the KL penalty keeps them.

### 7.9 PID baseline (`v8/baselines/pid_v8.py`)
v_cmd = pad velocity estimate + KP e + 0.1 int(e) + 0.3 (u - v); descend at VD only when lined up
(< 0.3 m and < 0.5 m/s), else hold 1 m above the pad; climb 0.5 m/s if the estimate is older than
1 s; drop when lined up and feet < 5 cm; yaw to the pad's travel direction. Same simulator, flights,
onboard rules and referee.
- PID-cam: PadKF + own sensors (fair baseline). PID-true: true relative pad state (upper bound).
- Tuning (PID-cam, our 4 paths, 25 per path, dev seeds): KP {0.5, 1, 2} x VD {0.3, 0.6} -> 27, 34 /
  51, 53 / 36, 35 safe of 100. Chosen KP 1, VD 0.6 for both.

---

## 8. Seeds (every set used for one purpose)

| Use | Seeds |
|---|---|
| Teacher design (sandbox) | 37000+, fresh check 38000+ |
| Dev test, our paths | 30000+ (100 per path) |
| Dev test, Shin suite | 32000+ (100 per path) |
| PPO exams | ours 30000+ (first 25 per path), shin_rw 34000+ |
| shin_rw keep tests | 34000+ (V8-5), 35000+ (V8-5b, 5c, seeds 1, 2: used 4 times; disclose) |
| Demonstrations | 900000+ |
| DAgger | 950000 + 10000 x round + i |
| PPO training flights | 5,000,000 + 10,000,000 x seed + 100,000 x worker + k |
| **Final test, our paths** | **40000 to 40499** (500 per path) |
| **Final test, Shin suite** | **41000 to 41499** (500 per path) |

---

## 9. Final test (run once, 10 Dec 2026, 11:05 to 23:40, laptop, 8 workers)

Plan fixed 9 Dec before any final run. 7 models, all the same flights. After this test no model was
changed or retrained. Files: `v8/results/final/<model>_<ours|shin>_500.jsonl`; tables by
`v8/scripts/final_tables_v8.py` -> `v8/results/final/V8_FINAL_TABLES.md`.

### 9.1 Main table (% safe; Wilson 95 % interval or [lowest-highest seed])

| Model | Ours strict 60 s | Ours strict 30 s | Ours Shin rule | Shin suite strict | Shin suite Shin rule | Shin + soft |
|---|---|---|---|---|---|---|
| **PPO-c, mean of 3 seeds** | **97.3 [96.8-97.5]** | **95.9 [95.5-96.1]** | **98.6** | **79.6 [77.7-81.3]** | **99.6 [99.5-99.7]** | **99.4** |
| PPO-c seed 0 | 97.5 (96.7-98.1) | 96.0 | 98.7 | 79.8 (78.4-81.2) | 99.6 | 99.5 |
| PPO-c seed 1 | 97.5 (96.7-98.1) | 96.1 | 98.8 | 77.7 (76.1-79.1) | 99.7 | 99.5 |
| PPO-c seed 2 | 96.8 (95.9-97.5) | 95.5 | 98.3 | 81.3 (79.8-82.6) | 99.5 | 99.3 |
| Round 10 (DAgger, before PPO) | 97.2 | 93.8 | 98.2 | 68.3 | 99.3 | 99.1 |
| Teacher v8kfa (privileged) | 99.3 | 97.6 | 99.6 | 65.8 | 91.8 | 91.8 |
| PID-true (true pad state) | 79.9 | 72.7 | 84.8 | 52.8 | 70.3 | 70.3 |
| PID-cam (camera, fair) | 53.8 | 50.5 | 58.7 | 37.2 | 42.2 | 42.2 |

Dev (seed 0) was 97.5 / 78.8 / 100: the dev choices did not inflate the result.

### 9.2 Our 4 paths, strict, per path

| Path | PPO-c mean | Round 10 | Teacher | PID-true | PID-cam |
|---|---|---|---|---|---|
| random | 97.7 | 97.8 | 99.4 | 96.4 | 71.6 |
| straight | 97.9 | 97.0 | 99.0 | 99.8 | 77.6 |
| wave | 96.1 | 97.2 | 99.0 | 24.8 | 21.2 |
| corners | 97.4 | 97.0 | 99.8 | 98.6 | 44.8 |

Per seed (strict, our paths): random 98.2 / 97.2 / 97.6; straight 98.0 / 98.6 / 97.2; wave 96.0 /
96.6 / 95.6; corners 97.8 / 97.6 / 96.8.

### 9.3 Shin's scenarios, per scenario

| Scenario | Shin et al. (their rule) | PPO-c their rule | PPO-c strict | Round 10 strict | Teacher strict | PID-true strict | PID-cam strict |
|---|---|---|---|---|---|---|---|
| random walk | 97.0 full / 91.0 ArUco | 99.3 | 72.8 | 58.8 | 67.2 | 54.4 | 23.0 |
| straight 8 m/s | 98.8 | 99.2 | 99.2 | 99.6 | 99.8 | 98.0 | 36.4 |
| speed wave | 79.1 | 99.7 | 33.8 | 42.8 | 23.6 | 0.0 | 0.0 |
| circle | 79.6 | 100.0 | 93.7 | 50.2 | 97.4 | 36.2 | 71.4 |
| zigzag | 69.7 | 99.5 | 78.8 | 58.2 | 6.6 | 28.2 | 26.4 |
| U-turn | 55.0 | 100.0 | 99.2 | 100.0 | 100.0 | 100.0 | 66.2 |
| all six | | 99.6 | 79.6 | 68.3 | 65.8 | 52.8 | 37.2 |

Shin et al.: random walk from their Table IV (10,000 episodes), others from their Table V (1000
episodes each, single policy, simulation).

### 9.4 Paired tests (exact McNemar, strict, same flights)
- PPO-c vs round 10: our paths no difference (p 0.36 to 0.66 per seed); Shin suite better for every
  seed (p < 1e-10). Per scenario (seed 0): random walk +58 (p 1.6e-5), circle +212, zigzag +116
  (p < 1e-10), wave -30 (p 0.057, not proven), U-turn -6 (p 0.031), straight -3 (p 0.45).
- PPO-c vs teacher: our paths the teacher is better (p 1.2e-6 to 3.9e-10); Shin suite PPO-c better
  (p < 1e-10).
- PPO-c vs both PIDs: PPO-c better everywhere (p < 1e-10).

### 9.5 Touching is not landing (Shin suite, PPO-c, 3 seeds together, 9000 flights)

| Scenario | Shin-rule successes | strict-safe | timeout after touching | tip-over | slide / not still | crash on pad | other |
|---|---|---|---|---|---|---|---|
| random walk | 1489 | 1092 | 117 | 126 | 49 | 74 | 31 |
| straight | 1488 | 1488 | 0 | 0 | 0 | 0 | 0 |
| speed wave | 1496 | 507 | 695 | 287 | 1 | 4 | 2 |
| circle | 1500 | 1406 | 8 | 86 | 0 | 0 | 0 |
| zigzag | 1493 | 1182 | 43 | 171 | 56 | 32 | 9 |
| U-turn | 1500 | 1488 | 0 | 12 | 0 | 0 | 0 |
| all six | 8966 | 7163 | 863 | 682 | 106 | 110 | 42 |

### 9.6 Failures and impacts
- PPO-c failures, our paths (6000 flights): lost 83, tip-over 73, timeout 6, not still 2.
- PPO-c failures, Shin suite (9000): timeout 865, tip-over 682, crash on pad 120, slide 76, lost 46,
  not still 30, crash on ground 18.
- PID-cam fails mostly by losing the pad (717 of 924 failures on ours; 1501 of 1883 on Shin's).
- Impact of PPO-c's strict-safe landings (n 12999): median 0.28 m/s, 95th percentile 0.65, max 0.82.

---

## 10. Films of final-test flights (19 Dec)

- `v8/scripts/film_v8.py` re-flies a final-test flight with the final test's own code and films it
  (outside chase camera with a film-only ground grid, the drone's own picture, numbers, slow motion
  near touchdown, title and result cards). Filming only reads and renders.
- PPO-c seed 0: per path one typical safe landing and one "touched but not safe" flight (rule fixed
  in the script); 18 videos + a 7.5 min reel; **all 18 MATCH** their final-test records.
- Output: `v8/results/videos/` (git-ignored). Good for slides: shin_straight_41433_safe,
  shin_circle_41384_safe, shin_zigzag_41372_safe, shin_wave_41005_fail (touches, never settles),
  shin_rw_41002_fail (tip-over).
- Finding: a flight depends a little on the flights flown before it in the same env (the final test
  flew 10 seeds per env). Results are reproducible with the same chunks on the same machine. The
  cause was not studied. Another machine (different renderer) gives slightly different flights.

---

## 11. What the paper can claim (and what not)

**Selling points**
1. Camera-only safe landing on fast, manoeuvring pads (up to 9 m/s), judged by a strict rule:
   97.3 % (3 seeds, fresh seeds).
2. On Shin et al.'s scenarios, under their own rule, higher than their reported numbers on every
   scenario (99.6 % vs 55.0 to 98.8 %), with the qualifiers below.
3. A new evaluation finding: **touching is not landing** (8966 vs 7163; speed wave 507 of 1496).
   Papers should report both rules.
4. Learning beats a classical PID with the same camera (97.3 vs 53.8; 79.6 vs 37.2), and even the
   PID with perfect pad knowledge (79.9; 52.8).
5. The student beats its privileged teacher on motions never trained on (Shin suite strict 79.6 vs
   65.8; zigzag 78.8 vs 6.6), while the teacher stays better on our paths (99.3 vs 97.3).
6. A recipe finding: PPO fine-tuning needs a "stay close" penalty (dev-level ablation: plain PPO -14
   flights on our dev, p 0.001; with the penalty no measurable loss).

**Never claim**
- "Better than Shin et al." without: different simulator, drone (S500 shape, LMF2 dynamics), marker
  (ArUco board vs their learned keypoints/PACMAN), our rebuild of their scenarios (Table V read
  from a figure; random-walk caps assumed), boat scenario not rebuilt.
- Real-world results (simulation only; no sensor noise in V8 training or tests; ground effect not
  modelled).
- That the teacher is a baseline (it reads the true pad position).
- Tip-overs or slides as safe under our rule.

**Disclose in the paper**
- Teacher rules designed while looking at Shin's motions (sandbox seeds 37000+, never dev/final).
- Round 10 chosen on the dev flights; the 35000+ keep seeds were used for 4 decisions.
- The KL target was set from one measured drift (rule fixed before measuring).
- PID tuned on our paths only (25 flights per path, 6 settings).
- Skid width, camera mount and lens are assumptions until measured on the lab drone.
- Flights depend slightly on earlier flights in the same env (section 10).

**Limitations (weak spots)**
- Shin's speed wave 33.8 % strict (timeouts and tip-overs after touching), random walk 72.8 %.
- Riding on the pad with motors on (the touch detector needs 0.1 s of stillness; a jerky pad
  rarely gives it). Changing it would be a setup change (not done).
- Lost flights on our paths (83 of 6000).

---

## 12. Paper plan (AIR, due 31 Dec 2026)

To confirm with the supervisor first: page limit, template (ACM? IEEE?), double-blind rules.
Do not link the GitHub repo or write names in a double-blind version.

Title idea: "Touching is not landing: vision-only RL drone landing on fast moving platforms under a
strict safety criterion".

1. Introduction: landing on moving pads; current papers count the first touch as success; our
   contributions (section 11).
2. Related work: Shin et al. (RA-L 2026), Lander.AI (ICUAS 2024), TornadoDrone, Rodriguez-Ramos et
   al. (JIRS 2019, DRL on a moving platform), UGV offsets paper, Park et al. (PACMAN markers, IVC
   2026); privileged teacher (Learning by Cheating, Chen et al. 2019), DAgger (Ross et al. 2011),
   DART (Laskey et al. 2017), PPO (Schulman et al. 2017) and its KL-penalty version, asymmetric
   critic (Pinto et al. 2018).
3. Method: setup, onboard rules, PadKF, teacher, demos, BC + helper, DAgger, PPO with the KL penalty.
4. Evaluation: both rules, our 4 paths and Shin's 6, seeds, statistics (Wilson, McNemar).
5. Results: main table, Shin comparison, PID comparison, touching vs landing, failure analysis.
6. Limitations; 7. Conclusion and future work (lab drone, sensor noise, wave).

Figures available or easy to make: pipeline diagram (`claude/MTP_REPORT_fig1_pipeline_2026-11-17.py`
style), path drawings, touching-vs-landing bar chart (Table 9.5), DAgger curve (section 7.6),
video stills from `v8/results/videos/`.

---

## 13. How to run (laptop, repo root)

```
cd ~/mtp/drone-landing-rl
source drone-landing-rl-venv/bin/activate
powerprofilesctl set performance
```

| Job | Command |
|---|---|
| Tests (one file) | `PYTHONPATH=$PWD PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v8/tests/<file>.py` |
| Dev test, a student | `python -m v8.scripts.eval_v8 --ckpt <ckpt> --n 100 --workers 4` (add `--suite shin` for Shin's 6) |
| Dev test, teacher or PID | `python -m v8.scripts.eval_v8 --teacher v8kfa --n 100 --workers 4` (or `--teacher pid_cam_kp1_vd0.6`) |
| Demos | `python -m v8.scripts.record_demos_v8 --attempts 1200 --workers 6` |
| DAgger rounds 1 to 5 | `bash v8/scripts/dagger_rounds_v8.sh 1 5` |
| PPO (seed 0 recipe) | `nohup python -m v8.scripts.train_ppo_v8 --init v8/results/runs/v8_r10/last.pt --name <name> --ref-kl-target 3.2 > v8/results/<name>.log 2>&1 &` (other settings = the defaults; each run saves them in its config.json; seeds 1, 2 add `--seed 1` / `--seed 2`) |
| Drift (KL) between students | `python -m v8.scripts.drift_v8 --ref v8/results/runs/v8_r10/last.pt --other <ckpt> --n 25 --workers 4` |
| Paired test | `python -m v8.scripts.pair_v8 <old.jsonl> <new.jsonl>` |
| PID tuning | `python -m v8.scripts.tune_pid_v8 --workers 4` |
| Final test (done; do not re-run) | `bash v8/scripts/final_test_v8.sh 8` |
| Final tables | `python -m v8.scripts.final_tables_v8` |
| Films | `python -m v8.scripts.film_v8 --name ppo_c_s0 --ckpt v8/results/runs/v8_ppo_c/last.pt --pick --reel` |

Before re-running PPO, check the exact arguments in `v8/results/runs/v8_ppo_c/config.json`.

Checkpoints (laptop only, git-ignored; **keep a backup copy**): `v8/results/runs/v8_r10/last.pt`,
`v8_ppo_c/last.pt`, `v8_ppo_c_s1/last.pt`, `v8_ppo_c_s2/last.pt`.

Laptop: Lenovo, RTX 5050 8 GB, i7-13700HX, 16 GB RAM, Ubuntu 24.04. pytest needs
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (ROS in the shell). Power-saver mode halves the speed.

---

## 14. Where the details are

| File | What |
|---|---|
| `PROJECT_STATUS.md` | one-page current state |
| `PROJECT_FULL_NOTES.md` | this file |
| `v8/NOTES_V8.md` | V8 decisions and day-by-day log (6 to 19 Dec), all numbers |
| `v8/results/final/V8_FINAL_TABLES.md` | final tables (git-ignored folder; also in the claude.ai project as `claude/V8_FINAL_TABLES_2026-12-11.md`) |
| `v7/NOTES_V7.md` | V7 log (19 Nov to 6 Dec) |
| `PROJECT_NOTES.md`, `PROJECT_REPORT.md` | Strand A/B and V1 to V4 (Sep) |
| `v5_shin/SPEC.md` | V5 decisions D1 to D33 |
| `v8/V8_WORK_NOTES_2026-12-14.pdf` (if moved into the repo) | V8 work notes: troubles and fixes, commands explained |
| claude.ai project docs | MTP report (.tex, V6 method), V6/V7/V8 continue prompts, paper plan, this file, the AIR paper prompt |
| Papers (project files) | Shin et al. (RA-L 2026), Lander.AI, TornadoDrone, UGV offsets, DRL strategy (JIRS 2019), Park et al. |

---

## 15. Working rules (agreed with Yashwanth)

- Very simple English, short sentences, small tables; explain every term.
- Wait for his OK before any code, run or setting change.
- Every file: complete, unique download name, md5, Download -> Move to -> md5 table, exact mv commands,
  the test command and the expected output. Commands as plain code blocks.
- Every run: nohup command, watch command, stop command, where the summary is.
- He commits himself; no attribution lines in commits.
- Keep rules fixed before a run; never claim more than the evidence.
