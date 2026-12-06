# Project status (read this first in every new chat)

Last update: **6 Dec 2026**. Owner: Ch. Yashwanth Kumar (2025AIM1003, IIT Ropar MTech AI);
supervisor Dr. Shashi Shekhar Jha. Goal: vision-only drone (S500, gimbal camera) landing on a
fast, turning platform (PyBullet), paper for AIR (submission 31 Dec 2026).

**Where the detailed notes are**

| File | What |
|---|---|
| `PROJECT_STATUS.md` (this file) | One-page state: versions, best results, files, how to run, rules, next steps |
| `v7/NOTES_V7.md` | Full V7 log, 19 Nov to 6 Dec (every decision and result, sections 1 to 15) |
| `v8/NOTES_V8.md` | V8 plan and log (from 6 Dec) |
| Project docs (claude.ai) | `claude/V7_PAPER_PLAN_2026-12-04.md`, `claude/V8_CONTINUE_PROMPT_2026-12-06.md` |

---

## 1. Versions so far

| Version | Folder | What | Result |
|---|---|---|---|
| V5 | `v5_shin/` | Re-implementation attempt of Shin et al. | superseded |
| V6 | `v6_drop/` | Straight pad 0 to 4 m/s; teacher -> demos -> BC -> DAgger -> PPO; drop shield, touch detector, strict referee | 99.80 % (1497/1500, fresh seeds, 3 seeds), reported 19 Nov |
| V7 | `v7/` | Fast pad up to 9 m/s, waves, 90 deg corners; S500 + gimbal; Shin et al. benchmark | best below; see `v7/NOTES_V7.md` |
| **V8** | `v8/` | **Full restart from teacher demonstrations with the filter inputs (decided 6 Dec)** | plan in `v8/NOTES_V8.md` |

---

## 2. Rules of the strict referee (ours) and of Shin et al.

- **Ours (strict):** impact <= 1 m/s, no tip-over, no slide off, still on the pad 2 s.
- **Shin et al. (RA-L 2026):** success = first contact with the pad's upper surface (the episode
  ends there; no impact limit, no after-touch check). 30 s limit.
- Every eval prints both, plus "Shin + impact <= 1 m/s".

## 3. Test suites and seeds

| Suite | Paths | Start rule | Limit | Dev seeds | Final seeds (untouched) |
|---|---|---|---|---|---|
| Ours | random, straight, wave, corners | 2 to 5 m, yaw +-10 deg, drone ~ at rest | 60 s | 30000+ | 40000 to 40249 |
| Shin suite (test only) | shin_rw (their random walk) + Table V: straight 8 m/s, speed wave, circle, zigzag, U-turn | 2 to 8 m, yaw +-60 deg | 30 s | 32000+ | 41000 to 41249 |

Exam seeds during PPO: ours 30000+ (first 25 per path), shin_rw 34000+. Table V numbers are read
from Shin's Fig. 9 (approximate); boat case skipped (our pad is flat).

---

## 4. Best results so far (seed 0, dev seeds, 400 + 600 flights)

| Student (checkpoint) | Setup | Our dev, strict | Our dev, Shin rule | Shin suite, strict | Shin suite, Shin rule |
|---|---|---|---|---|---|
| T2 (`runs/ppo_p60v_s0_true_g/r0449.pt`) | old, 90 deg lens | 290 (72.5 %) | | 224 | 380 (63.3 %) |
| rb (`runs/ppo_rb_s0_true/r0449.pt`) | rb | 299 (74.8 %) | | 230 | 333 (55.5 %) |
| A3 (`runs/ppo_rb_s0_a3/r0649.pt`) | rb | 318 (79.5 %) | 93.5 % | 272 | 378 (63.0 %) |
| **A4** (`runs/ppo_rb5_s0_a4/r0849.pt`) | rb5 | **313 (78.2 %)** | 94.5 % | 336 | 417 (69.5 %) |
| A5 (`runs/ppo_rbz_s0_a5b/r1149.pt`) | rbz | 273 | 94.5 % | 361 | 484 (80.7 %) |
| **A6** (`runs/ppo_rbz_s0_a6/r1299.pt`) | rbz | 299 (74.8 %) | **96.2 %** | **370** | **489 (81.5 %)** |
| A7 (`runs/ppo_rbzk_s0_a7/r1549.pt`) | rbzk | 290 | 96.2 % | 351 | 488 |

(All paths under `v7/results/`, laptop only.) A6 vs Shin et al. under THEIR rule: random walk
91 % (Shin 91 ArUco / 97 full), straight 97 (98.8), wave 2 (79.1), circle 100 (79.6), zigzag 99
(69.7), U-turn 100 (55.0). Under OUR strict rule the Shin random walk is ~50 %.

**Keep rules:** A3, A4 kept; A5, A6, A7 failed our pre-set rule (A6 narrowly: dev 299 < 305).
The paper choice between A4 and A6 is still open (if A6: say openly that the threshold was
relaxed, and final-test both on fresh seeds).

## 5. What we learned in V7 (short)

1. A teacher must not rely on what the camera cannot show (view-keeping teacher).
2. The helper task (predict pad position/speed/acceleration) is a big gain.
3. DAgger plateaus (~31 %); PPO lifts it (~66 to 75 %).
4. Reward flaw (found 4 Dec): with gamma 0.99, hovering forever cost only ~-1, so PPO waited
   behind fast pads. Time cost 0.01 -> 0.03 fixed most timeouts (A3).
5. Speed-change limit 3 -> 5 m/s^2 (rb5) let the drone keep up with fast pads (A4).
6. Zoom camera (120 deg low, 90 deg above 5 m, rbz) fixed lost flights after high starts
   (83 -> 1, A5).
7. Difficulty levels (adaptive curriculum) helped the Shin suite but hurt our normal flights
   (they got ~10 % of practice); a polish stage without them recovered part (A6).
8. The remaining failures are landing precision: slides, tip-overs, side crashes. Failed
   landings arrive with ~0.8 m/s horizontal mismatch vs ~0.5 for safe ones (6 Dec).
9. The student never saw the full-resolution marker reading. A Kalman filter (PadKF) on the
   drone's own readings knows the relative speed to ~0.15 m/s near the pad. But PPO alone did
   not learn to use these new inputs (new layer max weight 0.0027 after 250 rounds, A7).
   -> V8: teach them with teacher demonstrations.
10. On Shin's speed wave our drone refuses landings it cannot make safely (timeouts); in Shin's
   own Fig. 9 their drone touches down ~1.5 m/s off the pad's speed (read from the figure).

---

## 6. Setups (`v7/config.py` SETUPS)

| Setup | Camera | Speed-change limit | Extra | Parent (PPO may start from) |
|---|---|---|---|---|
| rb | 120 deg, 640 x 400, tilt 60 deg below 3 m -> 45 deg above 6 m | 3 m/s^2 | blind-climb (1.5 m), student rules, padacc helper | |
| rb5 | as rb | 5 m/s^2 | | rb |
| rbz | zoom: 120 deg at <= 3 m -> 90 deg at >= 5 m, tilt fixed 60 deg | 5 m/s^2 | | rb5 |
| rbzk | as rbz | 5 m/s^2 | PadKF filter numbers in the student's state (11 -> 21) | rbz |

## 7. Key files

| File | What |
|---|---|
| `v7/config.py` | settings, CAMERAS, SETUPS, `make_env`, `make_teacher`, checkpoint setup checks |
| `v7/envs/world_v7.py`, `platform_v7.py`, `landing_env_v7.py` | world, pad paths (ours + Shin), gym env |
| `v7/envs/pad_kf_v7.py` | PadKF (constant-acceleration Kalman filter on marker readings) |
| `v7/learn/student_v7.py` | StudentV7 (optional filter inputs), `load_student` |
| `v7/experts/teacher_v7.py`, `teacher_view_v7.py` | privileged teachers |
| `v7/scripts/eval_student_v7.py` | dev / final tests (`--suite ours|shin`, `--setup`, `--teacher`) |
| `v7/scripts/train_ppo_v7.py` | PPO (`--train-mix`, `--time-penalty`, `--difficulty`, `--exam-shin`) |
| `v7/scripts/diag_kf_v7.py` | filter check near the pad |
| `v7/scripts/record_demos_v7.py`, `build_data_v7.py`, `train_aux_v7.py`, `dagger_collect_v7.py` | demos, data, BC + helper, DAgger |

## 8. How to run (laptop)

```
cd ~/mtp/drone-landing-rl
source drone-landing-rl-venv/bin/activate
# tests (one file per step)
PYTHONPATH=$PWD PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v7/tests/<file>.py
# dev tests (ours 400 flights + Shin suite 600 flights)
python -m v7.scripts.eval_student_v7 --ckpt <ckpt> --setup <setup> --n 100 --workers 4
python -m v7.scripts.eval_student_v7 --ckpt <ckpt> --setup <setup> --suite shin --n 100 --workers 4
# continue PPO from a checkpoint into a NEW folder (also after a power cut: from last.pt)
nohup python -m v7.scripts.train_ppo_v7 --resume <ckpt> --name <new> --setup <setup> --workers 12 --rounds <end> --critic-rewarm 0 --reward-source true --train-mix random:0.5,shin_rw:0.5 --time-penalty 0.03 --exam-shin 25 > v7/results/rb/<new>.log 2>&1 &
# watch live
tail -f v7/results/rb/<new>.log | grep --line-buffered -E "^\[(exam|curr|guard|done)"
```
Paired comparison: McNemar on two `dev_*.jsonl` files keyed by (mode, seed).
Power cuts: training saves `last.pt` every round (safe write); resume from it. Performance mode:
`powerprofilesctl set performance` (check after reboot).

## 9. Working rules (agreed with Yashwanth)

- Very simple English, short sentences, small tables; explain every term.
- **Wait for his OK before any code, run or setting change.** Plan first when asked.
- Every delivered file: complete, unique download name, md5, table Download -> Move to -> md5,
  exact `mv` commands, the test command and the expected output. No zip files.
- Every run: nohup command, watch command, stop command, where the summary is.
- He commits himself; **no attribution lines** in commits.
- Keep rules are fixed BEFORE a run; never claim more than the evidence; tip-overs and slides
  are never "safe" under our rule.
- Files sent from the phone go to the phone: download on the laptop.
