# Project status (read this first in every new chat)

Last update: **29 Dec 2026**. Owner: Ch. Yashwanth Kumar (2025AIM1003, IIT Ropar MTech AI);
supervisor Dr. Shashi Shekhar Jha. Goal: vision-only drone (S500, gimbal camera) landing on a
fast, turning platform (PyBullet). Paper for AIR, last date 31 Dec 2026.

**State: experiments are finished.** The V8 final test ran once on 10 Dec (fresh seeds); films of
final-test flights were made on 19 Dec. BC (23 Dec) and Teacher camera (29 Dec) flew the same final
flights later, with nothing tuned. The AIR paper is written (its text is kept outside this repo).

| File | What |
|---|---|
| `PROJECT_STATUS.md` (this file) | one-page state |
| **`PROJECT_FULL_NOTES.md`** | **the whole project in one file: history, method, seeds, all final results, claims, disclosures, paper plan, how to run** |
| `v8/NOTES_V8.md` | V8 decisions and day-by-day log (6 to 29 Dec) |
| `v7/NOTES_V7.md` | V7 log (19 Nov to 6 Dec) |
| claude.ai project | `claude/PROJECT_FULL_NOTES_2026-12-19.md`, `claude/V8_FINAL_TABLES_2026-12-11.md`, `claude/AIR_PAPER_PROMPT_2026-12-19.md` |

## Headline results (final test, PPO-c, mean of 3 training seeds)

| | Strict rule (ours) | Shin et al.'s rule |
|---|---|---|
| Our 4 paths (seeds 40000-40499, 2000 flights per seed, 60 s) | **97.3 %** (95.9 % at 30 s) | 98.6 % |
| Shin's 6 scenarios (seeds 41000-41499, 3000 flights per seed, 30 s) | **79.6 %** | **99.6 %** (Shin et al. report 55.0 to 98.8 %) |
| Teacher camera (the teacher's rules with the same camera) | 85.1 % / 55.9 % | 85.8 % / 80.9 % |
| PID with the same camera | 53.8 % / 37.2 % | 58.7 % / 42.2 % |

Touching is not landing: 8966 Shin-rule successes, 7163 strict-safe (speed wave 507 of 1496).

## Models (laptop only, git-ignored: keep a backup)

| Model | Checkpoint |
|---|---|
| PPO-c seeds 0, 1, 2 (final method) | `v8/results/runs/v8_ppo_c/last.pt`, `v8_ppo_c_s1/last.pt`, `v8_ppo_c_s2/last.pt` |
| Round 10 (DAgger, before PPO) | `v8/results/runs/v8_r10/last.pt` |
| Teacher (privileged) | `v8kfa` (code, `v8/experts/teacher_v8.py`) |
| PID baselines | `pid_cam_kp1_vd0.6`, `pid_true_kp1_vd0.6` (code, `v8/baselines/pid_v8.py`) |

Final result files: `v8/results/final/` (18 jsonl + tables). Videos: `v8/results/videos/`.

## Working rules (agreed with Yashwanth)

- Very simple English, short sentences, small tables; explain every term.
- **Wait for his OK before any code, run or setting change.**
- Every file: complete, unique download name, md5, Download -> Move to -> md5 table, exact `mv`
  commands, the test command and the expected output. Commands as plain code blocks.
- Every run: nohup command, watch command, stop command, where the summary is.
- He commits himself; **no attribution lines** in commits.
- Keep rules fixed before a run; never claim more than the evidence; tip-overs and slides are never
  "safe" under our rule.
