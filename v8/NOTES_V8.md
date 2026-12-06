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

## 4. Dated log

### 2026-12-06: V8 decided
- A7 failed (our dev 290, Shin strict 351); the filter layer barely moved (largest weight 0.0027).
- He chose option A (full restart) and asked for proper notes in the repo:
  `PROJECT_STATUS.md` (root) + this file.
