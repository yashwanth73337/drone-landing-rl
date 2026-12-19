#!/usr/bin/env bash
# V8 FINAL TEST (plan fixed 9 Dec 15:20 in NOTES_V8; models fixed 10 Dec after the PID tuning:
# pid_cam_kp1_vd0.6 / pid_true_kp1_vd0.6). Never-used seeds, 500 flights per path, run ONCE.
#   our 4 paths:  seeds 40000 to 40499 (60 s limit; the 30 s numbers come from the same flights)
#   Shin suite:   seeds 41000 to 41499 (Shin's 30 s limit and start rule)
# Run from the repo root:   bash v8/scripts/final_test_v8.sh 8      (8 = workers)
# A part whose .txt exists is skipped (safe to restart after a power cut; an unfinished part is
# flown again from its start, the same flights).
set -euo pipefail
W=${1:-8}
N=${N:-500}
OUT=${OUT:-v8/results/final}
mkdir -p "$OUT"

run() {   # run <name> <eval_v8 arguments for the model>
  local name=$1; shift
  local suite s0 base
  for suite in ours shin; do
    if [ "$suite" = ours ]; then s0=40000; else s0=41000; fi
    base="$OUT/${name}_${suite}_${N}"
    if [ -f "$base.txt" ]; then echo "[final] $name $suite: done before, skipped"; continue; fi
    echo "[final] $name $suite start $(date '+%F %T')"
    if [ "$suite" = ours ]; then
      python -m v8.scripts.eval_v8 "$@" --seed0 "$s0" --n "$N" --workers "$W" --out "$base"
    else
      python -m v8.scripts.eval_v8 "$@" --suite shin --seed0 "$s0" --n "$N" --workers "$W" --out "$base"
    fi
    echo "[final] $name $suite done $(date '+%F %T')"
  done
}

run ppo_c_s0  --ckpt v8/results/runs/v8_ppo_c/last.pt
run pid_cam   --teacher pid_cam_kp1_vd0.6
run r10       --ckpt v8/results/runs/v8_r10/last.pt
run ppo_c_s1  --ckpt v8/results/runs/v8_ppo_c_s1/last.pt
run ppo_c_s2  --ckpt v8/results/runs/v8_ppo_c_s2/last.pt
run teacher   --teacher v8kfa
run pid_true  --teacher pid_true_kp1_vd0.6
echo "[final] finished $(date '+%F %T')"
