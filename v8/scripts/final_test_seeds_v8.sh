#!/usr/bin/env bash
# V8 FINAL TEST of a new training seed (2 Jan 2027, three complete chains BC -> DAgger -> PPO).
#   bash v8/scripts/final_test_seeds_v8.sh <seed> <best DAgger round> [workers]
#   bash v8/scripts/final_test_seeds_v8.sh 1 7 8        seed 1, DAgger model = v8_seed1_r7
# The same flights and the same command as final_test_v8.sh (10 Dec 2026; that file is unchanged):
#   our 4 paths:  seeds 40000 to 40499 (60 s limit)
#   Shin suite:   seeds 41000 to 41499 (Shin's 30 s limit and start rule)
# Three models: v8_seed<S>_bc, v8_seed<S>_r<round>, v8_seed<S>_ppo_c (last.pt of each), run ONCE.
# Output: v8/results/final/seed<S>_<bc|dagger|ppo>_<ours|shin>_500.jsonl / .txt
# A part whose .txt exists is skipped (safe to restart after a power cut; an unfinished part is
# flown again from its start, the same flights).
set -euo pipefail
S=${1:?training seed (1 or 2)}
ROUND=${2:?best DAgger round}
W=${3:-8}
N=${N:-500}
OUT=${OUT:-v8/results/final}
RUNS=${RUNS:-v8/results/runs}
case "$S" in [1-9]) ;; *) echo "seed must be 1 to 9 (seed 0 is done: final_test_v8.sh)"; exit 2 ;; esac
BC=$RUNS/v8_seed${S}_bc/last.pt
DAG=$RUNS/v8_seed${S}_r${ROUND}/last.pt
PPO=$RUNS/v8_seed${S}_ppo_c/last.pt
for f in "$BC" "$DAG" "$PPO"; do [ -f "$f" ] || { echo "missing $f"; exit 2; }; done
# the DAgger model must be the one that PPO started from
grep -q "\"init\": \".*v8_seed${S}_r${ROUND}/last.pt\"" "$RUNS/v8_seed${S}_ppo_c/config.json" || {
  echo "v8_seed${S}_ppo_c did not start from v8_seed${S}_r${ROUND}: wrong round?"; exit 2; }
mkdir -p "$OUT"

run() {   # run <name> <checkpoint>
  local name=$1 ck=$2
  local suite s0 base
  for suite in ours shin; do
    if [ "$suite" = ours ]; then s0=40000; else s0=41000; fi
    base="$OUT/${name}_${suite}_${N}"
    if [ -f "$base.txt" ]; then echo "[final] $name $suite: done before, skipped"; continue; fi
    echo "[final] $name $suite start $(date '+%F %T'), $ck"
    python -m v8.scripts.eval_v8 --ckpt "$ck" --suite "$suite" --seed0 "$s0" --n "$N" --workers "$W" --out "$base"
    echo "[final] $name $suite done $(date '+%F %T')"
  done
}

run "seed${S}_bc" "$BC"
run "seed${S}_dagger" "$DAG"
run "seed${S}_ppo" "$PPO"
echo "[final] finished $(date '+%F %T')"
