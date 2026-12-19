#!/usr/bin/env bash
# V8-4: DAgger rounds FIRST..LAST (7 Dec 2026, his "yes" on the V8-4 plan). Run from the repo root.
#   bash v8/scripts/dagger_rounds_v8.sh 1 5
# Each round r:
#   1. collect  the student (round 1: v8_bc/last.pt, else v8_r<r-1>/last.pt) flies 300 flights,
#               teacher v8kfa labels, beta 0.2      -> v8/results/dagger/r<r>/
#   2. build    V7's data builder                   -> v8/results/dagger_data/r<r>/
#   3. train    8 epochs from the last student on bc_data + dagger_data/r1..r<r> -> runs/v8_r<r>/
#   4. dev      our 400 dev flights                 -> runs/v8_r<r>/dev_last_100_v8.txt
#   5. stop rule (fixed 7 Dec): stop after 2 rounds in a row without a dev gain; at most 10 rounds
# Stops at the first error (set -e). After a power cut: delete the unfinished round's folders
# (v8/results/dagger/r<r>, dagger_data/r<r>, runs/v8_r<r>) and start again from that round.
set -euo pipefail
FIRST=${1:?first round}
LAST=${2:?last round}
R=v8/results
for r in $(seq "$FIRST" "$LAST"); do
  if [ "$r" -eq 1 ]; then PREV=$R/runs/v8_bc/last.pt; else PREV=$R/runs/v8_r$((r - 1))/last.pt; fi
  echo "[round] $r start $(date '+%F %T'), student $PREV"
  python -m v8.scripts.dagger_collect_v8 --ckpt "$PREV" --round "$r" --workers 6
  python -m v7.scripts.build_data_v7 --src "$R/dagger/r$r" --dst "$R/dagger_data/r$r"
  DATA="$R/bc_data"
  for k in $(seq 1 "$r"); do DATA="$DATA $R/dagger_data/r$k"; done
  # shellcheck disable=SC2086
  python -m v8.scripts.train_bc_v8 --name "v8_r$r" --init "$PREV" --epochs 8 --data $DATA
  python -m v8.scripts.eval_v8 --ckpt "$R/runs/v8_r$r/last.pt" --n 100 --workers 4
  echo "[round] $r done $(date '+%F %T')"
  set +e
  python -m v8.scripts.dagger_collect_v8 --stop-check "$r"
  code=$?
  set -e
  if [ "$code" -eq 3 ]; then echo "[round] STOP after round $r (stop rule)"; break; fi
  if [ "$code" -ne 0 ]; then echo "[round] stop check failed (code $code)"; exit "$code"; fi
done
echo "[round] finished $(date '+%F %T')"
