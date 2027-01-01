#!/usr/bin/env bash
# V8-4: DAgger rounds FIRST..LAST (7 Dec 2026, his "yes" on the V8-4 plan). Run from the repo root.
#   bash v8/scripts/dagger_rounds_v8.sh 1 5          seed 0 (as before)
#   bash v8/scripts/dagger_rounds_v8.sh 1 10 1       training seed 1 (1 Jan 2027, three chains)
# Each round r (folder names of seed 0):
#   1. collect  the student (round 1: v8_bc/last.pt, else v8_r<r-1>/last.pt) flies 300 flights,
#               teacher v8kfa labels, beta 0.2      -> v8/results/dagger/r<r>/
#   2. build    V7's data builder                   -> v8/results/dagger_data/r<r>/
#   3. train    8 epochs from the last student on bc_data + dagger_data/r1..r<r> -> runs/v8_r<r>/
#   4. dev      our 400 dev flights                 -> runs/v8_r<r>/dev_last_100_v8.txt
#   5. stop rule (fixed 7 Dec): stop after 2 rounds in a row without a dev gain; at most 10 rounds
# Training seed S >= 1: the same steps and settings; only the seed (flights, batch order) and the
# folders change: runs/v8_seed<S>_bc (start), runs/v8_seed<S>_r<r>, dagger_seed<S>/r<r>,
# dagger_data_seed<S>/r<r>. All seeds share v8/results/bc_data.
# Stops at the first error (set -e). After a power cut: delete the unfinished round's folders
# (seed 0: v8/results/dagger/r<r>, dagger_data/r<r>, runs/v8_r<r>; seed S: the three folders of
# that seed above) and start again from that round.
set -euo pipefail
FIRST=${1:?first round}
LAST=${2:?last round}
SEED=${3:-0}
case "$SEED" in [0-9]) ;; *) echo "seed must be 0 to 9, got '$SEED'"; exit 2 ;; esac
R=v8/results
if [ "$SEED" -eq 0 ]; then
  P=v8; D=$R/dagger; B=$R/dagger_data
else
  P=v8_seed$SEED; D=$R/dagger_seed$SEED; B=$R/dagger_data_seed$SEED
  for f in last.pt dev_last_100_v8.txt; do          # round 0 must be finished (trained and tested)
    [ -f "$R/runs/${P}_bc/$f" ] || { echo "missing $R/runs/${P}_bc/$f: run BC of seed $SEED and its dev test first"; exit 2; }
  done
  echo "[round] training seed $SEED"
fi
for r in $(seq "$FIRST" "$LAST"); do
  if [ "$r" -eq 1 ]; then PREV=$R/runs/${P}_bc/last.pt; else PREV=$R/runs/${P}_r$((r - 1))/last.pt; fi
  echo "[round] $r start $(date '+%F %T'), student $PREV"
  python -m v8.scripts.dagger_collect_v8 --ckpt "$PREV" --round "$r" --workers 6 --seed "$SEED"
  python -m v7.scripts.build_data_v7 --src "$D/r$r" --dst "$B/r$r"
  DATA="$R/bc_data"
  for k in $(seq 1 "$r"); do DATA="$DATA $B/r$k"; done
  # shellcheck disable=SC2086
  python -m v8.scripts.train_bc_v8 --name "${P}_r$r" --init "$PREV" --epochs 8 --seed "$SEED" --data $DATA
  python -m v8.scripts.eval_v8 --ckpt "$R/runs/${P}_r$r/last.pt" --n 100 --workers 4
  echo "[round] $r done $(date '+%F %T')"
  set +e
  python -m v8.scripts.dagger_collect_v8 --stop-check "$r" --seed "$SEED"
  code=$?
  set -e
  if [ "$code" -eq 3 ]; then echo "[round] STOP after round $r (stop rule)"; break; fi
  if [ "$code" -ne 0 ]; then echo "[round] stop check failed (code $code)"; exit "$code"; fi
done
echo "[round] finished $(date '+%F %T')"
