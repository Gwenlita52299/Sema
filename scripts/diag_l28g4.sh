#!/usr/bin/env bash
# view_l28_g4/PLAN.md: two seeds of `view` for group 4 of level 28, evaluation, and only if over the line the timing of messages
set -uo pipefail
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = claude/stage05-diagnose-nocomm ] || exit 1
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium}
D=experiments/stage05/diagnose_nocomm/view_l28_g4 W=checkpoints/diag_view_l28_g4
mkdir -p $W/logs
for s in 3 4; do
  (.venv/bin/python tools/diag_l28g4.py train --seed $s --out $W > $W/logs/s$s.log 2>&1; echo "$(date -u +%H:%M) seed $s exit $?") &
done; wait
for s in 3 4; do [ -f $W/s$s/view/level_28.done ] || exit 1; mkdir -p $D/weights/s$s/view; cp $W/s$s/view/level_28.* $D/weights/s$s/view/; done
.venv/bin/python tools/diag_l28g4.py judge --out $D/weights --file $D/eval.json || exit 1
cat $D/eval.json
grep -q '"over_the_line": true' $D/eval.json || { echo "not over the line: stop"; exit 0; }
.venv/bin/python tools/diag_l28g4.py after --out $D/weights --file $D/eval.json --to $D
echo "finished $(date -u)"
