#!/usr/bin/env bash
# REPORT trial: the 8 runs without a channel (levels 17, 27; two families; seeds 1, 2), 4 at a time. Start only after the review.
# Can be started again: what is done is skipped. Each finished run is pushed.
set -uo pipefail
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = claude/stage05-diagnose-nocomm ] || exit 1
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium} W=checkpoints/report_trial_silent D=experiments/stage05/diagnose_nocomm/report_trial/weights
mkdir -p $W/logs
one() {
  lv=$1 f=$2 s=$3
  .venv/bin/python tools/report_train.py --level $lv --family $f --seed $s --out $W > $W/logs/L${lv}_${f}_s$s.log 2>&1
  rc=$?; echo "$(date -u +%H:%M) L$lv $f seed $s exit $rc"
  [ $rc = 0 ] || return $rc
  (flock 9
   mkdir -p $D/s$s/$f && cp $W/s$s/$f/level_$lv.* $D/s$s/$f/
   git add -f $D/s$s/$f/level_$lv.*
   git commit -qm "REPORT trial: level $lv $f seed $s trained

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Rv3a7BLyuAm7Yy5AFrz37s" -- $D/s$s/$f
   git push -q origin claude/stage05-diagnose-nocomm || echo "push failed") 9> $W/lock
}
export -f one
for s in 1 2; do for f in no_comm_gru no_comm_mlp; do for lv in 17 27; do echo $lv $f $s; done; done; done | xargs -P 4 -L 1 bash -c 'one "$@"' _
n=$(ls $W/s[12]/no_comm_*/level_*.done 2>/dev/null | wc -l); echo "$(date -u) done: $n of 8"; [ $n = 8 ]
