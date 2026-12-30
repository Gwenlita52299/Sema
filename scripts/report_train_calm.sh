#!/usr/bin/env bash
# pilot/PLAN.md, section 5: the 8 runs of level 31 with more undisturbed games, 4 at a time. Can be started again: what is done is skipped.
# Each finished run is pushed. Stops starting new ones after a failure.
set -uo pipefail
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = claude/stage05-diagnose-nocomm ] || exit 1
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium} D=experiments/stage05/diagnose_nocomm/report_trial/weights_calm L=checkpoints/report_trial_calm_logs
mkdir -p $L $D
one() {
  f=$1 s=$2 b=$D/s$2/$1/level_31
  [ -e $b.done ] && return 0
  .venv/bin/python experiments/stage05/diagnose_hidden_comm/pilot/calm_train.py --family $f --seed $s --out $D > $L/${f}_s$s.log 2>&1
  rc=$?; echo "$(date -u +%H:%M) $f seed $s exit $rc"
  [ $rc = 0 ] && [ -e $b.done ] || return 255
  (flock 9
   git add -f $b.done $b.json $b.pt $b.raw.pt $b.last.pt $b.episodes.json.gz
   git commit -qm "REPORT trial, more undisturbed games: level 31 $f seed $s trained

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Rv3a7BLyuAm7Yy5AFrz37s" -- $D/s$s/$f
   git push -q origin claude/stage05-diagnose-nocomm || echo "push failed") 9> $L/lock
}
export -f one
for f in oracle_comm_gru no_comm_gru oracle_comm no_comm_mlp; do for s in 1 2; do echo $f $s; done; done | xargs -P 4 -L 1 bash -c 'one "$@"' _
n=$(ls $D/s[12]/*/level_31.done 2>/dev/null | wc -l); echo "$(date -u) done: $n of 8"; [ $n = 8 ]
