#!/usr/bin/env bash
# PLAN.md: 4 runs of level 15 with 2.4e6 steps and theta=B practice, all at once. Can be started again: what is done is skipped. Each finished run is pushed.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
[ "$(git branch --show-current)" = claude/stage05-diagnose-hidden-comm ] || exit 1
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium} B=experiments/stage05/diagnose_hidden_comm/b_practice D=experiments/stage05/diagnose_hidden_comm/b_practice/weights L=checkpoints/b_practice_logs
mkdir -p $L $D
one() {
  f=$1 s=$2 b=$D/s$2/$1/level_15
  [ -e $b.done ] && return 0
  .venv/bin/python tools/report_train.py --level 15 --family $f --seed $s --steps 2.4e6 --b-practice $B/level_15.json --out $D > $L/${f}_s$s.log 2>&1
  rc=$?; echo "$(date -u +%H:%M) $f seed $s exit $rc"
  [ $rc = 0 ] && [ -e $b.done ] || return 1
  (flock 9
   git add -f $b.done $b.json $b.pt $b.raw.pt $b.last.pt $b.episodes.json.gz
   git commit -qm "Level 15 with theta=B practice: $f seed $s trained

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Rv3a7B5cC7HxfXPknAoPvQ" -- $D/s$s/$f
   git push -q origin claude/stage05-diagnose-hidden-comm || echo "push failed") 9> $L/lock
}
for f in oracle_comm_gru no_comm_gru; do for s in 1 2; do one $f $s & done; done; wait
n=$(ls $D/s[12]/*/level_15.done 2>/dev/null | wc -l); echo "$(date -u) done: $n of 4"; [ $n = 4 ]
