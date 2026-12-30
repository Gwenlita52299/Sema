#!/usr/bin/env bash
# batch.sh main | calm: all runs of the pilot, or of PLAN.md section 5, 4 at a time; finished ones are skipped. Commits and pushes every finished
# run. Prints which ended, never a result.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
[ "$(git branch --show-current)" = claude/stage05-diagnose-hidden-comm ] || exit 1
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium}
export P=experiments/stage05/diagnose_hidden_comm/pilot
if [ "$1" = main ]; then
  export D=$P/weights; all=20
  jobs=$(for f in oracle_comm_gru oracle_comm; do for l in 15 17 31 21 27; do for s in 1 2; do echo "$l:$f:$s"; done; done; done)
else
  export D=$P/weights_calm; all=8
  jobs=$(for f in oracle_comm_gru no_comm_gru oracle_comm no_comm_mlp; do for s in 1 2; do echo "31:$f:$s"; done; done)
fi
one() {
  IFS=: read -r l f s <<< "$1"; b=$D/s$s/$f/level_$l
  [ -e "$b.done" ] && return
  mkdir -p "$(dirname "$b")"; echo "$(date -u +%H:%M:%S) start $1"
  if [ "$D" = "$P/weights" ]; then .venv/bin/python tools/report_train.py --level "$l" --family "$f" --seed "$s" --out "$D" > "$b.log" 2>&1
  else .venv/bin/python $P/calm_train.py --family "$f" --seed "$s" --out "$D" > "$b.log" 2>&1; fi
  echo "$(date -u +%H:%M:%S) end $1 exit $?"
}
export -f one
echo "$jobs" | xargs -P 4 -I{} bash -c 'one {}' >> $P/runs_$1.txt 2>&1 &
pid=$!
save() {
  for d in $(find $D -name '*.done' 2>/dev/null); do b=${d%.done}; git add -f $b.done $b.json $b.pt $b.raw.pt $b.last.pt $b.episodes.json.gz; done
  git add $P/runs_$1.txt
  git diff --cached --quiet && return
  git commit -qm "Pilot with REPORT, $1: $(find $D -name '*.done' | wc -l) of $all runs

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Rv3a7B5cC7HxfXPknAoPvQ"
  git push -q 2>/dev/null || echo "push failed, tried again later"
}
n=0
while kill -0 $pid 2>/dev/null; do
  sleep 20; m=$(find $D -name '*.done' 2>/dev/null | wc -l)
  if [ "$m" != "$n" ]; then save $1; n=$m; fi
done
wait $pid; save $1; git push -q; date -u; tail -30 $P/runs_$1.txt; [ "$(find $D -name '*.done' | wc -l)" = $all ]
