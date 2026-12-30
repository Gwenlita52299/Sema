#!/usr/bin/env bash
# scratch.py all for the given runs (LEVEL:FAMILY:SEED); commits and pushes every finished run. Prints which ended, never a result.
set -uo pipefail
cd "$(dirname "$0")/../../.."
[ "$(git branch --show-current)" = claude/stage05-diagnose-hidden-comm ] || exit 1
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium}
H=experiments/stage05/diagnose_hidden_comm
.venv/bin/python $H/scratch.py all "$@" >> $H/scratch_runs.txt 2>&1 &
pid=$!
save() {
  for d in $(find $H/scratch -name '*.done' 2>/dev/null); do b=${d%.done}; git add -f $b.done $b.json $b.pt $b.raw.pt $b.last.pt $b.episodes.json.gz $b.steps.pt; done
  git add $H/scratch_runs.txt
  git diff --cached --quiet && return
  git commit -qm "Families with a channel under the hiding rule: $(find $H/scratch -name '*.done' | wc -l) of 12 runs

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Rv3a7B5cC7HxfXPknAoPvQ"
  git push -q 2>/dev/null || echo "push failed, tried again later"
}
n=0
while kill -0 $pid 2>/dev/null; do
  sleep 20; m=$(find $H/scratch -name '*.done' 2>/dev/null | wc -l)
  if [ "$m" != "$n" ]; then save; n=$m; fi
done
wait $pid; rc=$?; save; git push -q; date -u; tail -20 $H/scratch_runs.txt; exit $rc
