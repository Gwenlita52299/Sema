#!/usr/bin/env bash
# The 20 runs of experiments/stage05/diagnose_nocomm/retrain/PLAN.md, 4 at a time, longest first. Again after an interruption: does the
# missing ones, each from its start. Commits and pushes every finished run; prints which are done, never a result.
set -uo pipefail
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = claude/stage05-diagnose-nocomm ] || exit 1
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium}
D=experiments/stage05/diagnose_nocomm/retrain W=checkpoints/diag_retrain P=$D/weights
mkdir -p $W/logs $P
sums() { sha256sum tools/stage05_train.py tools/diag_train.py tools/recorder/batch_rollout.js $D/rule.json; }
[ -e $D/inputs.sha256 ] || sums > $D/inputs.sha256
[ "$(sums)" = "$(cat $D/inputs.sha256)" ] || { echo "code or rule changed since the first start"; exit 1; }
for f in no_comm_gru no_comm_mlp; do for l in 15 16 31 9 5; do for s in 1 2; do echo "$l $f $s"; done; done; done |
  xargs -P 4 -L 1 bash -c '.venv/bin/python tools/diag_train.py --rule '$D'/rule.json --level $0 --family $1 --seed $2 --out '$W' > '$W'/logs/${1}_$0_$2.log 2>&1; echo "$(date -u +%H:%M) L$0 $1 seed $2 exit $?"' &
pid=$!
save() {
  for d in $W/s*/*/level_*.done; do
    [ -e "$d" ] || continue
    b=${d%.done}; t=$P/$(dirname "${b#$W/}"); mkdir -p "$t"
    for x in done json pt episodes.json.gz; do cp -u "$b.$x" "$t/"; done
  done
  git add $P $D/inputs.sha256
  git diff --cached --quiet || git commit -qm "Small retraining test: $(find $P -name '*.done' | wc -l) of 20 runs

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Rv3a7BLyuAm7Yy5AFrz37s"
  git push -q origin claude/stage05-diagnose-nocomm 2>/dev/null || echo "push failed, tried again later"
}
while kill -0 $pid 2>/dev/null; do sleep 120; save; done
wait $pid; save; echo "finished $(date -u) with $(find $P -name '*.done' | wc -l) of 20"
