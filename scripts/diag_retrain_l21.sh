#!/usr/bin/env bash
# retrain/PLAN.md section 9: level 21, both families without a channel, seeds 1 and 2; then the evaluation. Does only what is missing.
set -uo pipefail
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = claude/stage05-diagnose-nocomm ] || exit 1
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium}
D=experiments/stage05/diagnose_nocomm/retrain W=checkpoints/diag_retrain
sha256sum -c --quiet $D/inputs.sha256 || exit 1
for f in no_comm_gru no_comm_mlp; do for s in 1 2; do
  (.venv/bin/python tools/diag_train.py --rule $D/rule.json --level 21 --family $f --seed $s --out $W > $W/logs/${f}_21_$s.log 2>&1
   echo "$(date -u +%H:%M) L21 $f seed $s exit $?"
   for x in done json pt last.pt episodes.json.gz; do cp -u $W/s$s/$f/level_21.$x $D/weights/s$s/$f/; done) &
done; done; wait
[ "$(ls $D/weights/s?/*/level_21.done | wc -l)" = 4 ] || exit 1
save() { git add $D/weights $D/eval_l21 2>/dev/null; git commit -qm "$1

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Rv3a7BLyuAm7Yy5AFrz37s"; git push -q origin claude/stage05-diagnose-nocomm; }
mkdir -p $D/eval_l21; save "Level 21 without a channel under the rule: 4 of 4 runs"
.venv/bin/python tools/diag_retrain_eval.py --units mech1:21 mech2:21 --out $D/eval_l21 2>&1 | grep done
.venv/bin/python tools/diag_retrain_report.py $D/eval_l21 > $D/eval_l21/tables.md
save "Level 21 without a channel under the rule: evaluation"; echo "finished $(date -u)"
