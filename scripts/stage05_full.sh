#!/usr/bin/env bash
# Stage 0.5 phase 4: train all 24 levels, packing and pushing every finished level so that a lost container costs at most the
# level in progress. Run it again after an interruption: it restores what was pushed and goes on with the missing runs.
#
#   SEMA_CHROMIUM=/opt/pw-browsers/chromium nohup scripts/stage05_full.sh > checkpoints/stage05_v31/full.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python RUNS=checkpoints/stage05_v31 PACKED=experiments/stage05/teachers_v31 SKILLS=checkpoints/stage05_r2
BRANCH=$(git branch --show-current)
VIEW_STEPS=${VIEW_STEPS:?} TUNE_STEPS=${TUNE_STEPS:?} JOBS=${JOBS:-4}
case "$BRANCH" in claude/*) ;; *) echo "refusing to push to '$BRANCH'"; exit 1 ;; esac

[ -d $SKILLS/skill ] || $PY tools/stage05_pack.py --restore --runs $SKILLS            # the archived skills, unchanged
mkdir -p $RUNS $PACKED
[ -e $RUNS/skill ] || ln -s ../stage05_r2/skill $RUNS/skill                           # a link: not packed again
$PY tools/stage05_pack.py --restore --runs $RUNS --packed $PACKED

save() {
  $PY tools/stage05_pack.py --runs $RUNS --packed $PACKED > /dev/null
  git add $PACKED
  git diff --cached --quiet -- $PACKED && return 0
  git commit -qm "Stage 0.5 phase 4: weights and training records ($(ls $PACKED/*/*.done | grep -vc /view/) of 96 family runs)

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Rv3a7B5cC7HxfXPknAoPvQ" -- $PACKED
  for w in 2 4 8 16; do git push -q origin "$BRANCH" && return 0; sleep $w; done
  echo "push failed, retried at the next save"
}

$PY tools/stage05_train.py --all --jobs "$JOBS" --view-steps "$VIEW_STEPS" --tune-steps "$TUNE_STEPS" --out $RUNS &
TRAIN=$!
while kill -0 $TRAIN 2>/dev/null; do sleep 60; save; done
wait $TRAIN; RC=$?
save
echo "training finished with status $RC"
exit $RC
