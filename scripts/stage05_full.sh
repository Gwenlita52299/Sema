#!/usr/bin/env bash
# Stage 0.5 phase 4: train the 24 levels, packing and pushing every finished run so that a lost container costs at most the runs
# in progress. Run it again after an interruption: it restores what was pushed and goes on with the missing runs.
#
#   SEMA_CHROMIUM=/opt/pw-browsers/chromium nohup scripts/stage05_full.sh > checkpoints/stage05_full.log 2>&1 &
#
# 1. `view` on all levels, each with its budget B_L calibrated on 64 design-seed games.
# 2. The four families on the levels where B_L does not depend on the cap "reference + 25" (tools/stage05_budgets.py).
#    The other levels wait for a decision about that cap; LEVELS="..." names them explicitly afterwards.
set -uo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python RUNS=checkpoints/stage05_v31 PACKED=experiments/stage05/teachers_v31 SKILLS=checkpoints/stage05_r2
BRANCH=$(git branch --show-current)
STEPS="--view-steps 5e5 --tune-steps 8e5 --jobs ${JOBS:-4} --out $RUNS"
case "$BRANCH" in claude/*) ;; *) echo "refusing to push to '$BRANCH'"; exit 1 ;; esac

[ -d $SKILLS/skill ] || $PY tools/stage05_pack.py --restore --runs $SKILLS            # the archived skills, unchanged
mkdir -p $RUNS $PACKED
[ -e $RUNS/skill ] || ln -s ../stage05_r2/skill $RUNS/skill                           # a link: not packed again
$PY tools/stage05_pack.py --restore --runs $RUNS --packed $PACKED

save() {
  $PY tools/stage05_pack.py --runs $RUNS --packed $PACKED > /dev/null
  $PY tools/stage05_budgets.py --runs $PACKED > /dev/null
  git add $PACKED
  git diff --cached --quiet -- $PACKED || git commit -qm "Stage 0.5 phase 4: weights and records ($(ls $PACKED/view/*.done 2>/dev/null | wc -l) of 24 view, $(ls $PACKED/*comm*/*.done 2>/dev/null | wc -l) of 96 family runs)

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Rv3a7B5cC7HxfXPknAoPvQ" -- $PACKED
  [ "$(git rev-parse HEAD)" = "$(git rev-parse "origin/$BRANCH")" ] && return 0
  for w in 2 4 8 16; do git push -q origin "$BRANCH" && return 0; sleep $w; done
  echo "push failed, retried at the next save"
}

run() {                                                                              # train in the background, save every minute
  $PY tools/stage05_train.py --all $STEPS "$@" &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do sleep 60; save; done
  wait $pid; local rc=$?
  save
  return $rc
}

run --families || { echo "view training failed"; exit 1; }
$PY tools/stage05_budgets.py --runs $PACKED
LEVELS=${LEVELS:-$($PY tools/stage05_budgets.py --runs $PACKED --same)}
echo "families on levels: $LEVELS"
run --families oracle_comm no_comm_gru oracle_comm_gru no_comm_mlp --levels $LEVELS; RC=$?
echo "training finished with status $RC"
exit $RC
