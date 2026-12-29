#!/usr/bin/env bash
# Stage 0.5 phase 4: train the 24 levels, packing and pushing every finished run so that a lost container costs at most the runs
# in progress. Run it again after an interruption: it restores what was pushed and goes on with the missing runs.
#
#   SEMA_CHROMIUM=/opt/pw-browsers/chromium nohup scripts/stage05_full.sh view > checkpoints/stage05_full.log 2>&1 &
#
# `view` trains step 1 and stops. `families` trains step 2, only when it has been cleared: the rules of the messages may still change.
# `families 15 17 ...` trains only these levels. On 2026-12-28 they were divided between two machines, all families of a level on one:
# 1-9, 11, 12, 16 on the branch claude/strict-v3-downstream; 15, 17, 19, 20, 21, 23, 24, 26, 27, 28, 30, 31 here.
# The families start from the packed (half precision) .raw.pt and the packed B_L of `view`; their SHA-256 go to families_from.sha256.
#
# 1. `view` on all levels, each with its budget B_L calibrated on 64 design-seed games.
# 2. The four families on all 24 levels. B_L = min(H - 80, P90 + 25), the same formula everywhere. The former cap "reference + 25"
#    was dropped on 2026-12-28 with the user's approval, after the pilots had been seen and before the test seeds were opened.
set -uo pipefail
PART=${1:-}; case "$PART" in view|families) ;; *) echo "usage: $0 view | families [level ...]"; exit 2 ;; esac
shift; LEVELS="$*"
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python RUNS=checkpoints/stage05_v31$([ "$PART" = families ] && echo _families) PACKED=experiments/stage05/teachers_v31 SKILLS=checkpoints/stage05_r2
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

if [ "$PART" = view ]; then
  run --families; RC=$?
  $PY tools/stage05_budgets.py --runs $PACKED
  echo "view finished with status $RC; the families are not started"
  exit $RC
fi
[ "$(ls $RUNS/view/*.done | wc -l)" = 24 ] || { echo "view is not complete"; exit 1; }
(cd $PACKED && sha256sum view/level_*.raw.pt view/level_*.json budgets.json) > $PACKED/families_from.sha256
run ${LEVELS:+--levels $LEVELS} --families oracle_comm no_comm_gru oracle_comm_gru no_comm_mlp; RC=$?
echo "training finished with status $RC"
exit $RC
