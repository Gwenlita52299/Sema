#!/usr/bin/env bash
# Stage 0.5 phase 4, step 2 on two machines: this one trains the four families on 12 levels, the settings of stage05_full.sh.
# usage: scripts/stage05_families_half1.sh CODE_COMMIT      (again after an interruption: goes on with the missing runs)
# Starts from the packed `view` weights and their B_L in teachers_v31; leaves SHA256SUMS and budgets.json alone.
set -uo pipefail
CODE=${1:?code commit}
LEVELS="1 2 3 4 5 6 7 8 9 11 12 16"
FAMILIES="oracle_comm no_comm_gru oracle_comm_gru no_comm_mlp"
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium}
PY=.venv/bin/python RUNS=checkpoints/stage05_v31 PACKED=experiments/stage05/teachers_v31 SKILLS=checkpoints/stage05_r2 TMP=checkpoints/stage05_v31_packed
BRANCH=claude/strict-v3-downstream
[ "$(git branch --show-current)" = "$BRANCH" ] || { echo "not on $BRANCH"; exit 1; }
git diff --quiet "$CODE" -- tools configs || { echo "tools/ is not that of $CODE"; exit 1; }

mkdir -p $RUNS $TMP
if [ ! -d $SKILLS/skill ]; then $PY tools/stage05_pack.py --restore --runs $SKILLS > /dev/null 2>&1; fi
for l in $LEVELS; do [ -e $SKILLS/skill/level_$(printf %02d "$l").raw.pt ] || { echo "no skill of level $l"; exit 1; }; done
[ -e $RUNS/skill ] || ln -s ../stage05_r2/skill $RUNS/skill
$PY tools/stage05_pack.py --restore --runs $RUNS --packed $PACKED || exit 1
[ -e $PACKED/half1_inputs.sha256 ] || (cd $PACKED && for l in $LEVELS; do sha256sum view/level_$(printf %02d "$l").raw.pt; done && sha256sum budgets.json) > $PACKED/half1_inputs.sha256
(cd $PACKED && grep view/ half1_inputs.sha256 | sha256sum -c --quiet) || exit 1

save() {
  $PY tools/stage05_pack.py --runs $RUNS --packed $TMP > /dev/null
  for f in $FAMILIES; do [ -d $TMP/$f ] && mkdir -p $PACKED/$f && cp -u $TMP/$f/level_* $PACKED/$f/; done
  (cd $PACKED && for f in $FAMILIES; do [ -d "$f" ] && sha256sum "$f"/level_*; done) > $PACKED/half1_outputs.sha256
  git add $PACKED
  git diff --cached --quiet -- $PACKED || git commit -qm "Stage 0.5 phase 4: families, half 1 ($(ls $PACKED/*comm*/*.done 2>/dev/null | wc -l) of 48 runs)

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Rv3a7BLyuAm7Yy5AFrz37s" -- $PACKED
  [ "$(git rev-parse HEAD)" = "$(git rev-parse "origin/$BRANCH")" ] && return 0
  for w in 2 4 8 16; do git push -q origin "$BRANCH" && return 0; sleep $w; done
  echo "push failed, retried at the next save"
}

$PY tools/stage05_train.py --all --levels $LEVELS --view-steps 5e5 --tune-steps 8e5 --jobs "${JOBS:-4}" --out $RUNS --families $FAMILIES &
pid=$!
while kill -0 $pid 2>/dev/null; do sleep 60; save; done
wait $pid; RC=$?
save
echo "half 1 finished with status $RC"
exit $RC
