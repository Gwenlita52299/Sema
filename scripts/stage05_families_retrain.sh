#!/usr/bin/env bash
# Stage 0.5 phase 4, step 2 again, after the fix of the waypoints (memory rule own-sight-v3.1): the four families of some levels from the start.
# usage: scripts/stage05_families_retrain.sh CODE_COMMIT level [level ...]     (again after an interruption: goes on with the missing runs)
# TUNE_STEPS and JOBS only for a trial run in a throwaway clone.
#
# The same on both machines. Same settings as before: 8e5 steps, one seed, start from the packed `view` weights and their B_L. The families of
# the old kernel must have been moved to experiments/stage05/teachers_v31_old_waypoints before; the script stops if it finds one.
set -uo pipefail
CODE=${1:?code commit}; shift
LEVELS="$*"; [ -n "$LEVELS" ] || { echo "no levels"; exit 2; }
FAMILIES="oracle_comm no_comm_gru oracle_comm_gru no_comm_mlp"
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium}
PY=.venv/bin/python RUNS=checkpoints/stage05_v31_own_sight PACKED=experiments/stage05/teachers_v31 SKILLS=checkpoints/stage05_r2 TMP=checkpoints/stage05_v31_own_sight_packed
BRANCH=$(git branch --show-current)
case "$BRANCH" in claude/*) ;; *) echo "refusing to push to '$BRANCH'"; exit 1 ;; esac
LIST=$PACKED/families_of_$(basename "$BRANCH")                                       # .inputs.sha256, .outputs.sha256
git diff --quiet "$CODE" -- tools configs || { echo "tools/ is not that of $CODE"; exit 1; }
for f in $PACKED/*comm*/level_*.json; do
  [ -e "$f" ] && ! grep -q '"memory_rule": "own-sight-v3.1"' "$f" && { echo "$f is of the old kernel: move it away first"; exit 1; }
done

mkdir -p $RUNS $TMP
# The archive holds no .pt of its `view`, so the restore stops there, after the skills. Only the skills are needed.
[ -d $SKILLS/skill ] || $PY tools/stage05_pack.py --restore --runs $SKILLS > /dev/null 2>&1
for l in $LEVELS; do [ -s "$SKILLS/skill/level_$(printf %02d "$l").raw.pt" ] || { echo "no skill of level $l"; exit 1; }; done
[ -e $RUNS/skill ] || ln -s ../stage05_r2/skill $RUNS/skill
$PY tools/stage05_pack.py --restore --runs $RUNS --packed $PACKED || exit 1
inputs() { (cd $PACKED && for l in $LEVELS; do sha256sum "view/level_$(printf %02d "$l").raw.pt"; done && sha256sum budgets.json); }
[ -e "$LIST.inputs.sha256" ] || inputs > "$LIST.inputs.sha256"
[ "$(inputs)" = "$(cat "$LIST.inputs.sha256")" ] || { echo "the starting weights, B_L or levels are not those of the first start"; exit 1; }

save() {
  $PY tools/stage05_pack.py --runs $RUNS --packed $TMP > /dev/null
  for l in $LEVELS; do for f in $FAMILIES; do
    for x in $TMP/$f/level_$(printf %02d "$l").*; do [ -e "$x" ] && mkdir -p $PACKED/$f && cp -u "$x" $PACKED/$f/; done
  done; done
  (cd $PACKED && for l in $LEVELS; do for f in $FAMILIES; do ls "$f/level_$(printf %02d "$l")".* 2>/dev/null; done; done | sort | xargs -r sha256sum) > "$LIST.outputs.sha256"
  git add $PACKED
  git diff --cached --quiet -- $PACKED || git commit -qm "Stage 0.5 phase 4: families after the waypoint fix ($(ls $PACKED/*comm*/*.done 2>/dev/null | wc -l) runs here)

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: ${SESSION_URL:?set SESSION_URL to the session that runs this}" -- $PACKED
  [ "$(git rev-parse HEAD)" = "$(git rev-parse "origin/$BRANCH")" ] && return 0
  for w in 2 4 8 16; do git push -q origin "$BRANCH" && return 0; sleep $w; done
  echo "push failed, retried at the next save"
}
: "${SESSION_URL:?set SESSION_URL to the session that runs this}"

$PY tools/stage05_train.py --all --levels $LEVELS --view-steps 5e5 --tune-steps "${TUNE_STEPS:-8e5}" --jobs "${JOBS:-4}" --out $RUNS --families $FAMILIES &
pid=$!
while kill -0 $pid 2>/dev/null; do sleep 60; save; done
wait $pid; RC=$?
save
echo "families finished with status $RC"
exit $RC
