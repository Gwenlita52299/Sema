#!/bin/bash
# The pilot of PLAN.md, section 4. bash pilot.sh C "--mask-ease 0.6"      8 runs, 4 at a time, GRU first; what is done is skipped.
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1 SEMA_CHROMIUM=${SEMA_CHROMIUM:-/opt/pw-browsers/chromium} ARM=$1 OPT=$2 D=experiments/stage05/second_test/pilot_$1
run() {
  out=$D/s$2; mkdir -p "$out/$1"
  [ -f "$out/$1/level_15.done" ] && exit 0
  for try in 1 2 3; do
    echo "{\"event\":\"start\",\"family\":\"$1\",\"seed\":$2,\"time\":\"$(date -u +%FT%TZ)\",\"commit\":\"$(git rev-parse HEAD)\"}" >> "$D/runs.jsonl"
    .venv/bin/python tools/stage05_train.py --level 15 --family "$1" --seed "$2" --out "$out" --init experiments/stage05/teachers_v33_bases/view/level_15.raw.pt \
      --tune-steps 3840000 --rounds 18 --distill-batch 16000 --mix 0.5 0.25 0.25 $OPT > "$out/$1/level_15.log" 2>&1; rc=$?
    echo "{\"event\":\"end\",\"exit\":$rc,\"family\":\"$1\",\"seed\":$2,\"time\":\"$(date -u +%FT%TZ)\"}" >> "$D/runs.jsonl"
    [ $rc = 0 ] && exit 0
  done
}
export -f run
printf '%s\n' "oracle_comm_gru 11" "no_comm_gru 11" "oracle_comm_gru 12" "no_comm_gru 12" "oracle_comm 11" "no_comm_mlp 11" "oracle_comm 12" "no_comm_mlp 12" | xargs -P 4 -L 1 bash -c 'run "$0" "$1"'
