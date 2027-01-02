#!/usr/bin/env bash
# strict-v3.3 链路小规模试跑：Stage 1 产数 -> SFT -> DAgger -> VoI -> RL -> 评测矩阵。
# 试跑，不可用于训练或结论：教师是 5 关小试的权重，产物全部带 not_for_training，正式打包、SFT、RL 会拒绝。
#
#   bash scripts/smoke_v33.sh teachers|stage1|stage1_keep|check|speed|record|stage2|dagger|voi|rl|rl_real|matrix|report
#
# 每段用上一段的产出，放在 results/v33_smoke；跑过且命令没变的步骤自动跳过。只用 L15、17、21、27、31，不碰留出关。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python RUN=results/v33_smoke T=results/trial_teachers MODEL=models/GameScaling-0.8B-S3 PORT=8094
ONE="env OMP_NUM_THREADS=1 $PY"                 # the tiny model and the checks: more threads are 6-13 times slower here
TRIAL="--teacher-ckpt $T --trial-teachers"
if [ -z "${SEMA_CHROMIUM:-}" ] && [ -x /opt/pw-browsers/chromium ]; then export SEMA_CHROMIUM=/opt/pw-browsers/chromium; fi
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$RUN"
fresh() { rm -rf "$RUN/$1" "$RUN/steps/$1.json"; }      # 删了产物就要忘掉“跑过”，不然会被跳过
step() { $PY tools/smoke_step.py --run "$RUN" "$@"; }

case "${1:-}" in
teachers)                       # 小试权重不在本分支，从公开成绩的那个分支取。种子 1
  B=origin/claude/stage05-diagnose-nocomm; E=experiments/stage05
  git fetch -q origin claude/stage05-diagnose-nocomm
  for f in oracle_comm oracle_comm_gru; do
    mkdir -p "$T/$f"
    for x in 15 17 21 27 31; do
      d=$E/diagnose_hidden_comm/pilot/weights/s1; [ "$x" = 31 ] && d=$E/diagnose_nocomm/report_trial/weights_calm/s1
      for e in pt done json; do git show "$B:$d/$f/level_$x.$e" > "$T/$f/level_$x.$e"; done
    done
  done ;;
stage1)                         # L15 的小试教师没练成，几乎每局都超时：不在这里，见 stage1_keep
  rm -rf "$RUN/steps"           # 数据换了，后面各步都要重跑
  $PY tools/gen_teacher_data.py $TRIAL --levels 17 21 27 31 --target-steps 4000 --target-twins 0 --max-twins-per-episode 16 --pages 4 --seed 11 --out $RUN/stage1 ;;
stage1_keep)                    # 只查 L15 的画面、文本：连失败的局也留下
  $PY tools/gen_teacher_data.py $TRIAL --levels 15 --keep-failed --max-steps 150 --target-steps 300 --target-twins 0 --pages 2 --seed 12 --out $RUN/stage1_L15 ;;
check)
  $PY tools/check_stage1_data.py $RUN/stage1 --replay 12 --pages 3 --save $RUN/reports --out $RUN/check.json
  $PY tools/check_stage1_data.py $RUN/stage1_L15 --replay 2 --pages 2 --save $RUN/reports --out $RUN/check_L15.json ;;
speed)                          # 机器上不能有别的活。先不做孪生，测每步的钱；再做孪生，测每组的钱。同一种子，开头几局相同
  for n in 1 2 4; do
    rm -rf "$RUN/speed_$n"
    $PY tools/gen_teacher_data.py $TRIAL --levels 17 21 27 31 --target-steps $((n * 450)) --target-twins 0 --max-twins-per-episode 0 --pages $n --seed 21 --out "$RUN/speed_$n"
  done
  rm -rf "$RUN/speed_twins"
  $PY tools/gen_teacher_data.py $TRIAL --levels 17 21 27 31 --target-steps 1800 --target-twins 0 --max-twins-per-episode 8 --pages 4 --seed 21 --out "$RUN/speed_twins" ;;
record)                         # 先记录、后渲染：同一批局直接产和后渲染，逐字节比
  A="$TRIAL --levels 17 21 27 31 --keep-failed --target-steps 2000 --target-twins 0 --max-twins-per-episode 4 --pages 4 --seed 32"
  rm -rf "$RUN"/rec_direct "$RUN"/rec_only "$RUN"/rec_drawn
  $PY tools/gen_teacher_data.py $A --out $RUN/rec_direct
  $PY tools/gen_teacher_data.py $A --record-only --out $RUN/rec_only
  $PY tools/render_records.py $RUN/rec_only --out $RUN/rec_drawn --shard 1/2
  $PY tools/render_records.py $RUN/rec_only --out $RUN/rec_drawn
  $PY tools/compare_datasets.py $RUN/rec_direct $RUN/rec_drawn --out $RUN/same_stage1.json ;;
stage2)
  $PY tools/smoke_v33.py setup --run $RUN --model $MODEL
  step --name pack -- $PY tools/pack_sft.py $RUN/stage1 --pack-chunks --allow-smoke-data --chunk-size 4 --all-modes --prompt-style v3 --no-tar
  step --name check --after pack -- $ONE tools/train_sft.py --config $RUN/configs/check.json --check
  step --name batch --after pack -- $PY tools/smoke_v33.py batch --run $RUN
  step --name sft_real --after batch -- $PY tools/train_sft.py --config $RUN/configs/sft_real.json
  step --name tiny_model -- $PY tools/smoke_models.py tiny-vlm --base $MODEL --out $RUN/tiny_model
  step --name sft_tiny --after batch tiny_model -- $ONE tools/train_sft.py --config $RUN/configs/sft_tiny.json
  step --name sharpen --after sft_tiny -- $PY tools/smoke_v33.py sharpen --run $RUN ;;
dagger)                         # 学生是极小模型：它原地跳，必然卡住，教师就要接管
  fresh dagger
  step --name dagger --serve "$ONE tools/serve_gamescaling_mps.py --model $RUN/sft_tiny_sharp --device cpu --dtype float32 --ccg10 --close-think --port $PORT" \
    --health "http://127.0.0.1:$PORT/health" -- $PY tools/dagger_rewind.py $TRIAL --round 1 --levels 21 27 --base-url "http://127.0.0.1:$PORT/v1" \
    --max-tokens 96 --temperature 0 --prompt-style v3 --pages 1 --max-vlm-steps 60 --max-episodes 4 --target-steps 100000 --out $RUN/dagger
  step --name merge --after dagger -- $PY tools/dagger_rewind.py --round 1 --levels 17 21 27 31 --base-jsonl $RUN/stage1/stage1_main.jsonl \
    --merge-shards $RUN/stage1/stage1_twins.jsonl $RUN/dagger/dagger_r1.jsonl --out $RUN/merged
  step --name pack_merged --after merge -- $PY tools/pack_sft.py $RUN/merged --pack-chunks --allow-smoke-data --input-jsonl $RUN/merged/merged_r1.jsonl \
    --chunk-size 4 --prompt-style v3 --no-tar
  step --name check_merged --after pack_merged -- $ONE tools/train_sft.py --config $RUN/configs/check_merged.json --check ;;
voi)
  fresh voi
  step --name voi -- $PY tools/voi_offline.py $TRIAL --levels 17 21 27 31 --episodes 4 --k 2 --max-events 3 --out $RUN/voi ;;
rl)
  fresh rl_tiny
  step --name rl_tiny -- $ONE tools/train_grpo.py --config $RUN/configs/rl_tiny.json ;;
rl_real)
  fresh rl_real
  step --name rl_real -- $PY tools/train_grpo.py --config $RUN/configs/rl_real.json ;;
matrix)
  fresh matrix
  $PY tools/smoke_v33.py matrix --run $RUN
  step --name matrix -- $ONE tools/matrix_runner.py --config $RUN/configs/matrix.json --out $RUN/matrix ;;
report)
  $PY tools/smoke_v33.py report --run $RUN ;;
*) sed -n 2,8p "$0"; exit 2 ;;
esac
