#!/usr/bin/env bash
# Stage 2 / 2.5 链路试跑：产数 -> 打包 -> SFT -> 评测 -> 服务 -> DAgger -> 合并 -> VoI/Critic，每段用上一段的产出。
# 试跑，不可用于训练或结论：数据带 not_for_training 标记，train_sft.py 默认拒收。
#
#   bash scripts/smoke_stage2.sh                                 # CPU，最小规模
#   bash scripts/smoke_stage2.sh --device mps                    # Apple Silicon（未在 MPS 上实测）
#   bash scripts/smoke_stage2.sh --device cuda --full-params     # 未在 CUDA 上实测
#
#   --device cpu|mps|cuda   默认 cpu
#   --scale tiny|small      默认 tiny；small 用正式的 16 步块、更多关卡，未实测
#   --full-params           训练全部参数（默认冻结视觉塔和嵌入，约 13 GB；全参数按计算要 16 GB 以上）
#   --model DIR             默认 models/GameScaling-0.8B-S3，没有就按固定 revision 下载（2.2 GB）
#   --run DIR               默认 results/smoke_stage2/<device>-<scale>
#   --port N                模型服务端口，默认 8093
#   --fresh                 清空本次运行目录重来；不加则从断点续跑
#
# 前提：scripts/setup_workspace.sh 跑过一次。只用训练关，不碰 8 个留出关。
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=THUSI-Lab/GameScaling-0.8B-S3
REVISION=f40c5875a145ac9682c9bbe0894fb7aa0394bd14
DEVICE=cpu SCALE=tiny MODEL=models/GameScaling-0.8B-S3 RUN="" PORT=8093 FRESH=0 FULL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2 ;;
    --scale) SCALE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --run) RUN="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --full-params) FULL=--full-params; shift ;;
    --fresh) FRESH=1; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$DEVICE" in cpu|mps|cuda) ;; *) echo "--device cpu|mps|cuda" >&2; exit 2 ;; esac
case "$SCALE" in
  tiny)  LEVELS="5";       STEPS=100; TWINS=1; CHUNK=4;  SLICE=1; CAP=6;  VLM_STEPS=60;  EPISODES=1; VOI_EP=3; K=2; VOI_STEPS=150 ;;
  small) LEVELS="5 20 21"; STEPS=350; TWINS=3; CHUNK=16; SLICE=4; CAP=40; VLM_STEPS=300; EPISODES=3; VOI_EP=6; K=4; VOI_STEPS=300 ;;
  *) echo "--scale tiny|small" >&2; exit 2 ;;
esac
TOKENS=96                       # 一次回答的上限；训练样本每轮平均约 44
RUN="${RUN:-results/smoke_stage2/$DEVICE-$SCALE}"
PLAY_LEVEL="${LEVELS%% *}"
PY=.venv/bin/python
[ -x "$PY" ] || { echo "no .venv: run scripts/setup_workspace.sh first" >&2; exit 2; }
if [ -z "${SEMA_CHROMIUM:-}" ] && [ -x /opt/pw-browsers/chromium ]; then export SEMA_CHROMIUM=/opt/pw-browsers/chromium; fi
if [ "$DEVICE" = mps ]; then export PYTORCH_ENABLE_MPS_FALLBACK=1; fi    # 缺的 MPS 算子退回 CPU
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false

$PY - "$DEVICE" <<'PYEOF'
import sys, torch
ok = {"cpu": True, "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available()}[sys.argv[1]]
sys.exit(0 if ok else f"device {sys.argv[1]} is not available")
PYEOF
if [ ! -f "$MODEL/model.safetensors" ]; then
  echo "[smoke] downloading $REPO@$REVISION"
  HF_HUB_DISABLE_XET=1 $PY -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], ignore_patterns=['*.zip'])" "$REPO" "$REVISION" "$MODEL"
fi

if [ "$FRESH" = 1 ] && [ -e "$RUN" ]; then
  [ -f "$RUN/NOT_FOR_TRAINING" ] || { echo "$RUN is not a smoke run, not deleted" >&2; exit 2; }
  rm -rf "$RUN"
fi
$PY tools/smoke_stage2.py setup --run "$RUN" --model "$MODEL" --device "$DEVICE" --scale "$SCALE" $FULL
step() { $PY tools/smoke_step.py --run "$RUN" "$@"; }

# 1. 产数：参考回放加真实消息。随机权重的教师产不出能通过物理校验的孪生对。
step --name stage1 -- $PY tools/gen_teacher_data.py --smoke-ref-comm --levels $LEVELS --pages 1 \
  --target-steps $STEPS --target-twins $TWINS --out "$RUN/stage1"

# 2. 打包三种对照，再逐 token 核对。
step --name pack --after stage1 -- $PY tools/pack_sft.py "$RUN/stage1" --pack-chunks --allow-smoke-data --chunk-size $CHUNK --all-modes --prompt-style v3 --no-tar
step --name check --after pack -- $PY tools/train_sft.py --config "$RUN/configs/check.json" --check

# 3a. 极小随机模型：AdamW、保存断点、续训与不中断一致。
step --name tiny_model -- $PY tools/smoke_models.py tiny-vlm --base "$MODEL" --out "$RUN/tiny_model"
step --name tiny_train --after check tiny_model -- $PY tools/train_sft.py --config "$RUN/configs/tiny.json"
step --name tiny_resume --after tiny_train -- $PY tools/train_sft.py --config "$RUN/configs/tiny.json" \
  --output_dir "$RUN/tiny_resumed" --resume "$RUN/tiny/checkpoint-4"

# 3b. 真实权重：固定小批过拟合，保存后重载输出一致。
step --name batch --after check -- $PY tools/smoke_stage2.py batch --run "$RUN"
step --name overfit --after batch -- $PY tools/train_sft.py --config "$RUN/configs/overfit.json"

# 4. 离线评测，然后起服务在真实游戏里走几步。--close-think：思考段写满 token 上限也保证有动作。
step --name sft_eval --after overfit -- $PY tools/sft_eval.py "$RUN/stage1/stage1_main.jsonl" --levels "${LEVELS// /,}" --heldout 0 \
  --per-slice $SLICE --model "$RUN/overfit/final" --device "$DEVICE" --prompt-style v3 --out "$RUN/sft_eval"
# 没有 bf16 指令的 CPU 上 bf16 比 float32 慢几倍（smoke_models.bf16_autocast）；MPS 和 CUDA 照旧用 bf16。
DTYPE=bfloat16
if [ "$DEVICE" = cpu ]; then DTYPE=$($PY -c 'import sys; sys.path.insert(0, "tools"); import smoke_models as m; print("bfloat16" if m.bf16_autocast("cpu") else "float32")'); fi
SERVE="$PY tools/serve_gamescaling_mps.py --model $RUN/overfit/final --device $DEVICE --dtype $DTYPE --ccg10 --close-think --port $PORT"
HEALTH="http://127.0.0.1:$PORT/health"; URL="http://127.0.0.1:$PORT/v1"
step --name play --after overfit --serve "$SERVE" --health "$HEALTH" -- $PY tools/eval_sema.py --levels "$PLAY_LEVEL" --episodes 1 --cap $CAP \
  --vision-mode dual --history 1 --prompt-style v3 --action-space ccg10 --clock fixed --headless --base-url "$URL" --max-tokens $TOKENS --out "$RUN/play"

# 5. DAgger 一轮。教师是随机权重：只证明回退、接管、判定能跑；它的片段多半不合格，0 条样本是正常结果。它不续跑，所以每次执行先清掉上次的。
# 贪心解码：只过拟合过 4 步的模型会顶着墙重复同一动作，25 步后触发 stall_no_help，不必改触发阈值。
step --name teacher -- $PY tools/smoke_models.py teacher --out "$RUN/teacher.pt"
step --name dagger --after overfit teacher --serve "$SERVE" --health "$HEALTH" -- \
  bash -c 'rm -rf "$1"; shift; exec "$@"' _ "$RUN/dagger" $PY tools/dagger_rewind.py --round 1 --levels $LEVELS \
  --teacher-ckpt "$RUN/teacher.pt" --base-url "$URL" --max-tokens $TOKENS --temperature 0 --prompt-style v3 --pages 1 --max-vlm-steps $VLM_STEPS \
  --max-episodes $EPISODES --target-steps 100000 --out "$RUN/dagger"
step --name merge --after stage1 dagger -- $PY tools/dagger_rewind.py --round 1 --levels $LEVELS --base-jsonl "$RUN/stage1/stage1_main.jsonl" \
  --merge-shards "$RUN/stage1/stage1_twins.jsonl" "$RUN/dagger/dagger_r1.jsonl" --out "$RUN/merged"
step --name pack_merged --after merge -- $PY tools/pack_sft.py "$RUN/merged" --pack-chunks --allow-smoke-data --input-jsonl "$RUN/merged/merged_r1.jsonl" \
  --chunk-size $CHUNK --prompt-style v3 --no-tar
step --name check_merged --after pack_merged -- $PY tools/train_sft.py --config "$RUN/configs/check_merged.json" --check

# 6. Stage 2.5：真实分叉、H 对比、Critic 拟合。
step --name voi -- $PY tools/voi_offline.py --smoke-ref-comm --levels $LEVELS --episodes $VOI_EP --k $K --max-steps $VOI_STEPS --out "$RUN/voi"

$PY tools/smoke_stage2.py report --run "$RUN"
