#!/usr/bin/env bash
# Stage 3 / 4 链路试跑：起点权重 -> 真实游戏采样、VoI 分叉、三桶更新、保存、续训 -> 8 组对照、跨种子、率失真、统计。
# 试跑，不可用于训练或结论：权重只过拟合了几个样本，教师是随机权重。
#
#   bash scripts/smoke_stage3.sh                          # CPU，最小规模
#   bash scripts/smoke_stage3.sh --device mps             # Apple Silicon（未在 MPS 上实测）
#   bash scripts/smoke_stage3.sh --device cuda            # 未在 CUDA 上实测
#
#   --device cpu|mps|cuda   默认 cpu
#   --scale tiny|small      默认 tiny；small 每局 40 步、H*=32，未实测
#   --skip-real             不跑真实 0.8B 那段（它要约 14 GB 内存，其余各段不到 4 GB）
#   --model DIR             默认 models/GameScaling-0.8B-S3，没有就按固定 revision 下载（2.2 GB）
#   --run DIR               默认 results/smoke_stage3/<device>-<scale>
#   --fresh                 清空本次运行目录重来；不加则从断点续跑
#
# 前提：scripts/setup_workspace.sh 跑过一次（早先跑过的再跑一次，新增了 matplotlib）。只用训练关，不碰 8 个留出关。
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=THUSI-Lab/GameScaling-0.8B-S3
REVISION=f40c5875a145ac9682c9bbe0894fb7aa0394bd14
DEVICE=cpu SCALE=tiny MODEL=models/GameScaling-0.8B-S3 RUN="" FRESH=0 REAL=1
while [ $# -gt 0 ]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2 ;;
    --scale) SCALE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --run) RUN="$2"; shift 2 ;;
    --skip-real) REAL=0; shift ;;
    --fresh) FRESH=1; shift ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$DEVICE" in cpu|mps|cuda) ;; *) echo "--device cpu|mps|cuda" >&2; exit 2 ;; esac
case "$SCALE" in tiny|small) ;; *) echo "--scale tiny|small" >&2; exit 2 ;; esac
RUN="${RUN:-results/smoke_stage3/$DEVICE-$SCALE}"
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
$PY tools/smoke_stage3.py setup --run "$RUN" --model "$MODEL" --device "$DEVICE" --scale "$SCALE"
step() { $PY tools/smoke_step.py --run "$RUN" "$@"; }
# train_grpo.py 不覆盖已有的运行；没跑完的段从头来，所以各段先清掉自己的输出目录。

# 1. 起点权重：参考回放里「求助」和「沉默」各一步，过拟合到模型自己会开口。
step --name stage1 -- $PY tools/gen_teacher_data.py --smoke-ref-comm --levels 5 --pages 1 --target-steps 100 --target-twins 1 --out "$RUN/stage1"
step --name pack --after stage1 -- $PY tools/pack_sft.py "$RUN/stage1" --pack-chunks --allow-smoke-data --chunk-size 4 --all-modes --prompt-style v3 --no-tar
step --name check --after pack -- $PY tools/train_sft.py --config "$RUN/configs/check.json" --check
step --name batch --after check -- $PY tools/smoke_stage3.py batch --run "$RUN"
step --name tiny_model -- $PY tools/smoke_models.py tiny-vlm --base "$MODEL" --out "$RUN/tiny_model"
step --name sft_tiny --after batch tiny_model -- $PY tools/train_sft.py --config "$RUN/configs/sft_tiny.json"
step --name sharpen --after sft_tiny -- $PY tools/smoke_stage3.py sharpen --run "$RUN"

# 2. Stage 3，极小模型：3 次迭代，搭档依次是自己、冻结 SFT、历史检查点。再从第 1 次迭代后续训，与不中断比较。
step --name rl_tiny --after sharpen -- bash -c 'rm -rf "$1"; shift; exec "$@"' _ "$RUN/rl_tiny" \
  $PY tools/train_grpo.py --config "$RUN/configs/rl_tiny.json"
step --name rl_stopped --after sharpen -- bash -c 'rm -rf "$1"; shift; exec "$@"' _ "$RUN/rl_resumed" \
  $PY tools/train_grpo.py --config "$RUN/configs/rl_tiny.json" --output-dir "$RUN/rl_resumed" --iterations 1
step --name rl_resumed --after rl_stopped -- $PY tools/train_grpo.py --config "$RUN/configs/rl_tiny.json" --output-dir "$RUN/rl_resumed" \
  --resume-from-iter 1
# 同样的停下再续，但读回 rl_tiny 录下的轨迹和画面：排除重新加载网页带来的画面差异，应与不中断逐位相同。
step --name rl_replay_stopped --after rl_tiny -- bash -c 'rm -rf "$1"; shift; exec "$@"' _ "$RUN/rl_replay" \
  $PY tools/train_grpo.py --config "$RUN/configs/rl_replay.json" --iterations 1
step --name rl_replay --after rl_replay_stopped -- $PY tools/train_grpo.py --config "$RUN/configs/rl_replay.json" --resume-from-iter 1
for lam in 0 0.05; do
  step --name "rl_lambda_$lam" --after sharpen -- bash -c 'rm -rf "$1"; shift; exec "$@"' _ "$RUN/rl_lambda_$lam" \
    $PY tools/train_grpo.py --config "$RUN/configs/rl_lambda_$lam.json"
done
step --name sampler -- $PY tools/smoke_stage3.py sampler --run "$RUN"

# 3. Stage 3，真实 0.8B：只训最后两层语言层。
if [ "$REAL" = 1 ]; then
  step --name sft_real --after batch -- $PY tools/train_sft.py --config "$RUN/configs/sft_real.json"
  step --name rl_real --after sft_real -- bash -c 'rm -rf "$1"; shift; exec "$@"' _ "$RUN/rl_real" \
    $PY tools/train_grpo.py --config "$RUN/configs/rl_real.json"
  # 同样的回答在 bf16 和 float32 下各复算一次：分清 logprob 的差别是舍入还是代码错误。固定在 CPU 上算。
  step --name logp_real --after rl_real -- $PY tools/smoke_stage3.py logp --run "$RUN"
fi

# 4. 终局势能的两种设置，在同一批参考轨迹上（规划器的动作和消息，会走到死亡或步数上限）。
step --name voi -- $PY tools/voi_offline.py --smoke-ref-comm --levels 5 --episodes 2 --k 2 --max-steps 150 --out "$RUN/voi"

# 5. Stage 4：训练关上的 8 组对照。教师是随机权重。
step --name teacher -- $PY tools/smoke_models.py teacher --out "$RUN/teacher.pt"
step --name matrix_config --after rl_tiny rl_lambda_0 rl_lambda_0.05 teacher -- $PY tools/smoke_stage3.py matrix --run "$RUN"
step --name matrix --after matrix_config -- $PY tools/matrix_runner.py --config "$RUN/configs/matrix.json" --out "$RUN/matrix"

$PY tools/smoke_stage3.py report --run "$RUN"
