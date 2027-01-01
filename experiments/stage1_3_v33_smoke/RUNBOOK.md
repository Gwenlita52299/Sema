# 正式 Stage 1–3 怎么跑（v3.3）

数字来自 2026-12-31 的小规模试跑（4 核云端容器、无 GPU）。写“不知道”的没有测过。命令都在仓库根目录执行。

## 开始前

1. Stage 0.5 的 strict-v3.3 教师已定，放在一个目录里（`oracle_comm`、`oracle_comm_gru` 两个子目录）。下文写作 `$TEACHERS`。**不要加 `--trial-teachers`。**
2. 环境：`bash scripts/setup_workspace.sh`。容器里已有浏览器时另设 `export SEMA_CHROMIUM=/opt/pw-browsers/chromium`。
3. GPU 机器另装 `flash-linear-attention` 和 `causal_conv1d`。没有它们 Qwen3.5 会退回很慢的实现。这两个包没有试装过。
4. 基座放在 `models/GameScaling-0.8B-S3`，下载命令见 `scripts/smoke_stage2.sh`。

## 先看结论

| 项 | 结果 |
|---|---|
| 4 核容器上产 25 万步 + 约 5,000 组孪生 | 约 16–20 小时（按下面的实测换算） |
| 数据大小 | 约 46 GB，约 160 万个文件 |
| 能不能在云端容器里产 | **不建议。** 本容器只剩 39 GB，放不下；闲置还会被回收 |
| 能不能放 git | **不能。** 仓库现在约 0.7 GB，这批数据是它的约 65 倍 |
| 建议放哪 | 直接在要训练的 GPU 机器上产，用 200 GB 以上的持久盘；备份打成 tar 放私有对象存储或私有 HF 数据集 |

## Stage 1：产数

```bash
python tools/gen_teacher_data.py --teacher-ckpt $TEACHERS --pages 4 --seed 0 \
  --target-steps 250000 --target-twins 5000 --max-twins-per-episode 16 --max-twin-share-per-level 0.15 --out results/sft/v33_stage1
# 门检用的孪生：另一个种子，不进训练
python tools/gen_teacher_data.py --teacher-ckpt $TEACHERS --pages 4 --seed 1 \
  --target-steps 5000 --target-twins 100 --max-twins-per-episode 16 --max-twin-share-per-level 0.15 --out results/sft/v33_twins_heldout
# 检查：全部行 + 重放 24 局。退出码不是 0 就不要训练
python tools/check_stage1_data.py results/sft/v33_stage1 --replay 24 --pages 4 --out results/sft/v33_stage1/check.json
```

- 中断后用同样的命令再跑一次即可，已完成的局不重做。改了参数必须换 `--out`。
- **`--max-twins-per-episode 16` 必须给。** 要在 25 万步内得到 5,000 组并留 20% 余量，每千步得有 24 组。4 个小试关实测（4,708 步）：

  | 每局上限 | 每千步几组 | 去掉 L17 后 | 换算到 25 万步 |
  |---|---|---|---|
  | 2（默认） | 6.4 | 5.7 | 约 1,600 |
  | 8 | 18.1 | 13.9 | 3,500–4,500 |
  | 12 | 22.1 | 14.2 | 3,500–5,500 |
  | 16 | 24.6 | 14.2 | 3,500–6,100 |

  **16 在这 4 关上刚好够，但一半以上来自 L17。** 其他 3 关在 8 组左右就没有更多可用的消息，再调大上限也没用。其余 20 关没有教师可测，所以不能保证 5,000 组。
- **跑到约 2 万步时先看一次**日志里的 `twins`：低于 400 组就说明到不了 5,000，程序会自动延长到最多 50 万步。这时先决定是接受更多步数，还是接受更少孪生。
- `--max-twin-share-per-level 0.15`：任何一关最多拿目标数的 15%（750 组），拿满后该关不再做孪生。同一关有几页同时在跑时，可能略微超过。至少要有 7 关能出孪生，才到得了目标。
- 机器核多就加 `--pages`。4 核上 4 页已经吃满；更多核的速度没测过。

### 实测速度

只测了 L17、L21、L27、L31，用小试教师，机器上没有别的活。

| 设置 | 播放步数 / 秒 |
|---|---|
| 1 页，不做孪生 | 8.1 |
| 2 页，不做孪生 | 12.6（两页都在忙的时段） |
| 4 页，不做孪生 | 15.9 |
| 4 页，做孪生 | 每得到 1 组多花约 5.7–8.1 秒（两次测） |

时间 = 播放步数 ÷ 15.9 + 孪生组数 × 8.1 秒（取慢的那次）。失败的局也要播放，只是不留下：小试教师留下约 50%–70% 的步数，正式教师应当高得多，下表给两种情形。

| 规模 | 留下 85% | 留下 50%（同小试） |
|---|---|---|
| 20 万步 + 4,000 组 | 13 小时 | 16 小时 |
| 25 万步 + 5,000 组 | 16 小时 | 20 小时 |
| 30 万步 + 6,000 组 | 20 小时 | 24 小时 |
| 50 万步 + 10,000 组 | 33 小时 | 40 小时 |

没测的：其余 20 关（局更长或更短）、跑十几小时后浏览器会不会变慢。

### 大小

一行样本约 58 KB：两张图共 50 KB，其余是文本、分局备份和三份打包文件。每步 2 行，每组孪生约 60 行。

| 规模 | 大小 | 图片数 |
|---|---|---|
| 20 万步 + 4,000 组 | 37 GB | 130 万 |
| 25 万步 + 5,000 组 | 46 GB | 160 万 |
| 30 万步 + 6,000 组 | 56 GB | 190 万 |
| 50 万步 + 10,000 组 | 93 GB | 320 万 |

小文件很多，搬运前先打 tar。上传对象存储或 HF 需要你的账号，这里没有试过。

## Stage 2：SFT

```bash
python tools/pack_sft.py results/sft/v33_stage1 --pack-chunks --chunk-size 16 --all-modes --prompt-style v3 --no-tar
OMP_NUM_THREADS=1 python tools/train_sft.py --config configs/sft/v33_sema.json --check         # 逐 token 核对；慢，可先加 --max_samples 2000
python tools/train_sft.py --config configs/sft/v33_sema.json --max_steps 20 --output_dir checkpoints/time_sft   # 先量时间和显存
python tools/train_sft.py --config configs/sft/v33_sema.json                                    # 正式
# 两个对照组
for m in no_comm equal_compute_no_comm; do
  python tools/train_sft.py --config configs/sft/v33_sema.json --baseline-mode $m \
    --data results/sft/v33_stage1/packed_$m.jsonl --output_dir checkpoints/sft_v33_$m
done
# 门检：消息到了以后动作变不变（ΔP ≥ 0.50）
python tools/eval_twins.py results/sft/v33_twins_heldout/stage1_twins.jsonl --model checkpoints/sft_v33/final --out results/eval/twins_v33
```

| 项 | 数值 | 依据 |
|---|---|---|
| 训练行数 | 约 80 万 | 25 万步 × 2 + 5,000 组 × 60 |
| 每行 token | 约 1,050 | 本次实测，含约 1 轮历史 |
| 每个 epoch | 约 5.4 万块，8.5–9 亿 token | M=16 |
| 优化步数 | 约 1.35 万（2 个 epoch，累积 8 块） | 同上 |
| 显存：权重、梯度、动量 | 13.65 GB | 8.53 亿参数 × 16 字节 |
| 显存：激活 | **不知道** | 没有 GPU 实测。规格写 H100 约 52 GB，也没有实测 |
| 时间 | **不知道** | 小时 = 10.8 万块 × 每块秒数 ÷ 3600；每块秒数用上面 20 步的命令量（一步 = 8 块） |

- 预热够用：学习率 1e-5，预热占总步数的 3%，正式约 400 步。试跑里 loss 冲到 1.78 是因为用了 1e-4 且不预热。建议留意前 400 步；若仍冲高，把 `warmup_ratio` 改成 0.06。
- 建议先租 80 GB 显存的卡量一次。放不下就把 `--chunk-size` 改成 8 或 4 重新打包，同时把 `grad_accum` 加倍或四倍。
- 打一个 4 轮的块，CPU 单线程约 0.06–0.2 秒。M=16 时每块约 0.3–0.8 秒，GPU 若更快就会等数据，所以配置里 `num_workers` 是 8。

## Stage 2：DAgger（两轮）

```bash
python tools/serve_gamescaling_mps.py --model checkpoints/sft_v33/final --device cuda --ccg10 --close-think --port 8088 &
python tools/dagger_rewind.py --round 1 --teacher-ckpt $TEACHERS --base-url http://127.0.0.1:8088/v1 --pages 8 --out results/sft/v33_dagger_r1
python tools/dagger_rewind.py --round 1 --base-jsonl results/sft/v33_stage1/stage1_main.jsonl \
  --merge-shards results/sft/v33_stage1/stage1_twins.jsonl results/sft/v33_dagger_r1/dagger_r1.jsonl --out results/sft/v33_merged_r1
python tools/pack_sft.py results/sft/v33_merged_r1 --pack-chunks --input-jsonl results/sft/v33_merged_r1/merged_r1.jsonl --all-modes --prompt-style v3 --no-tar
```

再用 `--data results/sft/v33_merged_r1/packed_sema.jsonl --output_dir checkpoints/sft_dagger_v3` 训练；第二轮同样做，`--round 2`。最终权重放在 `checkpoints/sft_dagger_v3/final`，Stage 3 的配置从那里读。时间不知道：取决于触发率和 GPU 上的推理速度。

## Stage 2.5：VoI

```bash
python tools/voi_offline.py --teacher-ckpt $TEACHERS --levels <训练关> --episodes 300 --k 4 --max-events 8 --out results/voi_v33
```

- 门检要至少 200 个有影响的事件、来自至少 12 关，不够会写“样本不足”。
- **它只开 1 个网页，慢。** 试跑 12 个事件用了 26 分钟（同时有别的活，每条消息只分叉 2 对）。正式规模前值得改成多页，这次没改。
- 说话时画面正相反的 REPORT 不是标签，也就不量它的 VoI。
- 它每局只取最先说的几条消息，所以 REPORT 很少被量到（12 条里 1 条）。正式测量前请决定要不要按消息种类分配。

## Stage 3：RL

```bash
python tools/train_grpo.py --config configs/rl/ctde_ccg_v3.json --iterations 1 --cap 40 --output-dir checkpoints/time_rl   # 先量
python tools/train_grpo.py --config configs/rl/ctde_ccg_v3.json
```

| 项 | 数值 | 依据 |
|---|---|---|
| 显存：权重、梯度、动量、参考模型、历史搭档 | 约 17 GB | 参数量换算 |
| 显存：激活与批量采样 | **不知道** | 没有 GPU 实测 |
| 采样量 | 每次迭代最多约 8,800 条回答，120 次约 106 万条，分叉另加最多 25% | 8 局 × 平均 551 步 × 2 人 |
| 时间 | **不知道** | 从 `metrics.jsonl` 读 `rollout_s`、`update_s`，按步数放大 |

在 4 核 CPU 上不可行（此前估计每次迭代约 60 小时）。

## Stage 4：评测矩阵

`python tools/matrix_runner.py --config <配置> --out <目录>`；配置样例见 `tools/smoke_v33.py` 的 `matrix()`。留出关只在最终评测时用 `--allow-holdout` 打开；双机制在留出关怎么测还没定，代码会拒绝。
