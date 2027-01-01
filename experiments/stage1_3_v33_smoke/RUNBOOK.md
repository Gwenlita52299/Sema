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
| **推荐做法** | **云端先产记录（不画图），记录进 git；图片以后在训练的机器上画** |
| 4 核容器产 25 万步 + 5,000 组孪生的记录 | 约 9–11 小时（连续跑 2 小时多的实测：机器空闲时 9 小时） |
| 记录大小 | 约 10 MB，约 1,300 个文件，能进 git |
| 以后画图 | 4 核约 4 小时，**不需要 GPU**；产出约 46 GB、约 160 万个文件 |
| 图片放哪 | 放不进 git，也放不进本容器（剩约 30 GB）。直接在要训练的机器上画，用 200 GB 以上的持久盘。丢了可以从记录重画，不必备份 |
| 若边产边画 | 约 16–20 小时 |

## Stage 1：产数

### 第一步，云端：只产记录

`tools/record_run.py` 是外壳：看着生成器，出错就续跑，每半小时把记录提交推送一次，每分钟记一次内存。

```bash
REC=experiments/stage1_v33_records
python tools/record_run.py --out $REC/main -- --teacher-ckpt $TEACHERS --pages 4 --seed 0 --no-extra-steps \
  --target-steps 250000 --target-twins 5000 --max-twins-per-episode 16 --max-twin-share-per-level 0.15
# 门检用的孪生：另一个种子，不进训练
python tools/record_run.py --out $REC/twins_heldout -- --teacher-ckpt $TEACHERS --pages 4 --seed 1 --no-extra-steps \
  --target-steps 5000 --target-twins 100 --max-twins-per-episode 16 --max-twin-share-per-level 0.15
# 随时核对：文件齐不齐、能不能重放（这里重放十分之一；不画图）
python tools/render_records.py $REC/main --verify --shard 1/10
```

- 在放记录的分支上跑；在 main 上它会拒绝。想停就 `kill -TERM` 外壳，它会先保存再退出。
- **机器没了**：新机器克隆同一分支，跑同一条命令。最多丢最近半小时。
- **每小时看一次**：`python tools/record_run.py --out $REC/main --status`。退出码 0 是正常，4 是要处理：连续两次没推上去、没能提交、太久没保存、或进程已经不在了。细节在 `results/record_run/<名字>/events.jsonl`。
- 连续两次推送失败，终端会打出一圈感叹号，之后每次保存都打，直到推上去为止；生成器照常产，记录留在本机。结束时仍没推上去，退出码是 4。
- **开跑前先把代码提交干净。** 记录里写着提交号和当时没提交的文件。
- 一局一个 `records/<局>.json.xz`：局种子、场景、起点偏移、装饰外观编号、每步动作、消息、标签、孪生分叉点、权重哈希，以及每步 3 字节的物理校验。

### 第二步，GPU 机器：一条命令准备好

```bash
git clone -b <放记录的分支> https://github.com/gwenlita52299/sema && cd sema
python3 scripts/gpu_setup.py --records experiments/stage1_v33_records/main --twins experiments/stage1_v33_records/twins_heldout
```

依次：查显卡、驱动、显存（≥24 GB）、磁盘（≥200 GB）→ 装锁定版本的依赖、游戏、浏览器、权重 → 先画一小份对照记录，与云端画的逐张比哈希 → 画图并核对 → 打包 → 试训 12 步，打印峰值显存、每步时间和推算的总时间。

- 每步做完就记下，重跑同一条命令从断的地方接着来。缺条件就停下说明（退出码 3）。记录与游戏对不上、或文件损坏，退出码 2。
- **不要用 `setup_workspace.sh` 准备 GPU 机器。** 它不锁版本，装到的游戏、浏览器和包可能与产记录时不同。
- 显存不够时它会提示加 `--chunk-size 8`；这时正式训练也要把 `grad_accum` 加倍。
- **没验证：** 一切与显卡有关的部分，包括驱动检查、两个加速包能不能装上、显存和时间的读数。其余在全新克隆里用 CPU、试跑数据和极小模型走通过。

下面是它里面画图那步单独跑的写法。

### 第二步的细节：画图

```bash
python tools/render_records.py $REC/main --out results/sft/v33_stage1 --pages 4
python tools/render_records.py $REC/twins_heldout --out results/sft/v33_twins_heldout --pages 4
# 检查：全部行 + 重放 24 局。退出码不是 0 就不要训练
python tools/check_stage1_data.py results/sft/v33_stage1 --replay 24 --pages 4 --out results/sft/v33_stage1/check.json
```

- 中断后同样的命令接着画。分几台画：各加 `--shard 1/4` … `--shard 4/4`，再把各台的 `episodes/`、`frames/` 拷进同一个 `--out`，加 `--join` 跑一次。
- 每步核对物理状态，第一处不符就停，退出码 2。这时换回记录里写的提交号再画。
- **所有分片用同一版浏览器。** 物理在哪都一样，像素不保证；合并时发现混用会拒绝。
- 画完的目录与直接产数的目录相同，下面各步照旧。DAgger 也有 `--record-only`，画法相同；但学生自己要看图，所以那里只省磁盘，不省时间。

实测（4 关 12 局，2,842 步，29 组孪生，7,467 行）：14,934 张图片逐字节相同，样本逐字段相同；DAgger 两段 120 行、248 张图片也相同。记录和画图在同一台机器、同一版浏览器上做，**换机器没有试过**。

### 也可以一步到位：边产边画

```bash
python tools/gen_teacher_data.py --teacher-ckpt $TEACHERS --pages 4 --seed 0 \
  --no-extra-steps --target-steps 250000 --target-twins 5000 --max-twins-per-episode 16 --max-twin-share-per-level 0.15 --out results/sft/v33_stage1
# 门检用的孪生：另一个种子，不进训练
python tools/gen_teacher_data.py --teacher-ckpt $TEACHERS --pages 4 --seed 1 \
  --no-extra-steps --target-steps 5000 --target-twins 100 --max-twins-per-episode 16 --max-twin-share-per-level 0.15 --out results/sft/v33_twins_heldout
```

两种做法都适用：

- 中断后用同样的命令再跑一次即可，已完成的局不重做。改了参数必须换 `--out`。
- **`--max-twins-per-episode 16` 必须给。** 要在 25 万步内得到 5,000 组并留 20% 余量，每千步得有 24 组。4 个小试关实测（4,708 步）：

  | 每局上限 | 每千步几组 | 去掉 L17 后 | 换算到 25 万步 |
  |---|---|---|---|
  | 2（默认） | 6.4 | 5.7 | 约 1,600 |
  | 8 | 18.1 | 13.9 | 3,500–4,500 |
  | 12 | 22.1 | 14.2 | 3,500–5,500 |
  | 16 | 24.6 | 14.2 | 3,500–6,100 |

  **16 在这 4 关上刚好够，但一半以上来自 L17。** 其他 3 关在 8 组左右就没有更多可用的消息，再调大上限也没用。其余 20 关没有教师可测，所以不能保证 5,000 组。
- **先跑到 2 万步停下来看孪生数**：第一次把 `--target-steps` 写成 20000，其余参数不变（`--target-twins 5000` 也不变，占比上限按它算）。看日志最后一行的 `twins`：不到 400 组就先报协调会话，不加步数、不凑数；够了再用 250000 跑同一条命令，会接着产。
- **`--no-extra-steps` 必须给。** 不给的话，孪生不够时程序会自动延长到最多两倍步数。
- `--max-twin-share-per-level 0.15`：任何一关最多拿目标数的 15%（750 组），拿满后该关不再做孪生。同一关有几页同时在跑时，可能略微超过。至少要有 7 关能出孪生，才到得了目标。
- 机器核多就加 `--pages`。4 核上 4 页已经吃满；更多核的速度没测过。

### 实测速度：只产记录，再画图

只测了 L17、L21、L27、L31，用小试教师，4 核，机器上没有别的活。“播放步”含失败的局和孪生的两个分支（每次分叉按 64 步算）。

| 项 | 实测 |
|---|---|
| 产记录，1 个进程 4 页 | 约 27 播放步/秒（668 秒，留下 3,480 步 + 111 组） |
| 产记录，4 个进程各 1 页 | 至少 30 播放步/秒；要分 4 个目录，不值得 |
| 画图，4 页 | 约 40 步/秒（只画留下的） |
| 记录大小 | 每千步约 23 KB，另加每组孪生约 0.7 KB；合起来每千步 30–52 KB |

产记录时间主要花在教师的安全判断上，不在画图上，所以不画图只快约一半（同一批局：5 分 32 秒对 3 分 39 秒）。换算时按每留下 1 组孪生要分叉 1.7 次（实测 189 次得 111 组）：

| 规模 | 产记录，留下 85% | 产记录，留下 54%（同小试） | 画图 | 记录大小 |
|---|---|---|---|---|
| 20 万步 + 4,000 组 | 7 小时 | 8 小时 | 3 小时 | 7 MB |
| 25 万步 + 5,000 组 | 9 小时 | 10.5 小时 | 4 小时 | 9 MB |
| 30 万步 + 6,000 组 | 10 小时 | 12.5 小时 | 5 小时 | 11 MB |
| 50 万步 + 10,000 组 | 17 小时 | 21 小时 | 8 小时 | 18 MB |

耐久试跑（同 4 关，2 小时多）的实测更直接：机器空闲的最后 56 分钟留下 25,870 步 + 576 组，即每小时 2.76 万步，25 万步约 9 小时。同时跑别的活会慢到约 1.8–2.3 万步。记录合计每千步 39 KB。

没测的：其余 20 关、连续跑十几小时。

### 实测速度：边产边画

同样的 4 关和教师。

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
| 每行 token | 约 1,070 | 本次实测，含约 1 轮历史 |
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
- 名额：每局先给当局出现过的每种消息各留 1 个（取第一条），再按时间补满。稀少的种类因此被多抽，所以 `voi_summary.json` 里除了 `per_horizon`，还有 `as_often_as_said`（按说的次数加权）和 `by_kind`（按种类，REPORT 一定有一行）。**过门按未加权的判定；两者结论不同时要在报告里写明。**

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
