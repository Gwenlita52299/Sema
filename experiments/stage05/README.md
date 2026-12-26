# Stage 0.5：特权教师与 ΔJ_oracle

规格见 `docs/ARCHITECTURE_V3.md` §4.1、§5.1、§5.2、§7。只用 24 个训练关，留出关 `{10,13,14,18,22,25,29,32}` 从未加载。

## 目录

| 路径 | 内容 |
|---|---|
| `teachers/` | 技能（`skill`）、看见全部机关的策略（`view`）、两种无通信基线（`no_comm_gru`、`no_comm_mlp`），半精度；其中的 `oracle_*` 是模仿只有 6 轮的旧版本，只留作记录 |
| `teachers_loose/` | 两种 oracle（`oracle_comm`、`oracle_comm_gru`），用现有的消息协议训练（见“协议偏差”） |
| `solvable/` | 去掉迷雾后，θ=B 在 6 个关上能否赢 |

总表由 `tools/stage05_bench.py` 生成，写成 `oracle_delta.md`、`oracle_delta.json` 和 `episodes.json`。**没有这些文件，就表示总表还没有出、门槛还没有判定。**

## 做法

每关一条流水线：

1. `skill`：无通信 MLP 学会这一关，内核是真实的 Box2D。
2. `view`：看得见所有机关的策略，正常与反转两种状态都练。
3. 四个家族各自从自己的观测模仿 `view`（DAgger，18 轮），再用 MAPPO 练 120 万步。预算、奖励、场景比例都相同。

| 家族 | 网络 | 消息 |
|---|---|---|
| `oracle_comm` | MLP 384→240→240→16 | 有 |
| `oracle_comm_gru` | GRU 128 | 有 |
| `no_comm_gru` | GRU 128 | 无 |
| `no_comm_mlp` | 与 `oracle_comm` 相同 | 无 |

- J 是胜率。ΔJ = 较好的 oracle − 较好的无通信基线，两边各自按选模种子（1,000,000 起）逐关挑选，再用总表种子（2,000,000 起）评测。
- “切断”：同一个 oracle，但消息一条都不送达。
- 机制 I：一方开局冻结 τ∈{0,25,50} 步。机制 II：6 格迷雾，加 θ∈{A,B}。

## 复现

```bash
bash scripts/setup_workspace.sh
```

```bash
uv pip install --python .venv/bin/python uvicorn fastapi
```

缺少 `uvicorn` 和 `fastapi` 时，完整测试会一直挂起，而不是报错。

```bash
.venv/bin/python tools/stage05_pack.py --restore
```

```bash
.venv/bin/python tools/stage05_pack.py --restore --runs checkpoints/stage05_loose --packed experiments/stage05/teachers_loose
```

总表要求四个家族在同一个目录下。把 `checkpoints/stage05_r2/` 的 `no_comm_gru` 和 `no_comm_mlp` 软链接到 `checkpoints/stage05_loose/`，然后：

```bash
.venv/bin/python tools/stage05_bench.py --teachers checkpoints/stage05_loose --out experiments/stage05 --jobs 4
```

## 与规格的出入

**场景**
- θ=B 重新定义过。直接改写开关的初始状态不起作用，引擎每帧都会按关节重新计算。现在的 θ=B 是让受控的门、平台、风扇对开关的反应整局相反，并且只反转每关编号最小的两个可控组，不区分是否在发送方的迷雾里。
- 有些关的 θ=B 可能无解：第 5、8 关去掉迷雾、练 80 万步后仍是 0/24。没赢不能证明无解。
- 机制 I 只用了起步冻结，没有用绕行变体。

**训练**
- 起点、路线奖励和同步时刻来自参考通关的**位置和状态**。录下的按键从不作为输入或目标，但教师确实得到了路线信息，超出了“只留骨架”。
- 奖励不是严格的势能差（PBRS）。原势能沿着能赢的参考轨迹加起来也可能为负。
- 步数上限是 max(300, 1.5×参考长度)，有些关超过 300。
- 每关一个专用教师，不是一个通用教师；每个只练了 1 个随机种子。
- 各家族共用同一个 `skill` 和 `view`。`view` 每关在两种奖励里选胜率高的一种，在训练家族之前选定。
- 说话由监督学习教成“只说真话”，不是自己学出来的。
- 迷雾中，角色会记住自己上次看到的机关状态。
- 第 15、23、30 关原来的奖励练不会，改用更严的规则（`STRICT`），并加入强制多步动作的探索。
- 第 6、12 关的 `skill` 用较早版本的奖励练成。没练会的 `skill` 会接着练，所以各关的累计预算不同。

**看过中间结果之后才改的**
- 新增 `oracle_comm_gru` 家族，使两边都有带记忆的网络。
- 引入 `view` 和模仿阶段，以及第二种反转奖励。
- 模仿从 6 轮加到 18 轮；第 3、6、7、12、26 关的 `no_comm_gru` 保留 6 轮的版本。
- 每个家族的强化学习预算从 160 万步降到 120 万步。
- 无通信基线在总表种子上的成绩，在 oracle 训练之前就看过了，没有据此改动任何选择。

## 协议偏差

规格要求 `READY`、`RELEASE`、`ACK` 带上一个未完成请求的编号 `#n`。现在的内核和标注允许没有请求也发送。抽查的教师里，这类消息在机制 I 占 100%，在机制 II 占 26–48%。`teachers_loose/` 就是在这个更宽松的协议下练的，所以得到的 ΔJ 大致偏乐观，不能当作符合规格的数值。
