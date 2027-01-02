# SEMA v3.1 顶会级全栈重构终定稿（`CCG-10` 最小动作改造 + 原生特权教师产数 + 快照回退 DAgger + 多步因果 VoI）

> **版本定位（v3.1 Final）**：在 v3 初稿基础上，完整融合 **GPT Astra 评审的五项科学补强** 与 **「锁死 Stage 0 快照内核 $\to$ 极简人工骨架 DAG $\to$ 原生 `CCG-10` 特权教师批产 20–30 万步与反事实双胞胎分支 $\to$ 快照回退教师接管闭环 DAgger」** 数据引擎方案。所有物理参数、帧号偏移与分词前缀树均经仓库源码、真实轨迹与 `GameScaling-0.8B-S3` 分词器实测核验。

---

## 第一部分：双重法医级审视——引擎源码实证根因与旧方案硬伤

### 1.1 深入 `min.js` 引擎、真实轨迹与分词器挖出的 6 个底层物理/系统 Bug

直接反查 [fireboy-and-watergirl-forest-temple.min.js](file:///Users/gwenlita/Documents/ai_product/Sema/third_party/GameScaling/evaluation/bench_eval/gameworld/games/gameworld-games/benchmark/12_fireboy-and-watergirl/fireboy-and-watergirl-forest-temple.min.js)、[fixed_clock.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/fixed_clock.js)、[mechanisms.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/mechanisms.js) 与 RL-A 轨迹后，确认以下 **6 个此前被忽视的硬核根因**：

| 底层根因 | 代码库 / 轨迹实证证据 | 造成的连锁故障 |
|---|---|---|
| **① `this.prohibitJump` 跨步锁死（连续池必死真凶）** | `min.js` `Character.prototype.update`：起跳当帧置 `this.prohibitJump = true`，**必须经历至少 1 帧 `!cursors.up.isDown` 才解锁**；而 [eval_sema.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/eval_sema.py#L418) `held = slot` 将末槽 `W` 跨步保持，SFT 高频动作含全槽 `W A / W D`（1,151 条） | 只要前一次跳跃第 6 槽仍含 `W`，落地紧接第二池再次采样全槽 `W D`（如 L6 连续池），**`W` 从未松开，引擎直接吞掉起跳指令，角色笔直走入死池** |
| **② `startLevel()` 2000ms 冻结与 `fixed_clock.js` 竞态（前缀回放 `0/7` 真凶）** | `min.js` `startLevel()` 置 `levelStarted = true` 后锁死 `box2d.paused = true`，经 `1600ms + 400ms = 120 帧` 定时器才解冻物理；[fixed_clock.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/fixed_clock.js#L85-L90) 自由运行且仅对齐 60 帧，超时后无法回退 | ① 每局前 6–7 步（[audit.md](file:///Users/gwenlita/Documents/ai_product/Sema/results/audit/step2c_vs_step2d_5ep_3t/audit.md) 全场 `first move = 7`）物理根本没动，浪费推理且污染开局分布；② 机器负载波动导致物理真解冻帧相位漂移，[summary.json](file:///Users/gwenlita/Documents/ai_product/Sema/results/rl/rla_step2d/host_handover/summary.json) 前缀回放 **0/7 失败、漂移达 628 px** |
| **③ `door.currentFrac` 图集帧号偏移（势能偏置 Bug）** | 实查 [L03_02.trace.json](file:///Users/gwenlita/Documents/ai_product/Sema/results/rl/rla_step2d/eval_0040_t1_n5/L03_02.trace.json) `t=137..143`：[mechanisms.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/mechanisms.js#L74) 导出的 `door1.frac` 为 **`3.4 → 23.8`**，而 `door2.frac` 为 **`25.0 → 45.8`** | `currentFrac` 存的是纹理图集（Atlas）全局帧下标而非 `[0, 21]` 相对开度！不按各自 `_outputFrames[0]` 归一化会给水门注入虚假初始偏置 |
| **④ 双门 `isUp` 后 8 步（1600ms）僵尸过场动画（误判超时 Bug）** | `min.js` `checkEndGame()`：双门真正开满仅需 **4.2 步（0.84s）**，一旦 `door1.isUp && door2.isUp` 立即锁死 `this.ended = true; box2d.paused = true` 并播 1600ms（8 步）爬楼梯动画；见 `L03_02.trace.json` `t=143..150` | ① 每赢一局多跑 8 步按键完全失效的僵尸 VLM 推理，污染 SFT/RL 梯度；② [decision_0040.md](file:///Users/gwenlita/Documents/ai_product/Sema/results/rl/rla_step2d/decision_0040.md#L68) `L3 g04` 在 `t=295` 已双人进门判胜，却因未播完 8 步过场动画在 `t=300` 被冤判为超时失败！ |
| **⑤ 腾空态 `go:?` 失明 + 提前 3.5 格标 `jump` + 空动作双空格失配** | [L06_00.trace.json](file:///Users/gwenlita/Documents/ai_product/Sema/results/rl/rla_step2d/eval_0040_t1_n5/L06_00.trace.json) 越池空中输出 `go:?`（全集 1,996 条）；`JUMP_LEAD_PX = 112px` 提前 2 步贴 `jump`；[synth_demos.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/synth_demos.py#L42) 拼出 27-token 双空格空动作（偏离官方 22-token `NOOP_ACTION_TEXT`） | 事后在单人双控人类轨迹上硬贴规则 CoT 造成 **>55% 脑手分裂**，且浅层规则/投影无法覆盖窄岛控速与箱子单侧推压 |
| **⑥ RL-A `6.67×` 发言梯度放大器 + 原版确定性关的“盲同步”混杂** | [decision_0040.md](file:///Users/gwenlita/Documents/ai_product/Sema/results/rl/rla_step2d/decision_0040.md#L50) `kl_think / kl_action = 57×`，假 `DONE` 达 `93.1%`；[report.md](file:///Users/gwenlita/Documents/ai_product/Sema/results/counterfactual/step2d_L05_wg_t27_31/report.md) $\Delta P \approx 0\%$ | ① `has_msg` 权重 `1.0 vs 0.15` 配合超时拿里程碑正优势，直接训成刷屏器；② 确定性关卡无私有隐变量时，强 `No-Comm` 可靠“背路线 + 盲数帧松按钮”偷走收益，必须先建立 $\Delta J_{\mathrm{oracle}} > 0$ 的真决策冲突基准 |

### 1.2 对旧版 [sema_technical_redesign.md](file:///Users/gwenlita/.gemini/antigravity/brain/838123be-ffd9-437b-aa6e-fbe52f620c02/sema_technical_redesign.md) 关键偏差的终审修正

1. **拒绝分层宏动作（Track A）与虚构 `SHORT_JUMP` 词表（Track B）**：分层 DSL 抹杀了 SEMA 在**实时帧 $\to$ 键鼠具身 VLA（GameScaling）上端到端学通信**的唯一学术空白；而引擎起跳是单帧定值赋值 $v_y = 15.5$，根本不存在可变高度 `SHORT_JUMP`。采用第二部分的 **`CCG-10` 原生规范块语法**，零词表改动保留 1600h 预训练先验。
2. **拒绝“人工轨迹投影”与“纯浅层 2 步 MPC”，升级为「极简人工骨架 DAG + 原生 `CCG-10` 轻量特权 RL 教师」**：单次跳跃滞空达 **4 步（800ms）**、满速起跳助跑加速需 **1.5–2 步（300ms）**，2 步（400ms）浅层前瞻搜索在需要“先退半步助跑再跨 5 格大池”或“跳上箱顶绕到右侧向左推”时会陷入局部极小；必须在高速无渲染内核上训练带长程价值函数的原生 `CCG-10` 特权教师。
3. **升级为同构双尺度双帧视觉、增广马尔可夫 Critic 与多步配对反事实 $\widehat{\mathrm{VoI}}_H$**：修复视野外运动盲区、`TaskQueue` 腾空延迟响应盲区与纯物理势能惩罚利他救人的反激励问题。

---

## 第二部分：结合森林冰火人物理特点最小改动 GameScaling 动作（`CCG-10`）

> [!IMPORTANT]
> **零侵入兼容保证**：不改模型架构、不新增特殊 token、不改 System Prompt `Output Format` 段、100% 兼容 `gamescaling.action.parse_action`。输出的每一条动作都是字节级原生的 GameScaling 六槽字符串 `<|action_start|>0 0 0 ; s1 ; s2 ; s3 ; s4 ; s5 ; s6<|action_end|>`。

### 2.1 由引擎物理导出的 10 个正交规范动作块（`CCG-10`）

基于引擎六项物理事实——① `A D` 同按短路为 `A` 且 `S` 无效；② 起跳为单帧定值脉冲 $v_y = 15.5$ 且 `W` 不松开会锁死 `prohibitJump`；③ 满速步进 `54.4 px / 200ms`，需 `+100ms` 半步起跳将起跳空间量化误差减半至 `27.2 px`；④ 松开 `A/D` 立即触发 `-7 * vx` 强阻尼刹停；⑤ 双门开满需连续静止 **4.2 步（0.84s）**、踩瞬时按钮需 **20–40 步**；⑥ 推箱保力需 `s6 = A/D` 跨步不断键——将 380 种嘈杂串收敛为 **10 个物理完备基**（实测覆盖 [msg.jsonl](file:///Users/gwenlita/Documents/ai_product/Sema/results/sft/step2d_synth/msg.jsonl) **`99.01%`** 真实意图）：

| 索引与代号 | 100% 原生 GameScaling 字符串（字节级精确格式） | 森林冰火人物理语义 | 关键物理保证 |
|---|---|---|---|
| **`0` `IDLE`** | `<\|action_start\|>0 0 0 ; ; ; ; ; ; <\|action_end\|>` | 急停 / 站门 / 持续踩按钮 / 乘升降台 / 风柱悬停 | 与官方 `NOOP_ACTION_TEXT` 完全一致（22 tok）；单次采样管满 200ms |
| **`1` `RUN_L`** | `<\|action_start\|>0 0 0 ; A ; A ; A ; A ; A ; A<\|action_end\|>` | 全速左跑 / 持续左推箱（满速位移 `~54 px`） | `s6 = A` 跨步不断键，保持峰值推力 `runForce = 50` |
| **`2` `RUN_R`** | `<\|action_start\|>0 0 0 ; D ; D ; D ; D ; D ; D<\|action_end\|>` | 全速右跑 / 持续右推箱（满速位移 `~54 px`） | 与 `1` 严格左右镜像对偶 |
| **`3` `STEP_L`** | `<\|action_start\|>0 0 0 ; A ; A ; A ; ; ; <\|action_end\|>` | 左半步微调 / 空中左刹落岛（推进 `~22 px` 后 `-7*vx` 制动） | 精确停准 32px 按钮中心、L6 双池间 2 格窄岛与池沿助跑位 |
| **`4` `STEP_R`** | `<\|action_start\|>0 0 0 ; D ; D ; D ; ; ; <\|action_end\|>` | 右半步微调 / 空中右刹落岛（推进 `~22 px` 后 `-7*vx` 制动） | 与 `3` 严格左右镜像对偶 |
| **`5` `JUMP_UP`** | `<\|action_start\|>0 0 0 ; W ; W ; ; ; ; <\|action_end\|>` | 原地垂直满高跳（满 $v_y = 15.5$，爬 3.5 格高台） | **`s3..s6` 强制松开 `W`，100% 自动复位 `prohibitJump`** |
| **`6` `JUMP_L`** | `<\|action_start\|>0 0 0 ; W A ; W A ; A ; A ; A ; A<\|action_end\|>` | `0ms` 立即左跳 + 全程空中左携行（跨 5–6 格液池） | **第 0 帧即起跳（零坠崖）**；`s3..s6` 松 `W` 解锁连跳，`s6 = A` 保水平惯性 |
| **`7` `JUMP_R`** | `<\|action_start\|>0 0 0 ; W D ; W D ; D ; D ; D ; D<\|action_end\|>` | `0ms` 立即右跳 + 全程空中右携行（跨 5–6 格液池） | 与 `6` 严格左右镜像对偶 |
| **`8` `STRIDE_JUMP_L`** | `<\|action_start\|>0 0 0 ; A ; A ; A ; W A ; W A ; A<\|action_end\|>` | 左助跑半步（`~27 px`）+ `+100ms` 踩沿起跳 | 消除 200ms 步长起跳相位盲区；**`s6 = A` 依然强制松 `W` 防连跳锁死** |
| **`9` `STRIDE_JUMP_R`** | `<\|action_start\|>0 0 0 ; D ; D ; D ; W D ; W D ; D<\|action_end\|>` | 右助跑半步（`~27 px`）+ `+100ms` 踩沿起跳 | 与 `8` 严格左右镜像对偶 |

### 2.2 Qwen3.5-VL 分词器实测验证的 **2-分支前缀树（2-Branch Token Trie）与跳步解码**

在 `GameScaling-0.8B-S3` 真实分词器上，上述 10 条字符串拥有完全相同的 12-token 确定性前缀 `<|action_start|>0 0 0 ;`，整棵语法树**仅有 1–2 个分支决策位**：
- **第 1 分支位（`pos 12`，4 选 1：`{' ;', ' W', ' A', ' D'}`）**：
  - 选 `' ;'`（token `2502`）$\implies$ **1 步唯一锁定 `0: IDLE`**（后续 10 个 token `n_allowed == 1`，零采样直接拼入）；
  - 选 `' W'`（token `457`）$\implies$ 进入紧邻 **第 2a 分支位（`pos 13`，3 选 1：`{' ;', ' A', ' D'}`）**，唯一锁定 `5: JUMP_UP` / `6: JUMP_L` / `7: JUMP_R`；
  - 选 `' A'` 或 `' D'` $\implies$ 直接跳过 5 个确定性中段 token `' ; A ; A ;'`，进入 **第 2b/2c 分支位（`pos 18`，3 选 1：`{' A'/' D', ' ;', ' W'}`）**，唯一锁定 `RUN` / `STEP` / `STRIDE_JUMP`。
- **算法与系统三重收益**：
  1. **Jump-Ahead 跳步解码**：所有 `n_allowed == 1` 的 21–29 个格式 token 直接整块写入 KV Cache，31 步自回归解码压缩为 **1–2 次采样**（零 Python `regex` 开销，动作段提速 **`8×`**）；
  2. **闭式动作分布**：VLM 对全部 10 个动作块的概率 $\Pi_\theta^{\text{act}}(c \mid h_t) = P_\theta(t_{12}) P_\theta(t_{\text{b2}} \mid t_{12})$ 精确解析可算，与离散 `CCG-10` 特权教师实现 **1:1 零损蒸馏（KL / Cross-Entropy）**；
  3. **左右翻转群严格封闭**：`mirror_action` 在 `{0..9}` 上为精确置换 `(0)(5)(1 2)(3 4)(6 7)(8 9)`。

---

## 第三部分：端到端架构总览与 Stage 0 确定性物理/快照内核

```mermaid
flowchart TD
    S0["Stage 0: 确定性物理内核 (解冻对齐 + 终局截断 + 门归一化 + snapshot.js + V8 40k steps/s 无渲染批步进 + 机关语义验证器)"]
    S0 -->|"验收: 前缀回放 vs 快照恢复 0.0px 零误差; 吞吐 >= 30k steps/s"| S05["Stage 0.5: 极简骨架 DAG + 原生 CCG-10 特权教师 + ΔJ_oracle 通信收益上限审计"]
    S05 -->|"验收: 24 训练关 >= 90% 通关; 明确各机制 ΔJ_oracle > 0 冲突场景"| S1["Stage 1: 开启同构双帧双尺度渲染 -> 批产 20~30 万步主轨迹 + 5k~10k 同快照反事实双胞胎分支"]
    S1 --> S2["Stage 2: 轨迹打包 SFT 初训 + 2 轮 snapshot 回退 10~15 步教师接管闭环 DAgger (3~5 万步纠偏)"]
    S2 -->|"门检: 单人关 >= 85%, 反事实 ΔP >= +50%, 离线校准增广 Critic V_φ 与最优窗口 H*"| S3["Stage 3: CTDE-CCG MARL (增广 Critic + DAG-PBRS + 多步 CRN 配对 VoI_H* + 三桶自适应 KL + Other-Play)"]
    S3 --> S4["Stage 4: 率失真 Pareto 前沿 + 等算力/假消息/跨种子/8 留出关 Oral 实验矩阵"]
```

### 3.1 Stage 0 五项硬核底座改造（全部通过后才允许产数）

1. **绝对虚拟时间、物理积分、输入相位与随机状态四重对齐**：
   - 升级 [fixed_clock.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/fixed_clock.js)：将 episode 起点 `t = 0` 严格锚定在 `startLevel()` 内部 `1600ms + 400ms` 定时器触发后 **`levelStarted === true && box2d.paused === false` 的首个可动物理帧**，到达该帧立刻自动置 `manual = true` 冻结时钟（彻底消除 `lag_before_align` 跨机竞态与开局 7 步无效空转）；
   - 每决策步固定推进 `6 槽 × 2 帧 = 12 帧`（严格 `1/60 s` 定步长 Box2D 积分），输入按键集 `held_keys` 与 [seed_random.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/seed_random.js) 的 PRNG 内部整数种子状态全程显式纳管。
2. **亚毫秒级完整快照 `recorder/snapshot.js` + 确定性前缀回放金标准校验**：
   - 完整序列化/恢复：① `box2d.world.m_bodyList` 全刚体 `(pos, angle, linVel, angVel, awake)`；② 双角色内部标志 `(prohibitJump, currentRunForce, isOnIce, isOnLiquid, dying, dead, facing)` 及脚底接触表；③ 全部机关 `(state, signal, running)` 与关节状态；④ 双门 `(isOpen, isUp, currentFrac, animFrame)`；⑤ 虚拟时钟 `vt / frames`、待触发虚拟定时器队列 `timers`、PRNG 状态与当前 `held_keys`。
   - **金标准参照测试**：在 24 关随机抽取 200 条轨迹前缀 $0 \to t$，对比「从 $0$ 确定性前缀回放至 $T$」与「`restoreState(snap_t)` 后执行相同动作后缀 $t \to T$」，要求全帧角色/刚体坐标差 **$= 0.000\text{ px}$**、机关事件与结局 **100% 一致**。
3. **终局动画与有效控制步数解耦（砍掉 8 步僵尸过场与冤假超时）**：
   - 在环境循环中直接检测引擎真判胜条件 `levelState.ended && door1.isUp && door2.isUp`（以及任一角色 `dying === true` 的真死亡帧）：**一旦触发，当步立即终止智能体控制循环并记为最终 `success / death`**（如需触发原生结算回调，由 JS 在后台无推理快进 `step(100)`），确保训练与评测的**每一步 100% 都是有效物理控制步**。
4. **门开度 `currentFrac` 相对动画进度归一化**：
   - 修复 [mechanisms.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/mechanisms.js#L74)，读取每扇门自身的动画帧序列 `_outputFrames`，导出严格归一化的相对进度：
     $$\text{door\_prog}_k(s_t) = \operatorname{clamp}_{[0,1]}\!\left(\frac{\text{currentFrac}_k - \text{outputFrames}_k[0]}{\text{len}(\text{outputFrames}_k) - 1}\right) \in [0, 1]$$
     彻底消除 `door1 (3..24)` 与 `door2 (25..46)` 的图集偏移。
5. **页内 V8 极速无渲染批步进（`40,000+ env steps/s`，支撑 Stage 0.5 秒级训教师）**：
   - 物理步进时跳过 Phaser/PIXI WebGL 渲染（仅调 `game.updateLogic()`，单步 12 帧仅耗时 `~0.4 ms`）；
   - 提供 `window.__semaBatchRollout(mlpWeightsBlob, episodesCfg)` 接口：在训轻量特权教师时，将 ~150K 参数的 `Float32Array` 权重一次性下发到 16 个无头浏览器页内本地完成整局 300 步物理闭环，**彻底绕开 Python$\leftrightarrow$Playwright 逐步 RPC 延迟**，单机吞吐直达 **`35,000–50,000 steps/s`**！
6. **四阶机关语义验证器 `tools/mech_validator.py`（严守评测公平性红线）**：
   - 基于真实物理轨迹核验每条消息的四项因果事实：① **目标存在与受阻真值**（`@c,r` $\pm 1$ 粗格邻域内确有该 `(color, type)` 机关，且发送方确受其阻挡或已在升降台就位）；② **执行角色归因**（接收方进入触发器有效半径致信号翻转）；③ **机关物理变位**（对应 `group` 真实激活或箱体到位）；④ **实际穿越验证**（`RELEASE #n` 发出前请求方碰撞中心确已越过受控门/升降区）。机关是否已起作用按**有效状态**判断：触发器状态与该组是否被 $\theta = B$ 反转取异或，等于受控体的真实状态（`mech_validator._group_state`，过滤、`READY` / `HOLD`、孪生、DAgger、VoI 共用一份）。$\theta$ 只用于筛标签，不写进文字输入或 CoT。VoI、CTDE、DAgger 与产数的里程碑、寻路、势能和评论家的机关位也用有效状态（`door_state.py`）：反转组的里程碑从开局就算完成，关门不得让势能上升；评论家权重带版本标记 `critic_ccg.STATE_VERSION`，旧权重拒绝加载。例外：第 9、21 关的反转组是横向风扇，寻路判断不了哪种状态挡路，机制 II 下关于它的 `NEED` / `HOLD` 一律不作标签（`unjudged_fan`）。
   - **公平性红线**：该验证器**仅用于离线数据质检、RL 训练期 `c_false` 真实性奖惩与评测期 Grounding 指标统计**；**绝不在测试期放进采样 Token Mask**（采样期 `SemaGrammar` 仅约束通用网格边界 $c\in[0,9], r\in[0,7]$ 与当前队列活动编号 `#n`，杜绝泄露关卡机关字典）。

---

## 第四部分：真决策冲突场景构造（$\Delta J_{\mathrm{oracle}}$ 审计）与同构双帧双尺度视觉

### 4.1 构造真正具有决策冲突的配对场景与通信潜在收益 $\Delta J_{\mathrm{oracle}}$

为彻底消除“单向锁存关背地图即可无通信通关”与“确定性起步靠盲数帧松按钮即可假同步”的科学漏洞，按四项公理——**(1) 接收者可见历史完全相同；(2) 发送者掌握不同私有状态 $\theta \in \{\theta_1, \theta_2\}$；(3) 两种状态要求接收者采取互斥/不同动作 $a^*(\theta_1) \neq a^*(\theta_2)$；(4) 空等或公共视觉反馈无法低代价同时兼顾**——（这四条是**结构假设**：第 3 条按关卡结构标签给出，第 4 条就是 $\Delta J$ 本身，`stage05_audit.py` 不是实测，不得用作选关依据）在不改原版地图的前提下通过运行时钩子建立两级基准：

1. **机制 I（Partner-Occluded + 远端信号遮罩 + 私有相位延迟与活跃时间预算，主攻时序同步冲突）**：
   - **2026-12-31（UTC）起机制 I 只作描述**：用户决定停掉它的关数门槛和正式判定。代码、场景、训练里的机制 I 局和已有数据都保留，正式报告照列它的数字，但不进任何通过条件。
   - 隐藏队友精灵，并开启 **`mask_remote_partner_signals = True`**（保持 `phase_theta = "A"` 不反转）：在 `observeV2`（JS）与 `build_actor_obs`（Python）中逐位一致地屏蔽距自身超过雾半径 $R_{\text{fog}} = 6\text{ 格}\ (192\text{ px})$ 的**远端队友出口门状态（`obs[17..19]`）、远端动态机关状态（`obs[218..357]`）与远端 DAG 机关更新**，彻底封堵帮手“偷看队友门开度/远端机关变化”推断延迟的公理 1 全局侧信道；
   - 在含瞬时按钮 `pusher` 或配重滑轮 `pulley` 的关卡上，开局对被遮挡方采样仅自身可见的**私有起步冻结延迟**（`MECH1_DELAY_CHOICES = (0, 40, 80)`，配对评测默认 $\tau_{\text{priv}} \in \{0, 80\}$ 步；支持可选支线绕行变体），回合硬上限维持**固定 $H_L$**（`obs[11]` 永远使用固定 $H_L$，零泄露 $\tau_{\text{priv}}$）；
   - **活跃时间预算（Active-Time Budget）与双重透明报告**：固定 $H_L \ge T_0 + \tau_{\max}$ 下若仅以二值终局胜率评测，无通信保守混同策略“永远空等 $\tau_{\max}$ 步”必然同时在 $\tau = 0$ 与 $\tau = \tau_{\max}$ 通关（混同不可能定理）。因此事前在独立设计种子（`DESIGN_SEED0 = 3_000_000`）上由无干扰 `view` 通关步数冻结 $T_{\text{nom}}(L) = \lceil P_{90}(T_{\text{win}}) \rceil$ 与**活跃协作预算** $B_L = \min(H_L - 80,\, T_{\text{nom}}(L) + 25)$（$\delta = 25 < \tau_{\max}/2$，24 关同一公式，64 局标定；`view` 胜率不足一半时用参考步数回退并标明来源）。旧实现另有“不超过 $T_{\text{ref}} + 25$”的上限和规格未写的下限 $\max(T_{\text{nom}}+10,\, H_L-80)$，2026-12-28 经用户批准一并去掉：这是看过先导结果之后的修改，正式测试种子当时未打开。若 $B_L < P_{90}$，该关标为**时限不足**，照样按同一规则选关并计入门槛，同时列出固定 $H_L$ 的 $\Delta J$。评测实行**双重透明报告**：
     - 主指标 $J_{\text{mech1}} = \mathbb{I}[\text{win} \land (T - \tau_{\text{priv}}) \le B_L]$（活跃预算内通关率）：$\tau = 0$ 时死等 80 步必超 $B_L$ 失败，$\tau = 80$ 时提前松按钮必把队友锁死，迫使双方依赖 `HOLD / READY / RELEASE` 闭环同步；
     - **远程 `HOLD`（2026-12-28 用户批准）**：起步冻结的一方看不见远处的按钮，却正需要请队友先按住，这是机制 I 要考的事；内核的 `HOLD` 条款一直允许它不受距离限制，而产数的过滤器原来要求发送者在 192 px 内，两者冲突，教师说的 3193 条 `HOLD` 只有 1 条能进样本。现在机制 I（含 `both`）里，只要该组有瞬时按钮或该关有滑轮、机关真实存在、且当前没有被使用，任何距离的 `HOLD` 都可以作标签；`NEED`、无干扰和机制 II 的 `HOLD` 仍要求 192 px 内，其余校验不变。“当前没有被使用”按真实状态判：有组号的看该组状态为 0；滑轮没有组号和状态，两个平台离原位都不到 48 px（与里程碑 `pulley_used` 同一尺度）才算未使用。这个状态发送者未必看得见，所以只用来决定哪条消息作标签，不写进学生的文字输入、CoT 或消息附言。规则只有一份：`mech_validator.request_sites`，产数、DAgger、VoI、CTDE 和校验器都调用它。
     - 同步附报原始固定 $H_L$ 通关率、平均多余等待步数 $\mathbb{E}[(T - \tau_{\text{priv}}) - T_{\text{nom}}]$ 与连续速度分 $J_{\text{speed}}$。
   - **纯 Sidecar 静态结构分类**（`is_mech1_temporal_conflict`，零留出关接触）：20 个协作训练关自然分为 **16 个时序冲突关**（含瞬时 `pusher` 或配重 `pulley`）与 **4 个纯锁存关**（L9, L16, L17, L28，仅含永久 `lever`，无按住等待冲突）。
2. **机制 II（Render-Layer Fog-of-War + 单组最大雾外分离反转 $\theta \in \{A, B\}$，主攻空间信息聚合冲突）**：
   - 在 `capture3()` 渲染层及教师观测中遮罩距自身 $R = 6$ 格（`192 px`）外的远端动态机关精灵与状态；
   - **单组雾外反转选择（`sidecar_flip_group`，零留出关接触；L15、L17、L21、L27、L31 由下条的名单指定）**：避免旧版盲取 `groups[:2]` 捆绑反转引发的雾内相关泄露与耦合死锁，仅筛选满足 $\min_{u \in \text{trig}(g),\, v \in \text{recv}(g)} \|u - v\|_2 > R_{\text{fog}}\ (192\text{ px})$ 的可控机关组，按静态几何优先级 `(spawn_safe, recv_outside_spawn_fog, has_lever, multi_pusher, min_dist, -g)` 选出 **1 个**主对比组 $g^*$ 施加整局受控体极性反转 $\theta \in \{A, B\}$：
     1. `spawn_safe`：严格排除位于出生下落井正下方的初始关闭风柱（$|x_{\text{wind}} - x_{\text{spawn}}| \le 128\text{ px}$ 且 $0 < y_{\text{wind}} - y_{\text{spawn}} \le 320\text{ px}$，防止反转后永久封死出生出口，如 L21 `g=1`）；
     2. `recv_outside_spawn_fog`：优先选择全部受控体距双方出生点均 $> 192\text{ px}$ 的组，避免 $t=0$ 出生即暴露 $\theta$；
     3. `has_lever`（永久拉杆优先于瞬时按钮）、`multi_pusher`（纯按钮关中双按钮对称组优先于不可逆单按钮滚球陷阱，如 L19 `g=5` 优于 `g=2`）、最大分离距离 `min_dist`（平局取小编号）。若扩展至多组反转，各雾外组 $\theta_k \in \{A, B\}$ 须独立采样而非捆绑翻转。
   - 在 $R = 6$ 格（`192 px`）下，20 个协作训练关中 **19 关拥有干净的单组雾外反转 $g^*$**；**L5** 三个拉杆距离均为 `181–189 px`（全在雾内），如实标记为「机制 II 结构无雾外组」，仅参与机制 I 评测。
   - **反转组名单（2026-12-31，用户批准；`configs/mech2_groups.json`，`mech2-groups-v1`）**：L15/2、L17/1、L21/3、L27/0、L31/3。L15、L21、L31 与 Sidecar 选出的组相同，写下来是为了固定；L17、L27 换成了同一排序里下一个合格的雾外组。名单外的关仍用 Sidecar 选出的组。因此“零按关硬编码”的旧说法不再成立：这是一份**按关写定、有版本号的数据文件**，选组只看过 `view` 和不通信家族的对局，没有看通信成绩。
   - **隐藏规则 `decider-is-blind-v1`（2026-12-31，用户批准）**：雾只挡远处，操作者走近门就能自己看到 $\theta$，再折返即可，不必通信。新规则：反转组的**操作者**整局看不到这组门的位置和状态，不论远近；他仍看得见自己的按钮或拉杆。另一人照常看得见。$\theta=A/B$ 同样处理。没有单一操作者的组不隐藏，并在选关时落选。教师观测、记忆、路标进度、消息合法性、学生画面和校验器用同一份隐藏名单（场景字段 `hiding_rule`、`hidden`）。
     - *操作者名单是实测的，不是从地图推出来的*：由 `view` 赢下的对局统计，至少 5 次操作且一人占 80% 以上才算单一操作者。试过两条由地图推导的规则，都不达标；不少组的操作者是习惯，不是地图定的。换了 `view`，名单要重新统计并升版本。
     - *被瞒的人不能说自己看不见的事*：对被瞒组不许 `REPORT`、`NEED`，也不许发需要看得见门才合法的 `HOLD`。
     - *学生画面*：被瞒的机关整局不画，学生可能撞上看不见的平台，画面里没有解释。
     - *机制 I 场景*（仅描述与训练用）按同一规则：单一操作者的组，另一人全看不到；两人都操作的组，两人都看不到门。
   - **留出关尚未决定**：8 个留出关从未打开，没有操作者名单，学生在留出关上怎么测还没定。代码对留出关套用隐藏规则会直接报错；只有明确写 `hiding="plain-fog"` 才能按现行迷雾开局，场景里会带这个标记，不会默默套用。
3. **前置科学标尺：通信潜在收益 $\Delta J_{\mathrm{oracle}}$、分层透明报告与归一化捕获率 $\mathrm{CCR}$**：
   - 在训任何 VLM 之前，先在 Stage 0.5 用严格公平对照（MLP vs MLP、GRU vs GRU，相同网络容量、相同步数预算、相同纯状态奖励、相同配对种子与选模规则）的四家族特权教师跑出每个关卡与机制下的**通信理论收益空间**：
     $$\Delta J_{\mathrm{oracle}}(L) = J_{\mathrm{oracle\ comm}}(L) - J_{\mathrm{strong\ no\ comm}}(L)$$
     其中 $J_{\mathrm{strong\ no\ comm}}$ 是两个无通信家族（带完整历史记忆的 GRU、MLP）中较强的一个；它只说明**本训练预算下**的强度，不证明无通信的理论上限，同时以零投递反事实 `cut = True` 验证因果通信依赖。
   - **真冲突关与 $\Delta J$ 验收（2026-12-31 UTC 修订，用户批准；只判机制 II）**：
     - *选关 `conflict-set-v2`*：从 19 个雾外分离训练关中选。须同时满足：(a) `view` 在 $\theta=A$、$\theta=B$ 上胜率各 $\ge 90\%$；(b) 较强的不通信家族两分支合计 $\le 70\%$；(c) 反转组有单一操作者；(d) 没有发现“换人漏洞”，即看得见门的人自己去拨也能赢（`configs/mech2_swap_search.json`；“没发现”只指在写定的搜索上限内）；(e) **决定前来得及报**：在 $\ge 90\%$ 的可比对局对里，至少有一局，报告（送达 1 步）在操作者做出只属于其中一局的操作之前被听到。(e) 用 `view` 的对局重放来量；可比局对少于 29 对时不下结论，该关不入选。名单由规则推出，代码里没有手写排除。规则的输入里没有任何通信成绩；选关分两步：第一步只打 `view` 和两个不通信家族，写出名单，提交并推送后冻结；第二步（`--channel`）才打两个通信家族，选出每关的通信代表，另写 `conflict_set_channel.json`，不能改名单。两步各开封一次，正式测试要求两份文件和两份记录都已提交。名单不足 4 关时，第二步和正式测试都拒绝开封。正式测试另要一份已提交的批准文件 `final_test_approved.json`（`seed0`、`pairs`、`approved`），选关的批准不算数。对局打完先写 `episodes.json` 和它的 SHA-256，再汇总；汇总出错时改好代码、提交后用 `--report` 从同一批对局重做报告，不再打任何对局，报告里写明所用提交。
     - *没搜过换人漏洞的关*：补搜必须在选关开封之前做完：单一操作者的候选关只要有一关没搜，`stage05_conflict_set.py` 就拒绝打开选关种子。（名单写出后即冻结，事后补搜会与名单对不上。）2026-12-31 查出 L4、L8、L16、L30 还没搜，当天补搜完（`mech2-swap-search-v2`）：L16 漏洞成立（6 对中 1 对），不能进名单；L4、L8 没找到，其中 L4 的对照也失败，说服力弱；L30 一对都没法搜。搜到 0 对合格的（`pairs: 0`）等于没法搜，不等于没有漏洞：这样的关若其余条件都通过，仍标 `unchecked`，停下报告。
     - *种子与上锁*：选关种子段是 `1_400_000_000` 起每关 128 对（已查过全部远端分支，没有用过；旧段 `1_300_000_000` 不再用）。没有提交 `experiments/stage05/selection_approved.json`（写明规则、种子、对数和批准日期），`stage05_conflict_set.py` 拒绝运行。选关也只打一次：第一局之前写下 `selection_seeds_opened.json`，中断后只能在同一提交、同一权重上 `--resume`。选关文件带权重 SHA-256，提交后才能开正式测试种子，`stage05_bench.py` 会重算名单并核对。正式测试仍是每关每机制 128 对、无干扰 128 局，只开一次，规则同前（`test_seeds_opened.json`、`--resume`）。
     - *验收*：冻结名单 $\ge 4$ 关；每关 $\Delta J = J_{\text{较强通信}} - \max(J_{\text{较强不通信}},\ 50\%)$，各关平均 $\ge +25$ 个百分点；配对层级自助法（先抽关，再抽关内种子对，每次重抽都重算 $\max$）95% 区间下限 $> 0$。不足 4 关记 `INSUFFICIENT_SCENARIOS`。原算法（直接减，不取 $\max$）并列报告，不参与判定。L15 不因成绩剔除。
     - *修改记录*：关数门槛 6 → 4、基准改为 $\max(\cdot, 50\%)$，都是 **2026-12-31（UTC）** 改的，**改之前看过 5 关小试（L15、L17、L21、L27、L31）的结果**；当时正式测试种子 `1_500_000_000` 没有打开。取 50% 的原因：不通信者固定做一种选择，两分支里总能赢一支；低于一半说明没学会，不说明缺信息，不应算成通信的功劳。
     - *第一次正式测试（2027-01-02 UTC，种子 `1_500_000_000`）*：$\Delta J$ 平均 +25.2，95% 区间 [−12.8, +46.7]，**不通过**；其余门槛都过。未过全因 L15：四家在机制 II 下都没学会。结果永久保留，见 `experiments/stage05/strict_v33.md`。
     - *第二次（2027-01-02 用户批准；是看过第一次结果之后的决定）*：只重训 L15 的四家，做法相同；用全新种子、同一套规则和门槛再测一次。选关只重判 L15（种子 `1_600_000_000`，照样可能落选），其余 18 关沿用第一次的名单、通信代表和权重；正式测试仍打全部 24 关（种子 `1_700_000_000`）。各要一份已提交的新批准文件（`selection2_approved.json`、`final_test2_approved.json`），各只开一次，写新文件名（`conflict_set_2*.json`、`episodes_2.json`、`oracle_delta_2.*`），报告并列两次结果。若 L15 重判落选（在看到它任何新成绩之前写定）：报告首段写明结果不含 L15、不能说明通信在 L15 有用，照样列出它在正式种子上的四家胜率和 $\Delta J$，以及把它算进去会是什么判定；都只描述。无论判定如何，紧跟判定逐关列 $\Delta J$ 及是否大于 0；L15 的 $\Delta J\le0$ 而判定通过时，写明“通过来自另外几关，L15 没有显示通信有用”；并写明重测前已知另外几关第一次的成绩、L15 是看过结果后单独重训的。
     - *种子锁 `tools/seed_rounds.py`*：`1_300_000_000` 以上的种子全部封闭，场景、内核对局、实机页面、评测和 RL 抽到就报错；只有上面两个程序在核对批准、写下开封记录之后才能打开自己那一段。`1_300_000_000`、`1_400_000_000`、`1_500_000_000` 三段已用掉，永不再开。第一次的 11 个文件按 SHA-256 锁定，改动或丢失就拒绝开测。
     - *REPORT 的局限*：`REPORT` 直接说出被藏起来的那一位状态。成绩好只能证明通道有用，**不能证明学会了一问一答**。
     - `view` 不到 90% 的关是“未解出”，不能算作通信空间大。断信后的下降只作辅助证据。
   - **旧验收规则（2026-12-28，已被上条取代，保留原文备查）**：
     - *选关*：机制 I、II 分别从原 16 / 19 个候选关中选。入选须同时满足 (a) `view` 在两个分支（$\tau=0/80$ 或 $\theta=A/B$）上胜率各 $\ge 90\%$；(b) 较强的无通信家族两分支合计胜率 $\le 70\%$。机制 I 用活跃预算胜率，机制 II 用固定 $H$ 胜率。全部 24 关训练完、权重冻结后，在专用选模种子 `1_300_000_000` 起每关每机制 128 对上评一次；选关规则的输入里没有任何通信家族成绩。每机制的无通信对照与通信代表也在此时定死。结果写入 `experiments/stage05/conflict_set.json`（含权重 SHA-256），提交后才能开正式测试种子，`stage05_bench.py` 会核对权重哈希、阈值，并由文件内胜率重算名单。正式测试固定每关每机制 128 对、无干扰 128 局，只开一次：开测前写入 `experiments/stage05/test_seeds_opened.json`（时间、提交号、`conflict_set.json` 哈希），已有记录就拒绝再跑，只有中断的同一提交、同一权重可用 `--resume` 续跑，并写进报告。
     - *验收*（每个机制都要满足）：入选关 $\ge 6$；入选关平均 $\Delta J \ge +25$ 个百分点；配对层级自助法（先抽关，再抽关内种子对）95% 区间下限 $> 0$。不足 6 关记 `INSUFFICIENT_SCENARIOS`，不算通过，也不放宽阈值。
     - *旧规则*：16 关 / 19 关结构均值各 $\ge +25\%$。修改原因：结构标签不保证该关真有冲突，例如 L9 机制 II 中无通信 GRU 走近看到风柱状态后折返重拉拉杆即可接近全胜。**此门槛是看过先导结果之后修改的，修改时正式测试种子 `1_500_000_000` 尚未打开**；原 16 / 19 关的均值与逐关结果仍并列公布。
   - **分层透明报告**：同步报告「结构冲突子集均值」（机制 I 的 16 个时序冲突关；机制 II 的 19 个雾外分离关）、「非冲突结构子集」（4 个纯锁存关；L5 无雾外组）、「全部 20 个协作关总均值」与「4 个零冲突静默对照关（L3, L6, L12, L26）」，绝不隐藏不利指标。
   - 明确划分关卡角色：① **高收益协作关（$\Delta J_{\mathrm{oracle}} \gg 0$）**——衡量模型捕获了多少理论通信增益 $\mathrm{CCR}(\pi) = \frac{J(\pi) - J_{\mathrm{strong\ no\ comm}}}{\Delta J_{\mathrm{oracle}}}$；② **零收益静默对照关（$\Delta J_{\mathrm{oracle}} \approx 0$，L3/L6/L12/L26）**——作为负对照，检验模型能否学会**零废话静默（`0.0 msgs/ep`）**。

### 4.2 同构「全局双帧 + 局部双帧」无涂改中央凹视觉

采纳 Astra 第 1 点建议，摒弃人工涂画残影，将**每一个 `user` 轮**统一为完全同构的双图输入 `[Global_t, Ego_t]`，配合 `history = 1` 自然构成 **全局双帧 $(I_{t-1}^{\text{glob}}, I_t^{\text{glob}})$ + 局部 1:1 双帧 $(I_{t-1}^{\text{ego}}, I_t^{\text{ego}})$**：

| 图像槽（每轮固定 2 张，`history=1` 共 4 张） | 规格（零像素涂改） | 视觉 Token 数 | 物理分辨率与职责 |
|---|---|---|---|
| **$I_{t-1}^{\text{glob}}, I_t^{\text{glob}}$（全局遮挡双帧）** | 去黑边视口缩至 `448×320`（隐藏队友；机制 II 另加远端动态机关迷雾） | $140 \times 2 = \mathbf{280}$ tok | `89 px/tok`；不仅看全图拓扑与开关状态，**还能直接观测局部框外远端摆锤、滑轮、滚球的运动方向与速度** |
| **$I_{t-1}^{\text{ego}}, I_t^{\text{ego}}$（局部 1:1 原生双帧）** | 以自身坐标为中心裁 `256×256` **1:1 原生像素**（不缩放，隐藏队友） | $64 \times 2 = \mathbf{128}$ tok | **`32 px/tok`（精确 1 格/token）**；像素级看清池沿起跳线、按钮中心、箱子推压面及自身瞬时速度矢量 $(v_x, v_y)$ |

- **宝石（2026-12-28 用户批准）**：被队友捡走的宝石在学生画面里照常显示，继续按原来的相位上下浮动；自己捡走的正常消失。原因：宝石不在教师观测里，学生却能从消失的宝石看出队友到过哪里。全局图、局部图和拼接图、旧式 `capture3` 的两张遮挡图以及所有场景都一样；只改画面（`page_recorder.js` 的 `withPartnerGems`），不改物理、快照和任务状态，文字输入与 CoT 也不提。**图像版本标记** `prompt_contract.IMAGES = "partner-gems-no-hints"` 写进每条样本、每个数据块和检查点的提示词约定；没有标记的样本和模型一律视为旧图像（`gems-vanish`），只改了宝石的是 `partner-gems`；训练、评测和续跑都拒绝不同标记混用。
- **隐藏规则与图像版本（2026-12-31）**：带遮罩的场景里，`withMechanismFog` 除远处机关外，还隐去 `hidden` 里列给该角色的机关，不论远近和类型。图像版本升为 `partner-gems-no-hints/decider-is-blind-v1`；同日用户批准把滑进岩石的门画出来：每扇看得见的门在岩石上层按 50% 透明度再画一次（`withBuriedGates`），被遮罩或隐藏规则藏起的门不画，图像版本再升为 `…/decider-is-blind-v1/buried-gates-v1`；半透明只表示门嵌在岩石里，不表示门开着（有些门关着时就嵌在里面，清单见 `experiments/stage05/strict_v33.md`），产数文本不得由半透明推断开关；提示词约定另加消息版本 `messages = "strict-v3.3"`（样本字段 `message_version`），没有标记的样本和模型视为 `strict-v3.2`，不能混用。
- **教学文字（2026-12-28 用户批准）**：游戏自带的教学文字按图层（名为 `tutorial`）统一不画进学生画面，始终隐藏，不看是谁触发，也不看关号，所以留出关自动适用（`withoutHints`）。原因：任意一名角色走进区域文字就显示，会反映队友位置。范围与宝石相同：全局图、局部图、拼接图和 `capture3` 的两张遮挡图；不加遮挡的全景图仍是游戏原样，不给学生。只改画面，不改物理、快照和文字自身的状态。训练关里只有第 1 关有文字。
- **KV-Cache 100% 同构复用**：因历史轮与当前轮图像规格逐字一致，在 SFT 轨迹打包（$M=16$ 步一块）和 vLLM/SGLang Prefix Caching 采样中，**每步新产生的 `[Global_t, Ego_t]`（仅 204 tokens）只过 1 次 ViT，下一步直接命中前缀缓存复用为 $t-1$ 帧**，总显存（H100 约 `52 GiB`）与算力完全受控。（Stage 1 起步用 20 分钟线性探针确认“单轮双 `<image>` 标签” vs “拼接单图 `704×320`”在 0.8B 上的坐标读出率，择优锁死）。
  > **已定设置（训练准备）**：SFT 与 RL 都只看前 1 轮。Qwen3.5-0.8B 的 24 层里有 18 层是线性注意力，循环状态会把更早的轮带进来，注意力掩码挡不住；所以训练时每一步是一条独立序列（系统提示、第 k-1 轮、第 k 轮），$M=16$ 步是一次前向里的一批，不再拼成一条长序列。一步的图像因此最多过两次 ViT。提示词统一为 `prompt_style=v3`，历史轮带动作和思考内容。

---

## 第五部分：原生 `CCG-10` 特权教师产数引擎与快照回退闭环 DAgger

彻底废除“人类单键盘双控轨迹硬投影 + 事后强贴冲突 CoT”的旧管线，严格按以下四步构建**零脑手矛盾、零全知混杂、高覆盖度**的 VLM 训练数据源：

### 5.1 第一步：20 分钟极简骨架提取（仅保留机关依赖 DAG，丢弃全部原始按键）

- **自动挖掘 + 复杂关单局补齐**：对 24 个训练关（**严禁触碰 8 个留出关 `{10,13,14,18,22,25,29,32}`**），先从现有 `results/demos/` 成功局自动提取机关状态跃迁偏序，仅对多阶段耦合复杂关（如双球/配重滑轮/往返门关）人工干净通关 1 局（合计 $\le 20$ 分钟）。
- **只抽骨架不留键**：脚本仅从 `mechanisms` 与 `state` 序列自动导出每关的**有向依赖骨架 DAG $\mathcal{G}_L$**：包含节点序列（`trigger_group_g`、`hold_group_g [until partner crosses zone Z]`、`place_box_b -> target_x`、`ride_pulley_p`、`reach_exit`）及各阶段角色分工，**100% 丢弃人类原始按键槽**。

### 5.2 第二步：信息屏蔽的原生 `CCG-10` 特权教师训练（`strict-v3.3` 严格协议 + COMA 端到端 RL 通信）

在 Stage 0 的 V8 页内无渲染批步进内核上，用 **CTDE-MAPPO** 直接在 `CCG-10`（10 离散动作 + 7 通信原语）空间训练严格公平对照的四家族轻量特权教师——MLP 对照组 `oracle_comm` / `no_comm_mlp`（`393 → 240 → 240 → 17`）与带记忆 GRU 对照组 `oracle_comm_gru` / `no_comm_gru`（`394 → 240 → 128 → GRU(128) → 17`），先训共享底座 `skill` 与全机关可见策略 `view`（50% $\theta=A$ / 50% $\theta=B$ 均衡混合，并在 `DESIGN_SEED0` 上冻结 $B_L$），再以完全相同的步数预算、奖励函数、配对种子与选模规则分别训练四家族：

- **信息屏蔽型分散式 Actor 与 `observeV2` / `build_actor_obs` 逐位一致契约**：
  - 中心化 Critic $V_{\text{teacher}}(s_t^{\text{full}})$ 读取完整双人 80 维物理与队列状态（其中 `54..60` 维为 TaskQueue 态，`64..79` 维为两人各自听到的 REPORT）；
  - 分散式执行 Actor $\pi_{\text{teacher}}^i(c^i, m^i \mid o_t^i)$ 输入为 `(自身精确物理量 + 周围 11×9 静地形/死池网格 + 本地可见机关态 + TaskQueue 队列态 obs[358..373] + 最近听到的 REPORT obs[374..382] + 自身 DAG 路标 obs[383..390])`——**严格屏蔽被遮挡队友坐标 $(x_{-i}, y_{-i})$，并在机制 I/II 下逐位一致地屏蔽超过 `192 px` 的远端队友出口门与动态机关**；
  - **禁止路标劫持 + 触发器静态坐标解析**：收到 `NEED(g)` / `HOLD(g)` 时，写入接收方 TaskQueue 槽（`obs[368..369]`）的 `(tx, ty)` 由静态地图查表解析为组 $g$ 距接收方最近的**触发器（lever/pusher）坐标**（零队友坐标泄露），且**绝不覆盖**接收方自身 DAG/出口路标（`obs[383..390]`），由策略网络自主权衡先完成自身路径还是前往协助。
- **严格 `#n` 接地协议 `strict-v3.3`（0% 孤儿消息保证）**：
  - 每步按本地合法性计算 7-bit 掩码 `commMask`（`0:NONE, 1:NEED, 2:HOLD, 3:READY, 4:RELEASE, 5:ACK, 6:REPORT`），通信头仅从合法掩码分布采样（非法原语 logit 置 `-1e9`，导出精确 `commLogp`），支持零投递反事实模式 `cut = True`：
    - `NEED`：无未结出站单、距某可控组受控体 $\le 192\text{ px}$（**无论当前 `state == 0` 还是 `1` 均合法**，完整覆盖反转门/风柱需开或需关两种分支）且 10 步冷却已过、自身未冻结时合法；
    - `HOLD`：无未结出站单，本地靠近 `pusher` 受控体或在机制 I 下存在瞬时 `pusher`/`pulley` 组（允许自身私有冻结期间主动发出 `HOLD` 且不读取队友延迟）且冷却已过时合法；
    - `READY #n` / `ACK #n` 严格要求存在未结入站单 `#n`，`RELEASE #n` 严格要求存在未结出站单 `#n`、且发言者已穿过所求的门，发出后关闭该单；同帧投递顺序为 `ACK/READY` $\to$ `RELEASE` $\to$ `NEED/HOLD`，队列上限 4，从机制上保证 **孤儿消息率 $\equiv 0.0\%$**，与 `mech_validator.py` 和 Stage 1 `gen_teacher_data.py` 100% 对齐。
    - **`RELEASE` 过门规则与自动作废（`strict-v3.2`，2026-12-28 用户批准）**：旧版 `strict-v3` 里有未结出站单就能 `RELEASE`，试跑中教师反复“请求—释放”来刷新消息（机制 I 重复率 70%–87%，过了门才释放的只占 0.3%–1.6%）。新规则：
      1. *穿过*：请求发出时，在地图上取该组离发言者最近的门，记下发言者在门的哪一侧（按横、纵较大的偏移定左右或上下）；发言者当前位置到了门另一侧至少 32 px，才算穿过。只用发言者自己的位置、它请求时的位置和静态地图，不读队友位置、延迟或看不见的机关状态。滑轮没有组号，“门”取滑轮在地图上的位置，其余相同。
      2. *作废*：任务从投递起满 120 步仍未 `RELEASE`，就从队列移除，是否已 `ACK`/`READY` 都一样；不产生消息，不改双方的“最近收到”，另记在 `expired`。同一步先处理到期消息，再作废。之后按原有 10 步冷却可以重新请求。120 是固定值，不调。
      3. 其余不变：每人一个未结请求、10 步冷却、`NEED`/`HOLD`/`READY`/`ACK` 的合法条件、发言代价。
      4. *一套规则*：判定只在 `tools/strict_v3.py`（`zone_of`、`crossed`、`expired`），门的位置、32 px 和 120 步由它交给内核（`cfg.rules`）；校验器、文本队列、教师队列、产数、DAgger、VoI、CTDE 和评测都用它。文本队列对学生同样执行：没过门的 `RELEASE` 不生效，只告诉发言者自己。学生的协议说明写明这两条。
      5. *版本*：`strict-v3` 和 `strict-v3.2` 只用于重放旧权重；产数拒绝旧版教师，内核拒绝没有规则表的新版和未知版本。
    - **第 7 种消息 `REPORT`（`strict-v3.3`，2026-12-31，用户批准）**：说出自己看见的一组门是开还是关。
      1. *合法条件*：说话者未冻结，距这组门 $\le 192\text{ px}$ 且这组门没有对他隐藏。同一组、同一状态每 10 步可说一次，状态变了可以马上再说。有多组可报时，先报状态是新的，再报最近的，再报组号小的。
      2. *不占任务*：不需要对方先问，不开单，不占请求名额，不改双方的“最近收到”任务。下一步送达，日志为 `[step, sender, 6, group, -1, open]`。
      3. *接收方*：观测 `obs[374..382]` 记最近听到的一条（8 个组位，开 +1、关 −1；第 9 位是新鲜度，60 步衰减到 0）。文字输入里常留一行 `Last report from …`。文本写法 `REPORT <color> <type> @c,r open|closed`。
      4. *真假*：`mech_validator.judge_report` 核对目标存在、说话者看得见、状态属实；不属实记 `false_report`。学生说了假话照样送达，只在校验里判假。
         - *说的是开关，不是门体*（2027-01-01）：`open|closed` 指开关已经切到的状态，门体可能还在移动。系统提示词写明这一点（`prompt_contract.MESSAGES` = `strict-v3.3/report-is-the-switch-v1`）。说话那一刻门体离所说的一端还有超过一半行程（行程按引擎关节的两端限位量）时，消息照常送达，但该步既不当消息标签也不当静默标签（`report_picture_opposite`）；取不到行程的单独计数。校验器和教师不变。
      5. *旧权重转换*：`tools/pad_checkpoint.py` 给新输入补零列、给新输出补零行。`view`、`skill` 转换后逐局相同，存于 `experiments/stage05/teachers_v33_bases/`，不覆盖 `teachers_v31`。
      6. *时间*：这是看过试跑（选模种子）之后的修改，修改时正式测试种子尚未打开。
- **端到端 RL 通信 + COMA 反事实信用分配 + Eccles 正向信号预热（废除手工 `tr["say"]` 监督锁死）**：
  - 动作头与通信头联合 PPO 更新，彻底移除手工 `tr["say"]` 监督约束；
  - **COMA 零额外采样反事实消息优势**：对每条发出的非 `NONE` 消息，将下一时刻 64 维中心化 Critic 状态中的 TaskQueue 维度（`54:61`）回退为发消息前的 `s_t[54:61]`，单次向量化前向即可算出即时价值增量：
    $$\Delta V_{\text{comm}}(t) = V_\phi(s_{t+1}^{\text{full}}, q_{t+1}^{\text{sent}}) - V_\phi(s_{t+1}^{\text{full}}, q_{t+1}^{\text{drop}}) - c_{\text{msg}}(t)$$
    与团队 GAE 优势合成通信头低方差优势；稀疏发言代价 $c_{\text{msg}}$ 仅在通信优势中扣除一次（保证四家族移动动作奖励与 Critic 目标 100% 相同），前 30% 步预热为 `0`、在 `[30%, 65%]` 线性爬坡至 `0.015`（末段 35% 全额生效，使静默对照关自然收敛至 `0.00 msgs/ep`）；
  - **冷启动破冰正则（前 45% 退火至 0）**：联合加入受 KL 截断的接收方监听敏感度辅助损失 `alpha_listen`（`0.02 -> 0`）、早期通信熵衰减 `ent_comm = 0.04 * (1 - 0.85 * frac)` 以及 **Eccles et al. (NeurIPS 2019) 配对正向信号损失 $L_{\text{sig}}$**（`alpha_sig: 0.15 -> 0`，仅在配对 `(A, B)` / `(0, 80)` 发送方本地观测不含队列出现差异的步鼓励通信分布分化，静默对照关与观测前恒为 `0.0`）。
- **利他兼容 $\theta = B$ 纯状态势能、自举回放与因果蒸馏**：
  - 修复 `Shaping.trace()` 在 $\theta = B$ 下的旧缺陷：取消对 $\theta = A$ 参考 `todo` 的冻结与 `stray` 偏离惩罚，改用实时图最短路 `to_door(role, pos, on)` + 门/里程碑 `DAG-PBRS`，并加入**利他兼容势能**（`Shaping.b_distances`）：每个角色的目标是下一个待办机关（取自参考路线，去掉反转组），全部办完后才是出口；目标不可达时，找出单独切换就能开路的组（反转组优先），由较近且手头没有更早待办的一方去扳，势能为 `trig_d + D_HELP_OFFSET`；需要瞬时按钮时不派受阻者本人。每完成一个待办机关一次性奖励 `ERRAND_BONUS`。这一项只看位置、机关状态和待办清单，`view` 与四家族完全一致；
  - 维护自举 $\theta = B$ 回放池（禁止将 $\theta = B$ 反转施加到 $\theta = A$ 中途快照上防止夹死）；
  - **配对因果蒸馏（`causal_distill_weights`）**：从 `view` 蒸馏初始化 MLP 与 GRU 时，利用配对 `(A, B)` 自动屏蔽 `view` 在发送方看到 $\theta$ 之前就已分叉的全知步骤（含第 0 轮全知轨迹尾部掩码），杜绝模式坍塌；从第 1 轮起，两个带通信的家族在蒸馏期也带 $L_{\text{sig}}$（与 RL 期同一损失），否则蒸馏期听到的消息与 $\theta$ 无关，接收方会先学会忽略消息；无通道的家族没有这一项，其余数据、轮数、标签完全相同。选模对四家族用同一条**事先登记的两段式规则**（`structural-confirm-v1`，只看选模种子与 Sidecar 结构标签）：每 20 万步（含第一次更新后与末期）的权重 × 三个温度全部作为候选，用 `EVAL_SEED0 = 1_000_000` 上每场景 32 局初筛（宽松下限 `none >= 0.80`），取前 5 名并必带末期权重，再在另一段选模种子 `CONFIRM_SEED0 = 1_010_000` 上每场景 128 局复测，按 `none >= 0.90` 优先、其后按均值定案。均值只计入该关适用的场景：无干扰总是计入，机制 I 只在 16 个时序冲突关、机制 II 只在 19 个雾外分离关计入。四家族一律跑满相同步数，不提前停止。

### 5.3 第三步：开启双尺度渲染，批产 20–30 万步多样化主轨迹 + 5,000–10,000 组反事实双胞胎

冻结达标后的原生 `CCG-10` 特权教师（严格采用 `strict-v3.3` 零孤儿协议权重），开启 `Global + 1:1 Ego` 渲染（每步仅渲染第 12 帧，16 并发浏览器约 5–8 分钟即可采完）：
0. **每关用哪个教师**：Stage 0.5 的 `oracle_comm`（MLP）和 `oracle_comm_gru`（带记忆），按各关模型选择时的胜率取较好的一个，平手取 MLP；无通信教师不可用。GRU 的隐藏状态按局、按角色维护，与快照一起保存和恢复；DAgger 中 VLM 走的每一步教师都旁观，接管时的隐藏状态就等于从本局开头看到现在。
1. **20–30 万步宽管道多样化主轨迹**：
   - 通过 `snapshot.js` 对开局站位施加轻微水平扰动（`±16 px`）、采样不同私有起步延迟 $\tau_{\text{priv}}$，并在教师满足安全优势阈值 $\{c : A_{\text{teacher}}(s_t, c) \ge -\delta_{\text{safe}}\}$ 的安全动作子集内施加温和采样温度 $T \in [0.4, 0.7]$ 拓宽状态访问管道；
   - **SFT 监督标签取该状态下的教师贪心最优 `CCG-10` 动作** $c^* = \arg\max_c \pi_{\text{teacher}}(c \mid s_t^i)$，并自动生成与 $c^*$ **100% 零矛盾对齐**的单行紧凑感知/目标锚点 `role@c,r [haz:...] aim:<subgoal>@c,r` + `L0–L3` 四档长度混合 `<msg>`。`aim` 的目标格是**接下来要进入的粗格**（`tools/cot_aim.py`）：从教师自己的观测取目标（地图、自身状态、看得见或记得的机关；记忆规则见 `teacher_obs._saw_triggers`），在所有门都开着的地图上算路线，取沿路线离开当前粗格后的第一个粗格。目标是只由球或箱子压下的按钮时（`cot_aim.PRESSED_BY`），路线终点改为那个物体：教师观测里看得见就用眼前位置，看不见就用地图上的开局位置。寻路图从这里到目标和出口都算不出路线时，才用参考动作走过的补充路段（`configs/aim_links.json`，第 16、19、20、23、24、30 关；固定的表，与当局状态无关）。看不见的机关和 $\theta$ 不会进入文字，教师观测相同则 CoT 全文相同。算不出路线，或贪心动作与路线方向相反时，改用动作方向的相邻格，并记为回退。例外是**原地等待**：角色在地上、自身速度为 0（只看教师观测：`obs[4] > 0` 且 `|obs[2]| < 0.005`，约每步 0.3 px，各关相同）、动作又与路线相反，此时写当前格，单独计数。动作与路线一致时一律写路线格。来源记在样本字段 `aim_from`（`way`、`waiting`、`no way`、`against the way`），`summary.json` 分别计数。
   - **目标格与动作的一致性**（`cot_aim.fits`；产数、DAgger、SFT 检查、评测共用 `verify_cot_ccg10_alignment`）：目标格只能是当前格或周围 8 格；向左（1、3、6、8）或向右（2、4、7、9）时不得在反方向的列，行不限；原地上跳（5）不得在更低的行；不动（0）没有更多限制，表示之后的去向。没有“下落”动作，空中按所选动作判断。
   - **CoT 版本**：`cot_version = next-cell/own-sight-v3.1`（路线规则 / 目标所用的记忆规则）。`next-cell` 是 2026-12-29 之前按旧路标记的，没有标记的是更早的 `far-goal`；训练、打包和评测都拒绝混用。教师权重同样要求 `memory_rule = own-sight-v3.1`。
   - **教师消息按概率采样（2026-12-28 用户批准）**：先屏蔽不合法的消息（`commMask`），再按该教师选模时定下的温度（权重元数据 `temperature`）从剩余消息中采样，与 Stage 0.5 内核评测一致；温度为 0 的仍取最大。产数、孪生、DAgger 与 VoI 里的教师共用 `gen_teacher_data.draw_message`。动作不变：执行动作在安全集内采样，动作标签仍是贪心最优动作。
   - **标签**：消息标签是实际说出且通过过滤的那一条。教师有合法消息却采样到不说话的步是普通的静默步，按采样结果学，不标静默负例，也不额外加权。样本记录发言概率 `teacher_p_speak`、有无合法消息 `teacher_may_speak`、教师首选与实际所说、温度和随机种子；`summary.json` 的 `speech` 统计标签与教师的发言频率，不设阈值。
   - **随机数**：消息和附言措辞的随机数只由“局种子 / 步 / 角色”决定，所以可逐局重放；孪生两个分支用同一组随机数，差异只来自被断开的那条消息。
   - 评测矩阵里的教师参照（`matrix_runner.py`）仍说首选消息，输出里有注明；它与产数的选法不同，胜率不能直接比较。
2. **5,000–10,000 组同快照反事实通信双胞胎分支（Counterfactual Twin Branches）**：
   - 在每个协作触发点保存精确快照 `snap_t`（此时接收者可见画面历史 $o_{\le t}^j$ 完全固定），分别分叉 roll 出：
     - **`deliver` 分支**：正常投递 `NEED / HOLD / READY`（或不同颜色机关请求 $\theta_1$ vs $\theta_2$），教师立即 `ACK` 并前往操作/按住目标机关；
     - **`drop`（或冲突请求）分支**：抹除该消息（或投递另一冲突分支请求），教师继续自身路线或前往另一机关；
   - 配对加入反幻觉负例（已在门口、未受阻、队列已存在同任务时严禁发消息；未通过 `mech_validator` 状态跃迁严禁发 `DONE / RELEASE`）。教师自己说了这类消息时，照常投递给搭档，样本以 `unlabelled_msg` 标明，消息和静默都不作标签，也不算静默负例（`gen_teacher_data.judge_message`）。

### 5.4 第四步：首版 SFT + 2 轮 `snapshot.js` 回退 10–15 步教师接管闭环 DAgger（3–5 万步）

1. 在上述主数据集上以 **多轮轨迹打包（Trajectory Packing，$M=16$）** 训出首版 `0.8B-S3` VLM（同步训配对 `No-Comm` 与 `Equal-Compute No-Comm` 基线）。
2. **快照环形缓冲回退接管 DAgger（循环 2 轮）**：
   - 让 VLM 在 24 个训练关实跑，内存中维护最近 20 步的 `snapshot.js` 环形缓冲区；
   - 每当检测到 **落池死亡、触发软锁、偏离 DAG 走廊超过阈值、或卡死超 25 步未发求助**，立即从环形缓冲区取出 **事发前 10–15 步的物理快照 `snap_{t-12}`** 恢复现场，无缝切换 **原生 `CCG-10` 特权教师接管连续执行 25–35 步** 脱离险境并回到正轨！
   - **接管片段的录用标准**（`dagger_rewind.py` 的 `judge_recovery`）：`recovered` 要同时满足 ① 接管期间没有死亡或软锁；② 触发接管的问题已解除（落池：越过原死亡时刻且站在安全地面；软锁：规则不再成立；偏离走廊：连续 5 步回到阈值内，阈值是到参考通关路线 96 px，与触发时同一把尺子；θ=B 和没有可靠参考的第 9 关不用这个触发；卡死：离开原地 ≥ 24 px）；③ 比回退快照有实际进展：新完成至少一个 DAG 节点，或到**快照当时子目标**的距离缩短 ≥ 6 格（`min_progress_tiles`；子目标和门状态固定在快照时刻，且不超过实际直线位移）。教师接管期间通关单独记为 `success`，照样可用。其余片段不进训练集，按原因计数。
   - 每轮采集 **1.5–2.5 万步（两轮共 3–5 万步）** 高价值边缘纠偏片段并入训练集微调，彻底根除行为克隆的协变量偏移（OOD 坠池与斜坡卡死）。

---

## 第六部分：多步配对反事实 $\widehat{\mathrm{VoI}}_H$、增广 Critic 与 `CTDE-CCG` MARL

### 6.1 增广马尔可夫特权 Critic $\tilde{s}_t$ 与修正版 `DAG-PBRS`

1. **增广闭环状态 $\tilde{s}_t$（修复纯物理 Critic 的非马尔可夫缺陷）**：
   特权价值网络 $V_\phi(\tilde{s}_t)$ 与联合动作价值矩阵 $Q_\phi(\tilde{s}_t) \in \mathbb{R}^{10 \times 10}$ 的输入扩充为 `~96 维` 增广状态：
   $$\tilde{s}_t = \Big(s_t^{\text{phys}},\; q_t^{\text{TaskQueue}},\; h_t^{\text{recent\_aim\_msg}},\; \tau_t^{\text{rem}} = \frac{T_{\max} - t}{T_{\max}},\; \text{level\_id}\Big)$$
   显式纳入当前未结任务队列 $q_t$、双方近期目标/发言摘要与归一化剩余时间 $\tau_t^{\text{rem}}$，使 Critic 能精确评估**队列中挂起任务的未来多步协同收益**以及临近超时前的动作紧迫度。
2. **严格策略不变的 `DAG-PBRS` 团队塑形奖励**：
   $$\Phi(s_t) = \sum_{m \in \mathcal{M}_{\text{cleared}}(s_t)} W_m + W_{\text{door}} \big(\text{door\_prog}_1(s_t) + \text{door\_prog}_2(s_t)\big) - \alpha \sum_{i \in \{\text{fb}, \text{wg}\}} d_{\text{DAG}}\big(p_i(s_t),\, g_i^*(s_t);\, s_t\big)$$
   $$r_t^{\text{team}} = r_t^{\text{win}} + \big(\gamma \Phi(s_{t+1}) - \Phi(s_t)\big) - c_{\text{step}} - c_{\text{death}} \cdot \mathbb{I}[\text{died}_t]$$
   通关或死亡的那一步取 $\Phi(s_{t+1}) = 0$（默认设置 `zero`；步数上限截断不算终局，保留势能）；否则回报里会留下 $\gamma^T \Phi(s_T)$，抵掉一部分死亡惩罚。
   因 $g_i^*(s_t)$ 取自联合依赖图 $\mathcal{G}_L$，帮手转身走向救援开关、双人稳站出口门推高 `door_prog` 均即时获得正势能差分，且任意绕圈刷步的累积塑形和恒为 0。

### 6.2 两阶段多步配对反事实通信价值估计 $\widehat{\mathrm{VoI}}_H(m)$

针对 `TaskQueue` 消息常在送达数步后才触发动作分叉（例如接收方正跃过岩浆池，需 4 步落地后才转向开关，单步 $t+1$ 动作差为 0）的核心特性，采用**公共随机数（CRN）多步配对估计器**：

$$\widehat{\mathrm{VoI}}_H(m_t^i) = \frac{1}{K} \sum_{k=1}^{K} \left( G_{\tau_k, k}^{\mathrm{deliver}} - G_{\tau_k, k}^{\mathrm{drop}} \right), \quad G_{\tau, k}^{(u)} = \sum_{\ell=0}^{\tau - 1} \gamma^\ell r_{t+1+\ell}^{(u, \xi_k)} + \gamma^{\tau} V_\phi\!\left(\tilde{s}_{t+1+\tau}^{(u, \xi_k)}\right)$$

其中 $\tau_k = \min(H, \tau_{\text{event}, k})$，$\tau_{\text{event}}$ 为**事件终止窗口**（该消息关联的机关完成变位/队友完成穿越、或发生死亡/软锁即提前截断，消除远期无关噪声），$\xi_k$ 为 `deliver` 与 `drop` 两分支严格共享的随机种子序列。按两阶段准入：

1. **Stage 2.5（离线诊断与增广 Critic 校准——接入策略训练前的硬门槛）**：
   - 在 SFT+DAgger 产出的评测轨迹上，利用 `snapshot.js` 对全部消息事件做真实引擎分叉实验，$K = 4$ 组配对种子，系统对比 $H \in \{8, 32, 64, \tau_{\text{event}}\}$ 与整局真实终局回报差 $\Delta J_{\infty}$；
   - 选出偏差-方差最优窗口 $H^*$（如 $\min(32, \tau_{\text{event}})$），并用真实分叉回报监督校准 $V_\phi(\tilde{s}_t)$。**验收门槛**：$\widehat{\mathrm{VoI}}_{H^*}(m)$ 对“机关实际完成、队友成功通过及整局通关增益”的预测符号准确率 **$\ge 85\%$**、Spearman 秩相关 **$\rho \ge 0.75$**，达标后才准许接入 Stage 3 策略梯度！
   - **样本要求**：打分集至少有 200 个 $\Delta J \ne 0$ 的消息事件，且来自至少 12 个训练关；不满足时结论是「样本不足，未判定」，既不算通过也不算失败。拟合 Critic、选择 $H^*$、最终打分用三批不同的局，混用报错。按点估计判定，同时报告按局聚类重采样的 95% 置信区间，$\Delta J = 0$ 的事件单独计数。
2. **Stage 3（在线 RL 低开销配对执行 + 三桶自适应 KL + `Other-Play`）**：
   - **算力受控设计（总额外采样开销 `< 25%`）**：
     - 凡被 `mech_validator.py` 当场判定为目标不存在、未受阻乱发、虚假 `DONE/RELEASE` 或 10 步内重复入队的废话，**无需分叉 rollout**，直接赋负优势 $-c_{\text{false}} - \lambda_{\text{tok}}\text{len}(m)$；
     - 对每局真正改变队列状态的合法消息（每局上限 $M_{\text{fork}} \le 4$ 条），**主 rollout 轨迹天然充当 $K=1$ 的 `deliver` 分支（零额外采样）**，仅需从 `snap_{t+1}` 以相同随机种子 $\xi_1$ **单侧补跑 1 条 $\tau = \min(H^*, \tau_{\text{event}})$ 的 `drop` 短分支**，并以 Critic 即时队列差分 $\Delta V_\phi(\tilde{s}_{t+1})$ 作控制变量进一步降方差！
   - **三桶梯度与自适应 KL 严格解耦**：
     - **Bucket 1（动作桶，仅 `CCG-10` 的 1–2 个分支 token）**：吃解析闭式个体优势 $A_{\text{act}}^i(t) = Q_\phi(\tilde{s}_t, c_t^i, c_t^{-i}) - \sum_{\tilde{c}^i} \Pi_\theta^{\text{act}}(\tilde{c}^i \mid h_t^i) Q_\phi(\tilde{s}_t, \tilde{c}^i, c_t^{-i})$，目标 $\mathrm{KL}_{\text{act}} = 0.005$；
     - **Bucket 2（发言二元门控桶，沉默步与发言步等权 `1.0`，彻底废除 `6.67×` 放大器）** & **Bucket 3（`<msg>` 内容桶）**：吃 $A_{\text{comm}}(m_t^i) = \widehat{\mathrm{VoI}}_{H^*}(m_t^i) - \lambda_{\text{tok}} \cdot \text{len}(m_t^i) - c_{\text{false}} \mathbb{I}[\text{invalid}]$，独立自适应调节 $\beta_{\text{gate}}, \beta_{\text{msg}}$；
   - **异体混配 `Other-Play` + 学习进度 PLR 选关**：50% 自博弈 + 25% 配历史检查点池 + 25% 配固定语法 SFT 伙伴（防退化出跨种子失灵的私有暗号）；单关采样概率硬上限 `<= 0.15`（防 L3 垄断）。

---

## 第七部分：分阶段严格验收清单与顶会实验矩阵

| 阶段 | 核心交付物 | 硬性量化验收标准（不达标绝不放行下一阶段） |
|---|---|---|
| **Stage 0：物理与快照底座** | [fixed_clock.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/fixed_clock.js) 真解冻对齐、终局动画即刻截断、门 `door_prog` 归一化、`snapshot.js`、V8 页内无渲染批步进、`CCG-10` 跳步解码、`mech_validator.py` | ① 200 组「确定性前缀回放 vs 快照恢复」轨迹全帧误差 **$= 0.000\text{ px}$**，事件/结局 **100% 一致**；② 无渲染批吞吐 **$\ge 30,000\text{ steps/s}$**；③ 连续池连跳 **`0` 次 `prohibitJump` 锁死**，胜局 **`0` 步僵尸过场推理** |
| **Stage 0.5：骨架 DAG、特权教师与 $\Delta J_{\mathrm{oracle}}$** | 24 训练关无按键骨架 DAG $\mathcal{G}_L$；四家族信息屏蔽原生 `CCG-10` 特权教师（`strict-v3.3` + COMA）；机制 I（远端遮罩 + 活跃预算 $B_L$）/ II（单组雾外 $g^*$）冲突基准与 `stage05_audit.py` Box2D 可解性审计 | ① 原生 `CCG-10` 教师在 24 训练关无干扰通关率逐关 **$\ge 90\%$**（L1–L8 **$8/8$**）；②③ 机制 II：事前冻结的真冲突关 **$\ge 4$ 关**、平均 **$\Delta J \ge +25\%$**（基准取 $\max(\text{较强不通信}, 50\%)$）且配对层级自助法 95% 下限 **$> 0$**，不足 4 关记“场景不足”（§4.1，2026-12-31 UTC 修订，看过 5 关小试后改，正式测试种子当时未打开；原算法并列报告）；机制 I 只作描述，不设门槛；同步报告全部 20 协作关；④ 4 个静默对照关（3, 6, 12, 26）$\Delta J \approx 0$ 且发信 **$\le 0.5\text{ msgs/ep}$**（目标 `0.0`）；⑤ `strict-v3.3` 孤儿消息率 **$== 0.0\%$**、四家族预算/种子严格公平、Box2D 独立强回放 SHA-256 可解性见证留档且 **0 接触 8 个留出关** |
| **Stage 1：大规模渲染产数** | 开启同构 `[Global_t, Ego_t]` 双帧双尺度渲染，批产 **20–30 万步**多样化主轨迹 + **5,000–10,000 组**同快照反事实双胞胎分支 + 反幻觉静默负例 | ① CoT `aim` 与 `CCG-10` 标签一致性 **$= 100\%$**（子目标名和目标格都检查，§5.3；同时报告“原地等待”和其他回退各自的占比及两者之和，100% 不能靠它们凑出来），空中 `go:?` **$= 0\%$**；② 反事实双胞胎分支通过 `mech_validator.py` 100% 物理真值校验；③ 全程 **0 接触 8 个留出关** |
| **Stage 2 & 2.5：打包 SFT + 快照回退 DAgger + 离线 VoI 校准** | 轨迹打包初版 SFT + **2 轮 `snapshot.js` 回退 10–15 步教师接管闭环 DAgger（3–5 万步）**；离线对比 $H \in \{8,32,64,\tau_{\text{event}}\}$ 校准增广 Critic $V_\phi(\tilde{s}_t)$ | ① 单人关通关 **$\ge 85\%$**，24 训练关通关 **$\ge 60\%$**，同快照反事实响应 **$\Delta P \ge +50\%$**；② 离线 $\widehat{\mathrm{VoI}}_{H^*}$ 预测真实机关完成与通关收益的符号准确率 **$\ge 85\%$**、秩相关 **$\rho \ge 0.75$** |
| **Stage 3 & 4：`CTDE-CCG` MARL 与顶会全矩阵** | 在线单侧 CRN `drop` 短分叉 $\widehat{\mathrm{VoI}}_{H^*}$ + 三桶自适应 KL + `Other-Play`；跑满 **8 组对照**（含 `Equal-Compute No-Comm`、`Sham-Comm`、`Frozen-Comm Rule RL`、`Prompt-Evolved`）× **双机制** × **3 种子** × **8 零接触留出关** + $\lambda_{\text{tok}}$ 率失真曲线 | ① 在训练关与 **8 个留出关**上统计显著击败 `Equal-Compute No-Comm` 与固定规则协议，捕获高比例 $\mathrm{CCR}$；② $3\times 3$ 跨种子零样本配对不退化；③ `mech_validator` 核验假 `DONE/RELEASE` **$< 5\%$**，独立关接近零废话静默 |

> **已定设置（训练准备）**：终局势能为 `zero`：通关或死亡时 $\Phi(s_T)=0$；超时是截断，保留 $\Phi$ 并用 Critic 续接。`oracle_comm` 只在训练关上报告，标为训练关参考上界；留出关矩阵是其余 7 组，不输出 $\mathrm{CCR}$，标「not measured」。
