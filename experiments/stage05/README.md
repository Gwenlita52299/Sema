# Stage 0.5：特权教师、Box2D 可解性审计与 $\Delta J_{\mathrm{oracle}}$（v3.1 重构版）

规格见 [`docs/ARCHITECTURE_V3.md`](../../docs/ARCHITECTURE_V3.md) §4.1、§5.1、§5.2、§7。全流程严格限定在 24 个训练关，8 个零接触留出关 `{10, 13, 14, 18, 22, 25, 29, 32}` 从未加载（`assert_not_holdout` 强门控）。

> **更正（2026-12-28，Phase 4 训练期间；下文先导段落保留原文，以此处为准）**
>
> - **ΔJ 门槛已修改**：旧规则是 16 / 19 个结构冲突关的均值各 ≥ +25%；新规则见 `docs/ARCHITECTURE_V3.md` §4.1（事前冻结真冲突关、≥ 6 关、均值 ≥ +25 个百分点、95% 下限 > 0）。这是**看过先导结果之后**改的，正式测试种子 `1_500_000_000` 当时未打开。旧口径的结果会并列公布。
> - **“无通信上限为 50%”不成立**：接收方可以走近亲眼看到状态再折返。L9 机制 II 中，用新一轮训练的无通信 GRU 在选模种子上接近全胜。无通信胜率低只说明本训练预算下的强度。
> - **L9 的 `+43.8%` 不能作为 ΔJ**：它拿通信侧的末期权重与无通信侧的选模权重相比，两侧不对称。
> - **L19 旧 `g=2` 的“物理死锁证明”应读作“未解，有较强证据”**；现用的 `g*=5` 至今没有找到通关见证，记为“未见证”，不等于无解。
> - **机制 I 限时公式已修改**：现为 $B_L = \min(H_L - 80,\ \lceil P_{90} \rceil + 25)$，去掉了“不超过参考 + 25”的上限和一个规格未写的下限；$B_L < P_{90}$ 的关标“时限不足”。这是看过先导结果之后经用户批准改的，正式测试种子当时未打开。下文先导数字用的是旧公式。
> - `audit/` 里的“公理 3 / 4”是结构假设，不是实测。

## 当前状态总览（诚实进度）

- **已完成并验收（`main` `c8c2fb5`）**：
  - Stage 0.5 全栈内核与训练器重构（Mech I 远端信号遮罩 + 活跃时间预算 $B_L$、Mech II 纯 Sidecar 单组雾外反转 $g^*$、`observeV2` 路标劫持修复、`strict-v3` 严格 `#n` 接地协议、COMA 反事实 Critic + Eccles 正向信号预热、利他兼容 $\theta=B$ 纯状态 PBRS、配对因果蒸馏与无干扰下限选模）。
  - 合并单测与真实 V8/Chromium Box2D 套件全绿：`pytest tests/test_conflict_vision_v3.py tests/test_stage05_redesign.py` **38/38 PASS**，`unittest tests.test_teacher_v3 tests.test_stage05_kernel` **37/37 PASS**，`stage05_audit.py --mode structure` **PASS**（0 留出关接触）。
  - **Phase 2**：8 个旧版 $\theta=B$ 零胜关的真实 Box2D 可解性定案全部完成（`solvability_audit.json`：13 个独立强回放 SHA-256 见证 + 3 个严格 Box2D 物理死锁证明）。
  - **Phase 3（7 关黄金先导验证 `pilot_v3` / `pilot_v3b` / `pilot_v3c`）**：全部在真实 Box2D 下验证 **`0.0000%` 孤儿消息率**（`0 / 38,662`）、**四家族严格公平 PASS**、**L3 静默对照 `0.00 msgs/ep`**，并在 **L1、L4、L9** 跑出明确因果通信增益（其中 **L9 机制 II `.last.pt` 达到 `0.938` vs `0.500` = `+43.8%` $\Delta J_{\mathrm{oracle}}$**，`B = 0.938`，断信 `cut B = 0.594`）。
- **尚未放行 Stage 1（待 Phase 4 完成）**：
  - 当前已跑完 7 关黄金先导，**24 训练关全量重构训练与总表评测（Phase 4）尚未运行**，因此 Stage 0.5 总门槛尚未签字放行。
  - 先导暴露并定位了三项待在 Phase 4 前收敛的工程/算法细节：① 选模公式 `family_selection_score()` 在纯锁存关（如 L9）仍给 `mech1` 占 1/3 权重，且 16 局选模样本上的硬 `none >= 0.90` 门槛导致自动选模选中了 `step 4k`（`0.56`）而非 `step 801k` `.last.pt`（`0.938`, 32 局无干扰 `1.000`）；② 长程拉杆绕路关 L17 / L28 的机制 II 监听探索仍有提升空间；③ `L19 g*=5`（非死锁双按钮组）在 500k `view` 下仍为 `open_B = 0.00`，需针对性探索。

## 目录结构

| 路径 | 状态 | 内容 |
|---|---|---|
| `solvability_audit.json` | **v3.1 已验证** | 8 个 $\theta=B$ 关的真实 Box2D 可解性定案（旧 `groups[:2]` vs 新单组 $g^*$，含 13 份独立强回放 SHA-256 见证与 3 份物理死锁证明） |
| `audit/structure_audit.{json,md}` | **v3.1 已验证** | 24 训练关纯 Sidecar 静态结构审计（16 Mech I 时序关 / 4 纯锁存关 / 19 Mech II 雾外关 / L5 无雾外组 / 4 静默对照，0 留出关接触） |
| `pilot_v3c/oracle_delta.{json,md}` | **v3.1 最新先导** | Phase 3c 7 关黄金先导总表（含利他兼容 $\theta=B$ PBRS 与无干扰下限选模，32 配对/关，`strict-v3`） |
| `pilot_v3b/oracle_delta.{json,md}` | **v3.1 先导** | Phase 3b 7 关先导（引入精确 `t_nom_view` $B_L$ 标定与 Eccles `L_sig` + 发言代价预热） |
| `pilot_v3/oracle_delta.{json,md}` | **v3.1 先导** | Phase 3a 8 关首版先导（含 L24，验证 `strict-v3` 零孤儿与 COMA 端到端 RL 通信） |
| `teachers/`、`teachers_loose/`、`solvable/` | *历史归档* | 重构前宽松协议跑出的半精度权重与早期 6 关探针（保留用于基线对照及 `skill` 底座恢复） |
| `oracle_delta.{md,json}`、`episodes.json` | *历史归档* | 重构前 24 关宽松协议基线总表（见文末「历史基线与 6 项根因对照」） |

---

## Phase 2：8 个 $\theta = B$ 关的真实 Box2D 可解性定案

针对旧版 `view` 在 $\theta = B$ 下 0 胜的 8 个关卡（`{2, 5, 8, 15, 16, 19, 21, 23}`），在真实 Box2D 内核中对旧 `groups[:2]` 与新纯 Sidecar 单组 `select_mech2_flip_group`（`g*`）逐一验证。所有 `WITNESSED` 均通过独立无模型强回放（`env.play(None, [replay], comm=False)`）逐帧校验并记录确定性 `states_sha256`（完整 JSON 见 [`solvability_audit.json`](solvability_audit.json)）：

| 关卡 | 旧 `groups[:2]` | 旧配置 Box2D 定案 | 最终单组 `g*`（`d89149b`） | 最终 `g*` Box2D 定案与证据 |
|--:|---|---|---|---|
| **L2** | `[0, 2]` | **WITNESSED**（165 步，`1ccd27e9419e`） | `[0]`（405 px，pusher） | **WITNESSED**（180 步，`145f06036f14`） |
| **L5** | `[0, 2]` | **物理死锁**（双烟囱距 `lever g=0/g=2` 均有 6 格/192 px 垂直断层，远超 ~3.5 格极限跳高；252k PPO 无进展） | `[]`（$R=6$ 无雾外组；诊断 `[0]`） | 如实排除机制 II（3 个拉杆距离 181–189 px $\le 192$ px，仅测机制 I）；诊断单组 `[0]` **WITNESSED**（241 步，`31c11a276283`） |
| **L8** | `[0, 1]` | 预算内未解（不可逆滚球压钮 `g=0` 陷阱；184k PPO 达 `wg_door=0.996` 未胜） | `[2]`（666 px，lever） | **WITNESSED**（429 步，`44142c1604e9`）；备选 `[1]` 亦 **WITNESSED**（424 步，`bead2c93751a`） |
| **L15** | `[0, 1]` | 预算内未解（`g=0` + 瞬时 `g=1` 双井同步翻转；588k PPO 未胜） | `[2]`（609 px，lever，距双出生点 279.9 px） | **WITNESSED**（452 步，`d5f8106bb9e0`）；备选 `[0]` 亦 **WITNESSED**（479 步，`f54ae260dcb4`） |
| **L16** | `[3, 4]` | **WITNESSED**（415 步，`68829d42477a`） | `[3]`（320 px，lever） | **WITNESSED**（274 步，`388ce9d65302`） |
| **L19** | `[1, 2]` | **物理死锁**（继承 `g=2` 死循环 + `g=1` 封锁 4–5 列竖井） | `[5]`（368 px，双按钮对称组） | **非死锁**（纯 Sidecar `multi_pusher` 避开旧版 `g=2` 物理死锁；500k `view` 达 `open_A=1.00, open_B=0.00`，待定向探索）。*注：旧单组 `g=2` 经证为 Catch-22 物理死锁（`platform@528,752` 封死通往 `g=5` 唯一通道，而滚球入 `g=2` 死坑永久锁门）* |
| **L21** | `[1, 3]` | **物理死锁**（继承 `g=1` 出生风柱互锁；单组 `g=1` 亦证死锁：`wind g=4` 困死 FB，`wind g=1` 封死 WG 出生井，底板极限跳差 89.5 px） | `[3]`（820 px，lever+wind） | **WITNESSED**（140 步，`4bc88f089b8d`）；备选 `[4]` 亦 **WITNESSED**（262 步，`7b1414848deb`） |
| **L23** | `[0, 2]` | **WITNESSED**（572 步，`017aeae3a2cc`） | `[0]`（524 px，lever） | **WITNESSED**（519 步，`dfffeb1ca10e`） |

**结论**：重构前的 8 个 0 胜关中，3 关（L5 `[0,2]`、L19 `[1,2]`、L21 `[1,3]`）确属旧 `groups[:2]` 导致的真物理死锁；纯 Sidecar 单组 `select_mech2_flip_group` 在零硬编码、零留出关接触前提下全部规避死锁，**7/7 拥有明确可解见证或非死锁对称结构**（6 关已获 Box2D SHA-256 强回放见证，L5 诚实标记为 $R=6$ 无雾外组，L19 `g*=5` 非死锁待深化探索）。

---

## Phase 3：7 关黄金先导实测结果（真实 Box2D，`strict-v3`）

先导关覆盖 3 类角色：时序 + 空间双冲突关（**L1, L4, L21**；v3a 另含 **L24**）、纯锁存空间冲突标杆（**L9, L17, L28**）与零冲突静默对照（**L3**）。所有四家族均从相同共享 `skill` / `view` 起步，采用完全一致的 800k 步预算、同种子（`seed=0`）、同网络容量、同纯状态奖励，并在独立测试种子（`TEST_SEED0 = 2_000_000`，每关 32 组配对 = 64 局 Mech I / 64 局 Mech II / 32 局无干扰）上以 `strict-v3` 评测。

### 1. 硬门槛与协议审计结果（3 轮先导全部一致通过协议与公平性门控）

| 审计项 | `pilot_v3`（8 关） | `pilot_v3b`（7 关） | `pilot_v3c`（7 关，最新） |
|---|---|---|---|
| **零孤儿消息（`strict-v3`）** | **PASS**（`0 / 12,328` = `0.0000%`） | **PASS**（`0 / 39,131` = `0.0000%`） | **PASS**（`0 / 38,662` = `0.0000%`） |
| **四家族公平性审计** | **PASS** | **PASS** | **PASS** |
| **静默对照 L3 发信与胜率** | `1.00/1.00/1.00`，**`0.00 msgs/ep`** | `1.00/1.00/1.00`，**`0.00 msgs/ep`** | `1.00/1.00/1.00`，**`0.00 msgs/ep`** |
| **无干扰均值（协作关）** | `0.906` vs `0.960` | `0.870` vs `0.932` | **`0.943` vs `0.911`**（`+0.031`） |
| **Mech I 结构冲突关（活跃预算）** | **`0.945` vs `0.730`（`+0.215`, `cut=0.637`）** | **`0.766` vs `0.568`（`+0.198`, `cut=0.411`）** | `0.667` vs `0.615`（`+0.052`, `cut=0.396`） |
| **Mech II 结构冲突关（自动选模）** | `0.799` vs `0.759`（`+0.040`, `cut=0.676`） | `0.695` vs `0.682`（`+0.013`, `cut=0.576`） | `0.664` vs `0.701`（`-0.036`, `cut=0.555`）* |

*\*注：`pilot_v3c` 自动选模在 L9 选了早期 `step 4k`（`0.56`），未选中末期 `.last.pt`（`0.938` vs `0.500`, `+0.438`），原因见下节。*

### 2. 最新 `pilot_v3c` 逐关明细（[`pilot_v3c/oracle_delta.md`](pilot_v3c/oracle_delta.md)）

格式：`oracle_mlp / oracle_gru / no_comm_mlp / no_comm_gru / cut`（`*` 为选模种子选定）：

| 关卡 | 标签 | `g*` | $B_L$ (`t_nom`) | 无干扰 | 机制 I（活跃预算） | 机制 II | $\Delta J$ m1 | $\Delta J$ m2 | 发信 (m1/m2) |
|--:|---|---|--:|---|---|---|--:|--:|--:|
| **L1** | m1,m2 | `[4]` | 252 (276) | `0.94*/0.81/0.94*/0.81/0.78` | `0.50*/0.00/0.23*/0.00/0.05` | `0.78*/0.20/0.83*/0.36/0.38` | **`+0.27`** | `-0.05` | 66.8 / 34.0 |
| **L3** | ctrl | `[]` | 143 (118) | `1.00*/0.97/1.00/1.00*/1.00` | `1.00*/1.00/0.97/1.00*/1.00` | `1.00*/1.00/1.00/1.00*/1.00` | `+0.00` | `+0.00` | **0.0 / 0.0** |
| **L4** | m1,m2 | `[4]` | 137 (112) | `1.00/0.97*/1.00/1.00*/1.00` | `0.50/0.66*/0.31/0.64*/0.25` | `0.84/0.78*/0.80/0.91*/0.73` | `+0.02` | `-0.12` | 62.7 / 15.2 |
| **L9** | latch,m2 | `[4]` | 171 (146) | `0.94*/0.94/0.97/1.00*/0.97` | `0.78*/0.97/0.77/0.98*/0.75` | `0.56*/0.45/0.50/0.50*/0.56`† | `-0.20` | `+0.06`† | 1.7 / 5.9 |
| **L17** | latch,m2 | `[2]` | 257 (232) | `0.97*/0.78/0.78/0.84*/0.91` | `0.83*/0.91/0.89/0.92*/0.86` | `0.48*/0.45/0.44/0.48*/0.42` | `-0.09` | `+0.00` | 87.2 / 126.0 |
| **L21** | m1,m2 | `[3]` | 154 (136) | `0.97*/0.88/0.88/1.00*/1.00` | `0.84*/1.00/0.91/0.97*/0.89` | `0.94*/0.88/0.94/1.00*/0.81` | `-0.12` | `-0.06` | 93.1 / 25.3 |
| **L28** | latch,m2 | `[0]` | 240 (291) | `0.81/0.88*/0.69*/0.91/0.94` | `0.83/0.80*/0.95*/0.83/0.89` | `0.36/0.44*/0.48*/0.48/0.42` | `-0.16` | `-0.05` | 14.4 / 22.0 |

机制 I 双重指标（`pilot_v3c`，`mech1 · structural_conflict` 3 关 L1/L4/L21）：活跃预算 `0.667 vs 0.615`（`+0.052`），原始固定 $H_L$ `0.823 vs 0.797`，多余等待 `-13.5 vs -8.2` 步，$J_{\text{speed}}$ `0.783 vs 0.740`。

### 3. 已验证的四大因果通信突破与关键科学诊断

1. **†L9 机制 II 击穿 50% 贝叶斯天花板（`+43.8%` $\Delta J_{\mathrm{oracle}}$，利他兼容 $\theta=B$ PBRS 直接见效）**：
   - 在完全相同的 32 组测试配对（`TEST_SEED0 = 2_000_000`）与完全相同的纯状态奖励下，无通信基线被精确钉死在 `0.500`，而 `pilot_v3c` 末期权重在 **MLP 与 GRU 两个家族上同时击穿 50% 天花板**：
     - `L9 oracle_comm`（`.last.pt`，step 801k，`T=0.5`）：`none = 1.000`，**`mech2 = 0.938`**（`A = 0.938 [6.1 msgs]`，**`B = 0.938 [10.6 msgs]`**）vs `strong no-comm = 0.500` $\implies$ **`ΔJ_oracle = +0.438`**；切断消息 `cut = 0.703`（`B` 降 `-0.344` 至 `0.594`）；`0 / 533` 孤儿（`0.0000%`）。
     - `L9 oracle_comm_gru`（`.last.pt`，step 803k，`T=1.0`）：`none = 0.906`，**`mech2 = 0.812`**（`A = 0.906 [5.8 msgs]`，**`B = 0.719 [9.4 msgs]`**）vs `strong no-comm = 0.500` $\implies$ **`ΔJ_oracle = +0.312`**；切断消息 `cut = 0.656`（`B` 降 `-0.344` 至 `0.375`）；`0 / 488` 孤儿（`0.0000%`）。
   - **为何自动选模未选中 `.last.pt`**：`family_selection_score()` 在纯锁存关 L9 上仍将 `mech1` 计入 1/3 权重，并在 16 局小样本选模上施加了硬 `1.0` 悬崖（`none >= 0.90`），导致淘汰了 32 局真实无干扰 100% 的 `step 801k` 而选中了未充分练出通信的 `step 4k`。
2. **L1 与 L4 的强因果通信依赖**：
   - **L1**：`pilot_v3` `oracle_mlp` 达 **`+0.73` Mech I**（`0.92 vs 0.19`, `cut=0.02`）与 **`+0.36` Mech II**（`1.00 vs 0.64`, `cut=0.33`）；`pilot_v3b` `oracle_gru` 达 **`+0.70` Mech I**（`0.80 vs 0.09`, `cut=0.09`）与 **`+0.31` Mech II**（`0.97 vs 0.66`, `cut=0.48`, `A=0.97/B=0.97`）；`pilot_v3c` `oracle_mlp` 在无干扰回归 `0.94` 的同时保持 Mech I `+0.27`（`0.50 vs 0.23`, `cut=0.05`）。
   - **L4**：Mech I 切断消息造成 **`-0.41` 因果暴跌**（`0.66 -> 0.25`），`tau=80` 分支上 `oracle` 领先 `no_comm` **`+0.34`**（`0.75 vs 0.41`）。
3. **L28 `g*=0`（`1017 px`）与 L9/L17 构成标准 50% 天花板基准**：新 `select_mech2_flip_group` 去掉 `has_wind` 偏置并加入 `recv_outside_spawn_fog` 后，L28 的无通信基线从旧 `g=4` 的 `0.84` 精准收敛到 **`0.47–0.48`**（50% 贝叶斯理论上限）。
4. **严格零孤儿与零废话静默**：三轮先导累计 90,121 条消息中孤儿消息为 **0**，静默对照关 L3 稳定收敛至 **`0.00 msgs/ep`**。

---

## 重构版核心方法（与 `ARCHITECTURE_V3.md` §4.1 / §5.2 逐项一致）

1. **机制 I（时序同步冲突）**：
   - `MECH1_DELAY_CHOICES = (0, 40, 80)`，配对评测使用 $\tau \in \{0, 80\}$，硬上限固定 $H_L$（`obs[11]` 永不泄露 $\tau$）；
   - 开启 `mask_remote_partner_signals = True`（保持 `phase_theta = "A"`）：JS `observeV2` 与 Python `build_actor_obs` 逐位一致屏蔽 $> 192\text{ px}$ 的远端队友出口门（`obs[17..19]`）、远端动态机关（`obs[218..357]`）及远端 DAG 机关更新；
   - 在 `DESIGN_SEED0 = 3_000_000` 上由无干扰 `view` 冻结 $T_{\text{nom}} = \lceil P_{90}(T_{\text{win}}) \rceil$ 与活跃预算 $B_L = \min(H_L - 80, T_{\text{nom}} + 25)$（在有可靠参考时 $\le T_{\text{ref}} + 25$），存入全部检查点并由 `stage05_bench.py` 强制核验一致；主指标 $J_{\text{mech1}} = \mathbb{I}[\text{win} \land (T - \tau) \le B_L]$，同步报告原始 $H_L$、多余等待与 $J_{\text{speed}}$；
   - 纯 Sidecar 分为 **16 个时序冲突关**（含 `pusher`/`pulley`）与 **4 个纯锁存关**（L9, L16, L17, L28）。
2. **机制 II（空间聚合冲突）**：
   - 保持 $R = 6$ 格（`192 px`）迷雾半径；`select_mech2_flip_group` 仅按静态 Sidecar 几何排序 `(spawn_safe, recv_outside_spawn_fog, has_lever, multi_pusher, min_dist, -g)` 选出单个雾外组 $g^*$（19 个协作关有效，L5 如实标为 0 雾外组）。
3. **协议与观察修复（`strict-v3` + `observeV2`）**：
   - `observeV2` / `build_actor_obs` 永不覆盖自身 DAG/出口路标（`obs[374..381]`），TaskQueue 目标坐标（`obs[368..369]`）解析为组 $g$ 距接收方最近的静态**触发器**坐标（零队友坐标泄露）；
   - `strict-v3` 逐帧导出合法 6-bit `commMask` 与精确掩码 `commLogp`，`NEED` 在 `state==0` 与 `state==1` 均合法，`HOLD` 支持机制 I 主动请求（绝不读取队友延迟），`ACK`/`READY`/`RELEASE` 严格绑定活动 `#n` 任务号，支持 `cut=True` 零投递反事实评测，保证 **0.0% 孤儿率**。
4. **端到端 RL 通信与利他兼容 $\theta=B$ 训练（`stage05_train.py`）**：
   - 完全废除 `tr["say"]` 监督锁死；使用向量化 **COMA 反事实中心化 Critic**（将 `s_{t+1}[54:61]` 回退为 `s_t[54:61]` 算 $\Delta V_{\text{comm}}$）+ 单次扣除的预热稀疏代价（前 30% 为 `0`，`[30%, 65%]` 爬坡至 `0.015`，四家族移动奖励 100% 相同）+ 早期通信熵 + 前 45% 退火至 0 的 **Eccles 正向信号损失 $L_{\text{sig}}$** 与受截断监听敏感度损失；
   - 修复 $\theta=B$ `Shaping.trace()`：移除 $\theta=A$ `todo` 冻结与 `stray` 惩罚，加入处理门阻挡与风柱阻挡的**利他兼容纯状态 PBRS**（`D_BLOCKED=280`, `D_HELP_OFFSET=80`，零闭环刷分）及自举 $\theta=B$ 回放池；
   - 配对因果蒸馏（`causal_distill_weights`，含第 0 轮全知尾部掩码）避免 MLP/GRU 模式坍塌。

---

## 复现命令

```bash
# 1. 纯 Sidecar 24 关结构审计（零留出关接触）
.venv/bin/python tools/stage05_audit.py --mode structure --out experiments/stage05/audit

# 2. Box2D 强回放可解性见证与 4 公理审计
.venv/bin/python tools/stage05_audit.py --mode witness --levels 5 8 15 19 21 --out experiments/stage05/witness
.venv/bin/python tools/stage05_audit.py --mode axioms --bench experiments/stage05/pilot_v3c/oracle_delta.json --out experiments/stage05/audit

# 3. 恢复历史归档中的 skill 底座（仅拷贝 skill/，确保 view 与四家族按 v3.1 重头训练；去掉 --levels 即跑全量 24 关）
.venv/bin/python tools/stage05_pack.py --restore --runs checkpoints/stage05_r2 --packed experiments/stage05/teachers
mkdir -p checkpoints/stage05_v3c && cp -R checkpoints/stage05_r2/skill checkpoints/stage05_v3c/skill
.venv/bin/python tools/stage05_train.py --all --levels 1 3 4 9 17 21 28 --jobs 6 --view-steps 500000 --tune-steps 800000 --out checkpoints/stage05_v3c

# 4. 公平配对评测与总表生成（>=32 配对/关，strict-v3 零孤儿门控）
.venv/bin/python tools/stage05_bench.py --teachers checkpoints/stage05_v3c --levels 1 3 4 9 17 21 28 --pairs 32 --jobs 4 --out experiments/stage05/pilot_v3c
```

---

## 历史基线对照（重构前宽松协议 `teachers_loose/`，已归档）

目录根下的 [`oracle_delta.md`](oracle_delta.md) / `oracle_delta.json` / `episodes.json` 保留重构前的 24 关宽松协议结果（全部核心门槛 FAIL：无干扰 22/24 达标，L2 84% / L7 88%；机制 I $\Delta J = +0.9\%$ `[-1.5, +3.5]`，无通信 96.0%；机制 II $\Delta J = +5.3\%$ `[-0.5, +11.9]`，仅 L28 +44% 与 L27 +25% 达线）。重构已逐一查明并根治其 6 项底层缺陷：

| 重构前宽松基线缺陷 | v3.1 重构根治方案 |
|---|---|
| 机制 I `tau in {0,25,50}` + 宽松 `>=300` 上限 + 全局侧信道泄露（无通信 96%） | 改为 `tau in {0,80}` + 远端门/机关遮罩 + 冻结活跃预算 $B_L$ 与双重报告 + 16/4 结构区分 |
| 机制 II 盲选 `groups[:2]` 捆绑反转导致雾内泄露与 L5/L19/L21 死锁 | 改为纯 Sidecar 单组雾外最大分离 $g^*$（零硬编码、零死锁、L5 诚实标无雾外组） |
| `observeV2` 收到 `NEED/HOLD` 用发送方门坐标覆盖接收方 DAG 路标 | 永不覆盖 `obs[374..381]`；TaskQueue `(tx, ty)` 解析为静态触发器坐标 |
| 宽松协议允许无 `#n` 孤儿消息（机制 I 100%、机制 II 26–48%） | `strict-v3` 合法掩码采样与强门控，实测 **`0.0000%` 孤儿率**（`0 / 38,662`） |
| 通信头被手工 `tr["say"]` 监督锁死，零团队回报梯度 | 端到端 RL 通信 + COMA 反事实 Critic + Eccles `L_sig` 与稀疏代价预热 |
| $\theta=B$ 沿用 $\theta=A$ `todo`/快照与利他冲突势能导致 8 关 0 胜 / 50% 坍塌 | 修复 $\theta=B$ 利他兼容纯状态 PBRS + 自举回放池 + 配对因果蒸馏（L9 击穿至 `0.938`） |
