# SEMA v3.1 新建 Git 仓库可复用资产盘点与迁移清单

> **目标**：在正式编码实施 Stage 0 前，以**“另起一个零历史包袱的全新 Git 仓库”**为标准，对当前仓库（`/Users/gwenlita/Documents/ai_product/Sema`）的全部文件做地毯式清点，明确**直接复用、定向改造迁入、仅抽骨架不拷原数据、彻底丢弃**四类边界，并给出新仓的模块化目录蓝图。

---

## 一、当前仓库体量与技术债全景扫描

当前目录总占用约 **`115 GB`**，其中真正高价值、可复用的核心工程与科学资产不足 **`2.5 MB`**：

| 当前目录 | 磁盘体积 | 资产性质诊断 | 新仓处置策略 |
|---|---:|---|---|
| [configs/](file:///Users/gwenlita/Documents/ai_product/Sema/configs) | `384 KB` | 32 关 `sidecars/` 地图几何与训练/留出划分极高价值；`sft/` 与 `rl/` 旧试错配置已过时 | **仅迁入 `sidecars/` 与 `gameworld/`** |
| [tools/](file:///Users/gwenlita/Documents/ai_product/Sema/tools) | `2.1 MB` | 43 个脚本平铺：含极高价值的物理/渲染/分词掩码/图搜索底座，也混有 ~15 个单人录制清洗补丁 | **去粗取精，按职责拆入 `sema/` 子包** |
| [tests/](file:///Users/gwenlita/Documents/ai_product/Sema/tests) | `1.4 MB` | 20 个单测文件：核心物理、语法、路由、遮挡、RL 算子测试写得极扎实 | **迁入并升级核心 11 个测试集，丢弃补丁单测** |
| [experiments/](file:///Users/gwenlita/Documents/ai_product/Sema/experiments) | `536 KB` | 含 `wasdmask`（证明双角色统一 W/A/D 采样 $p=0.008$）等论文可直接引用的零样本对照结论 | **仅归档保留零样本与 `wasdmask` 统计报告** |
| [docs/](file:///Users/gwenlita/Documents/ai_product/Sema/docs) | `64 KB` | 文献调研（`s³`、`TalkMesh`、`GenCoord`、`Gamer`）与历史决策 | **保留调研综述 + 放入 `v3.1` 终版架构文档** |
| `third_party/` | `283 MB` | `THUSI-Lab/GameScaling` 与 `GameWorld-Games`（含森林冰火人源码与 32 关 Tiled JSON） | **不入 Git；一键脚本克隆或本机软链接复用** |
| `results/demos/` | `12 GB` | 24 训练关 83 局人类成功局及回填机关时刻 | **仅离线抽取 `<100 KB` 机关触发偏序 DAG 骨架，100% 丢弃按键与旧截图** |
| `results/sft/` & `checkpoints/` | `95 GB` | `v1–v4`、`step1–step2d`、`rla_step2d` 旧权重与旧展开数据集 | **彻底不迁入（旧仓冷备或清理）** |
| `_local_ops/` | `73 MB` | 云端拉起脚本，**内含敏感凭证 `_local_ops/nebius/sa-credentials.json`** | **严禁拷入新仓 Git！仅挑出通用同步/BF16 导出纯逻辑脱敏重写** |

---

## 二、四级分类详细清单（精确到每个文件）

### Tier 1：零逻辑债，直接原样（或微调路径）迁入的“黄金底座”

这部分资产在前期踩过了大量浏览器 WebGL、暗关光照泄漏、Tiled 图块出血、Transformers 混合注意力缓存等深坑，**必须 100% 继承**：

1. **32 关结构化几何真值与严格留出划分**
   - [configs/sidecars/level_01.json](file:///Users/gwenlita/Documents/ai_product/Sema/configs/sidecars/level_01.json) 至 `level_32.json`：完整解析好的 `spawn`、`exits`、`par_s`、`step_cap`、`devices`（含滑门 `open_dx / open_dy`、旋转桥 `open_dtheta`、滑轮双端坐标）、`groups`、`events`、`softlocks` 以及铁律划分（**8 个零接触留出关：`10, 13, 14, 18, 22, 25, 29, 32`**）。*(注：仅移除旧单人空等挖出的 `stuck_points` 候选字段，替换为 `dag_skeleton`)*。
   - [make_sidecars.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/make_sidecars.py)、[sidecar_events.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/sidecar_events.py)（`receiver_fraction` 与 `first_steps` 机关行程连续/离散检测）、[softlock.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/softlock.py)（死局监控器 `SoftlockWatch`）。
   - [skill_metrics.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/skill_metrics.py)：从 Tiled 地图提取三类致命液池（水 `gid=6`、火 `gid=7`、毒 `gid=8`）精确像素边界及跨越/落池统计。
2. **前端无闪烁遮挡截图与随机种子钩子**
   - [page_recorder.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/page_recorder.js)：
     - `withHidden()`：隐藏队友精灵的同时**自动重绘暗关黑雾蒙版 `darknessBmd`**（封死“队友火把/水光光晕泄露坐标”的隐蔽漏洞）；
     - `OffscreenCanvas` WebWorker 异步编码：主线程 `createImageBitmap` 仅耗 **`0.1 ms`**；
     - `hookKills()`：直接拦截 `Character.kill()` 捕获精确到帧的 `dying` 时刻（比原生 `gameOver` 早 2 秒）。
   - [seed_random.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/seed_random.js)：确定性 Mulberry32 PRNG（仅需补 2 行 `getState/setState` 暴露内部整数 `s` 供快照存取）。
3. **已精确标定的视口仿射变换与镜像几何**
   - [counterfactual.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/counterfactual.py#L41) 中已实测校准的 `1248×928` 游戏像素 $\to$ `1280×720` 截图画布仿射参数 `S = 0.6955, OX = 206.0, OY = 38.0`（可直接用于 `256×256` 1:1 局部视野精准裁切！）。
   - [sema_format.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/sema_format.py#L38-L41) 的去黑边对称裁剪框 `VIEWPORT_BOX = (152, 0, 1128, 720)` 与保持顶部计时器正向可读的 `mirror_image / mirror_x`。
4. **Qwen3.5-VL 静态缓存 CUDA Graph 解码底座与本地工具**
   - [rla_decode.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/rla_decode.py)：已解决 Qwen3.5 `full_attention + linear_attention (GatedDeltaNet)` 混合层 `StaticCache` 复位与 `CUDAGraph` 捕获的精简实现（仅 84 行，直接在其上嫁接 `CCG-10` 确定性 token 块跳步填充即可）。
   - [serve_gamescaling_mps.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/serve_gamescaling_mps.py)（Mac MPS 本地调试服务）、[pack_sft.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/pack_sft.py)（数据集打包传输）、[gw_baseline_utils.py](file:///Users/gwenlita/Documents/ai_product/Sema/scripts/gw_baseline_utils.py)（本机模型权重自动发现）。
5. **无需重跑的前置论文实证结论**
   - [experiments/wasd_mask/analysis.md](file:///Users/gwenlita/Documents/ai_product/Sema/experiments/wasd_mask/analysis.md) 与 `role_swap_control/`、`zero_shot_baseline/`：支撑“双角色共享 W/A/D 模型动作空间 + 环境执行映射方向键”设计的 Fisher 精确检验（$p = 0.008$）完整报告。
   - [SEMA 调研文档](file:///Users/gwenlita/Documents/ai_product/Sema/docs/SEMA%20%E8%B0%83%E7%A0%94%EF%BC%9A%E6%B8%B8%E6%88%8F%E5%A4%9A%E6%99%BA%E8%83%BD%E4%BD%93%E9%80%9A%E4%BF%A1%E2%80%94%E2%80%94%E5%AD%A6%E5%87%BA%E6%9D%A5%E7%9A%84%20vs%20%E8%A7%84%E5%88%99%E7%BC%96%E7%A0%81.md)。

---

### Tier 2：核心骨架高价值复用、按 v3.1 定向升级的 9 个模块

| 旧仓文件 | 复用的核心资产 | 迁入新仓时的定向改造点（对齐 v3.1） |
|---|---|---|
| [fixed_clock.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/fixed_clock.js) | 虚拟 `performance.now / Date.now / rAF / setTimeout` 劫持框架 | ① `playable()` 改为 `levelStarted && !box2d.paused` 并到帧即自动锁 `manual=true`（砍掉前 7 步冻结空转与跨机漂移）；② 暴露定时器队列供 `snapshot.js` 序列化；③ 新增跳过渲染的页内 V8 批步进接口 |
| [mechanisms.js](file:///Users/gwenlita/Documents/ai_product/Sema/tools/recorder/mechanisms.js) | `s.objects` 触发器/滑轮/风扇/门实时反射读取 | ① 修复 `door1/door2` `currentFrac` 图集偏移，按各自 `_outputFrames` 导出归一化 `prog ∈ [0, 1]`；② 导出 `ended` 终局锁标志与角色 `prohibitJump / currentRunForce / grounded` 特权物理量 |
| [action_grammar.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/action_grammar.py) | 批量 GPU$\to$CPU 单次同步 `LogitsProcessor` 缓存框架 | 废除自由 6 槽 `regex`，替换为 **`CCG-10` 2-分支静态 Token Trie（O(1) 整数查表）** + `<think>` 内锁死 `@0..9,0..7` 坐标与活动队列号 `#n` 的 `SemaGrammar` |
| [sema_format.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/sema_format.py) | 单一真值渲染原则、`TaskQueue` 异步投递骨架、镜像翻转 | ① 每轮同构双图 `[Global 448×320, Ego 256×256]`（`history=1`）；② 原语升级为 `NEED / DO / HOLD / READY / RELEASE / DONE / ACK`（废除 `POS`，`HOLD` 仅发起方 `RELEASE` 可关）；③ 精简无冲突 `aim:<subgoal>@c,r` |
| [route_plan.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/route_plan.py) | **极高价值**：1400 行经实测校准的 `39×29` 图块/斜坡（`2,3` 地坡、`4,5` 顶坡）/液池/风扇/滑轮建图与最短路 | **角色转型**：不再用于给人类轨迹事后硬贴 CoT！抽离为纯几何引擎，专门提供：① 特权教师的 **`11×9` 局部静态地形网格查表**；② `DAG-PBRS` 势能函数 $\Phi(s_t)$ 的精确测地线距离 $d_{\text{DAG}}(p_i, g_i^*; s_t)$！ |
| [record_demo.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/record_demo.py) | Playwright 页面启动与事件监听骨架 | 瘦身为 Stage 0.5「复杂关 1 局采骨架」轻量工具：打通即自动提取无按键机关依赖 `dag_skeleton.json` |
| [eval_sema.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/eval_sema.py) & [eval_parallel.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/eval_parallel.py) | 多进程无头浏览器并发调度、`PolicyDown` 熔断、种子分配（修正 L7 `>504` 步种子碰撞后） | ① `ended && door1.isUp && door2.isUp` 当步即截断判胜（消灭 8 步僵尸过场）；② 挂载 `snapshot.js` 20 步环形缓冲（支撑回退 DAgger 与在线反事实评测）；③ 支持机制 I（起步私有延迟）与机制 II（渲染层远端迷雾） |
| [train_sft.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/train_sft.py) | `fp32` 主权重 + `bf16` 混合精度、禁 `cudnn_sdp`、语法掩码精确交叉熵、`Labeller` | 升级为 **$M=16$ 多轮轨迹打包（Trajectory Packing）**，消除单步滑窗重复 ViT 编码与字面 `repeat` 膨胀 |
| [rl_grpo.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/rl_grpo.py) & [train_grpo.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/train_grpo.py) | 语法掩码精确 `masked_token_logprobs`、`k3_kl`、微批低显存累积、留出关防触碰门卫 `validate_train_levels` | 升级为 `rl_ctde.py`：接入 **96 维增广 Critic $V_\phi, Q_\phi \in \mathbb{R}^{10\times 10}$ + `DAG-PBRS` + 单侧 CRN `drop` 短分叉 $\widehat{\mathrm{VoI}}_{H^*}$ + 三桶对偶自适应 KL + `Other-Play` 伙伴池** |

*(此外：[counterfactual.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/counterfactual.py)、[replay_step.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/replay_step.py)、[behavior_metrics.py](file:///Users/gwenlita/Documents/ai_product/Sema/tools/behavior_metrics.py) 合并升级为基于 `snapshot.js` 真实物理分叉的统一诊断面板 + `mech_validator.py`)*。

---

### Tier 3：仅离线抽取结构知识，不拷入新仓的数据与外部依赖

1. **从 `results/demos/`（12 GB，83 局成功录制）一次性抽取 24 训练关骨架 DAG**：
   - 写一个一次性迁移脚本读取旧仓 `results/demos/level_NN/*/steps.jsonl` + `mech_backfill.json`，只提取**机关组激活/释放/滑轮位移/进门的偏序有向图与子目标坐标框**，输出为新仓 `configs/skeletons/level_NN.json`（总体积 `< 100 KB`，纯 JSON 可直接入 Git！）；
   - **100% 舍弃**旧 `frames/`（12 GB 480p 旧分辨率图）与 `events.jsonl`（单键盘左右互搏按键流）。
2. **零拷贝共享本机大体积静态依赖**：
   - `third_party/GameScaling` 与 `GameWorld-Games`（283 MB）：新仓提供 `scripts/setup_third_party.sh`（支持自动检测旧仓 `third_party` 创建软链接或全新浅克隆，并校验 commit hash）；
   - 基础模型权重 `THUSI-Lab/GameScaling-0.8B-S3`：通过环境变量 `SEMA_BASE_MODEL` 或 HuggingFace 本地缓存读取，不复制权重文件。

---

### Tier 4：彻底断舍离、绝不带入新仓的历史包袱（共 ~15 个脚本 + 95 GB 产物）

以下模块均为修补“一人单键盘双控录像 + 缺实时机关 API + 事后强贴冲突 CoT”历史局限的临时拐杖，在 v3.1 原生 `CCG-10` 特权教师管线下**完全失去存在意义，全部留置旧仓归档**：
- **录像回填与空等清洗链**：`backfill_mechanisms.py`、`backfill_sheets.py`、`backfill_merge.py`、`idle_audit.py`、`idle_recheck.py`、`demo_keys.py`、`split_roles.py`、`check_demo.py`、`demo_report.py`、`stuck_points.py` 及 `test_backfill.py`、`test_idle_audit.py`、`test_demo_keys.py`、`test_split_roles.py`、`test_stuck_points.py`；
- **旧合成与手工规则残余**：`synth_demos.py` 中的手写 6 槽 `PlannerController`、`build_sft.py` 中的 `clean_cot_contradictions / wait_hop_weight / air_idle_weight` 补丁参数；
- **旧配置与重型产物**：`configs/sft/{v1..v4, step1..step2d, local_loop}`、`configs/rl/rla_step2d_msg.json`、`results/sft/*`（55 GB）、`checkpoints/*`（40 GB）、以及 `_local_ops/nebius/` 下硬编码的旧实验脚本与任何云端密钥文件。

---

## 三、新 Git 仓库（建议命名 `sema-v3`）清洁目录架构

告别 43 个脚本堆在一个 `tools/` 文件夹的扁平结构，新仓采用清晰的 **Python 标准包 `sema/` + 独立前端注入层 `sema/sim_js/` + 纯净配置 `configs/`** 分层架构：

```text
sema-v3/
├── README.md
├── pyproject.toml                     # 标准包管理 (uv / pip editable install, Python 3.12)
├── .gitignore                         # 严格屏蔽 third_party/, data/, checkpoints/, results/, *.safetensors, *credentials*
├── docs/
│   ├── ARCHITECTURE_V3.md             # 迁入已审批的 sema_v3_master_architecture.md (v3.1 唯一规范)
│   └── LITERATURE_SURVEY.md           # 迁入原调研综述
├── experiments/
│   └── prior_baselines/               # 迁入 zero_shot 与 wasdmask (p=0.008) 统计摘要
├── configs/
│   ├── sidecars/                      # 迁入 level_01..32.json (静态几何 + 24/8 严格划分 + softlocks)
│   ├── skeletons/                     # 从旧 demos 自动提取 + 复杂关 1 局补齐的 24 训练关无按键依赖 DAG
│   ├── gameworld/                     # 迁入官方对标任务配置
│   └── v3/                            # 全新干净配置: teacher.yaml, sft_packed.yaml, marl_ctde.yaml, eval_matrix.yaml
├── sema/
│   ├── __init__.py
│   ├── sim_js/                        # 前端注入内核 (Stage 0 核心)
│   │   ├── fixed_clock.js             # [重构] Box2D 真解冻帧对齐 + V8 40k steps/s 无渲染批步进
│   │   ├── snapshot.js                # [新建] Box2D 刚体 + 角色内部锁 + 机关 + 门 + 定时器 + PRNG 亚毫秒快照
│   │   ├── mechanisms.js              # [重构] 实时机关 + 门相对进度 door_prog ∈ [0,1] + ended 标志 + 角色物理状态
│   │   ├── page_recorder.js           # [复用+扩展] OffscreenCanvas 异步三图 + 1:1 Ego 裁切 + Regime II 远端迷雾
│   │   └── seed_random.js             # [复用+扩展] 可快照读写的确定性 PRNG
│   ├── env/                           # 环境封装与几何查询
│   │   ├── browser_env.py             # Chromium/Playwright 生命周期、终局过场即刻截断、环形快照缓冲、机制 I/II 扰动
│   │   ├── sidecars.py                # 整合原 sidecar_events.py + skill_metrics.py + softlock.py
│   │   ├── terrain_dag.py             # 提纯自 route_plan.py: 39x29 图块/斜坡/死池查表 + DAG-PBRS 测地线势能 Φ(s)
│   │   └── mech_validator.py          # [新建] 四阶机关语义验证器 (目标存在/角色归因/状态跃迁/实际穿越)
│   ├── protocol/                      # 最小动作语法与消息/视觉渲染契约 (单一真值源)
│   │   ├── ccg10.py                   # [重构自 action_grammar.py] CCG-10 2-分支 Token Trie + Jump-Ahead 跳步解码
│   │   ├── sema_grammar.py            # [新建] <think> 内坐标边界 @0..9,0..7 与活动队列号 #n 上下文敏感 DFA
│   │   ├── format.py                  # [重构自 sema_format.py] 6 同步原语 + TaskQueue + 同构 [Global, Ego] 双帧预处理
│   │   └── decode_cuda.py             # [复用+扩展自 rla_decode.py] Qwen3.5 StaticCache + CUDAGraph + Trie 跳步
│   ├── teacher/                       # Stage 0.5 原生 CCG-10 特权教师与上限审计
│   │   ├── extract_skeleton.py        # 从旧成功局 / 1 局新录提取无按键机关依赖 DAG
│   │   ├── privileged_mappo.py        # 信息屏蔽型 CTDE 特权教师训练 (驱动 V8 页内 40k steps/s 批步进)
│   │   ├── oracle_gap.py              # ΔJ_oracle = J_oracle_comm - J_strong_no_comm 收益空间测定
│   │   └── rollout_dataset.py         # 开启渲染批产 20~30 万步主轨迹 + 5k~10k 同快照反事实双胞胎
│   ├── train/                         # Stage 2 & Stage 3 VLM 训练
│   │   ├── sft_packed.py              # [重构自 train_sft.py] M=16 多轮轨迹打包 SFT + 精确分支掩码损失
│   │   ├── dagger_loop.py             # [新建] VLM 实跑 -> snapshot 回退 10~15 步 -> 原生 CCG-10 教师接管纠偏采样
│   │   ├── critic_voi.py              # [新建] 96 维增广 Critic V_φ/Q_φ + Stage 2.5 离线多窗口 VoI_H 校准
│   │   └── marl_ctde.py               # [重构自 rl_grpo.py/train_grpo.py] 解析 COMA + 单侧 CRN drop VoI_H* + 三桶 KL + Other-Play
│   └── eval/                          # 评测与顶会审计面板
│       ├── runner.py                  # [重构自 eval_sema.py + eval_parallel.py]
│       ├── counterfactual_live.py     # 基于 snapshot.js 的在线真物理分叉 ΔP / Sham-Comm / 跨种子 3x3 矩阵
│       └── serve_mps.py               # [复用] Mac Apple Silicon 本地推理服务
├── scripts/
│   ├── setup_workspace.sh             # 初始化 .venv 与 third_party (支持软链接复用本机已有环境)
│   └── record_skeleton.py             # 瘦身版单局复杂关骨架采集入口
└── tests/                             # 精简高覆盖单测集
    ├── test_snapshot_determinism.py   # Stage 0 金标准: 200 组前缀回放 vs 快照恢复 0.000px 校验
    ├── test_ccg10_and_grammar.py      # CCG-10 Qwen3.5 分词树、镜像闭合、SemaGrammar 边界/队列掩码单测
    ├── test_door_and_terminal.py      # 门相对开度归一化与双门 isUp 终局即刻截断单测
    ├── test_mech_validator.py         # 四阶机关语义验证器真/假消息判别单测
    ├── test_terrain_dag_pbrs.py       # 继承并升级原 test_route_plan / test_sidecars / test_softlock
    ├── test_format_vision.py          # 同构双帧双尺度裁剪与 TaskQueue HOLD/RELEASE 闭环单测
    └── test_voi_and_ctde_loss.py      # 继承原 test_rl_grpo 掩码 logprob 精度单测 + 新增 COMA / CRN VoI 单测
```

---

## 四、开仓初始化执行顺序（确认后即可一键执行）

1. **创建新仓目录**（例如与当前 `Sema` 同级的 `/Users/gwenlita/Documents/ai_product/Sema-v3`，完全不动旧仓任何文件与未提交改动，确保旧仓 100% 安全可随时对照）；
2. **执行 Tier 1 & Tier 3 零拷贝初始化**：
   - 初始化 Git、`.gitignore`、`pyproject.toml`；
   - 迁入 `docs/`、`configs/sidecars/`、`configs/gameworld/`、`experiments/prior_baselines/` 及 Tier 1 纯净底座代码；
   - 软链接复用 `/Users/gwenlita/Documents/ai_product/Sema/third_party` 与 `.venv`（秒级就绪，零重复占盘）；
   - 跑一次性离线提取脚本，从旧仓 `results/demos/` 抽出 24 个训练关的 `configs/skeletons/level_NN.json`（不带入一帧旧图、一个旧按键）；
3. **提交首个干净基准 Commit (`chore: bootstrap sema-v3 clean repository from reusable v1 core`)**，随即进入 **Stage 0** 开发与 `0.000 px` 快照金标准验收。
