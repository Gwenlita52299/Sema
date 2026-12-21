# SEMA 调研：游戏多智能体通信——学出来的 vs 规则编码

Nov 29, 2026 · @Gwenlita

## TL;DR

- **"能不能学出通信"已经不是卡点。** 2026 年已有多篇工作在 0.6B～0.8B 小模型上用 GRPO 学出了有效通信（s³、TalkMesh、GenCoord）。卡点转移到三件事：等算力下是否真比不通信/单体强、换队友后是否还能用、学出的语言是否还读得懂。
- **学出来的 vs 规则编码各有明确优势。** 学出来的赢在效率、时机把握和规模外推；规则赢在跨队友兼容、可解释和零训练成本。最新趋势是混合：消息格式固定，"何时说、说什么"靠学。
- **米哈游公开产出集中在单智能体视觉-键鼠模型（GameScaling、Gamer）**，截至 2026-11-29 未找到其公开的 agent 间通信工作。多智能体相关只有 2023 年与复旦合作的综述，以及 Anuttacon 系的社会模拟 Agentopia，都不是任务协作通信。这是 SEMA 的空白点。
- **SEMA 的定位：** 在"视觉键鼠 agent + 异构协作 + 信息不对称"的设定下，系统比较三种协议来源（人写、prompt 优化、RL 学习），重点测交叉配合与鲁棒性，而不只是自博弈成功率。

## 一、通信协作是否已不是卡点

结论：小模型用 RL 学会通信已经可以复现，不再是主要卡点。但"值不值、能不能泛化、读不读得懂"仍未解决，而且实时视觉键鼠 agent 上的通信训练我没找到公开工作。

### 关键工作

| 工作 | 设定 | 通信方式 | 关键结果 | 对 SEMA 的意义 |
| --- | --- | --- | --- | --- |
| [s³](https://arxiv.org/abs/2611.08615)（2026-11）/ [HF 博客](https://huggingface.co/blog/training-swarms) | Qwen3-0.6B 共享权重 ×4，信息聚合任务 | 自由文本私信/广播工具，团队共享 advantage | 训练成功率 6.56%→82.34%；测试时 agent 数翻倍、预算对齐，协调任务解出数是最强基线的 25 倍以上；比 best-of-N 最多高 9.4 个点 | 可直接复用的配方；**未与人为协议对比** |
| [TalkMesh](https://arxiv.org/abs/2609.30578)（2026-09） | 小模型网状结构；数学、具身协调、交通信号 | GRPO 训练"说什么提示"的 talk policy | Qwen3.5-0.8B GSM8K 0.568→0.705；发现当 agent 自己看不到所需信息、而队友看得到时，消息最有用 | 佐证"信息不对称"是必要条件 |
| [GenCoord](https://arxiv.org/abs/2608.22055)（2026-08） | Minecraft，各持私有任务信息 | 可执行承诺（Short DSL），分工本身就是消息 | 训练后的 0.8B 与自由文本成功率持平，承诺时间中位数降 68.2%；同字段 JSON 几乎和自由文本一样长 | "结构固定 + 内容学习"的混合路线 |
| [Gated Coordination](https://arxiv.org/abs/2604.18975)（2026-04） | Minecraft 长时程建造 | 按代价门控是否发起通信 | 比默认多说的基线完成度更高、无效上报更少 | 多说不等于好；但门控是手写的 |
| [LMAC](https://arxiv.org/abs/2605.18077)（2026-05） | 传统 MARL 基准 | LLM 根据任务描述设计协议 | 利用 LLM 推理推断各 agent 该交换什么 | "LLM 设计协议"是人写与 RL 之间的中间条件 |
| [Collab-Overcooked](https://github.com/YusaeMeow/Collab-Overcooked)（EMNLP 2025） | Overcooked 改版，30 个任务 | 自然语言 | 资源隔离 + 非对称知识，部分任务强制协作；指出多数 benchmark 允许单人完成 | 环境设计可直接借鉴 |
| [LLM-Coordination](https://www.alphaxiv.org/abs/2310.03903)（NAACL Findings 2025） | Overcooked、Hanabi | 提示词 LLM，不训练 | GPT-4-turbo 在 Overcooked 自博弈中持平或超过 RL；换队友时 LLM 稳定，RL agent 退化 | 预训练语言先验自带兼容性 |
| [MECoBench](https://arxiv.org/abs/2606.31966)（2026-06） | 多模态具身协作 | 多种协作模式 | 协作并非总有帮助，取决于收益能否抵消协调复杂度；通信是收益的核心 | 多模态场景的反例提醒 |

经典 MARL 通信（DIAL/RIAL、CommNet、TarMAC 等）的脉络见 [Five Ws 综述](https://arxiv.org/abs/2602.11583)：从手写协议走向端到端学习，但学出的协议往往任务专用、难以解释。

### 仍未解决的四个问题

1. **等算力下的收益未证实。** 博客自己承认任务单人不可解，没测相同 token 预算下的收益。[Tran & Kiela](https://arxiv.org/abs/2604.02460) 发现在相同思考 token 预算下，单 agent 在多跳推理上持平或超过多 agent。
2. **换队友就崩。** 自博弈容易形成高度专门化的约定，与没一起训练过的队友配合时失效（[Other-Play](https://arxiv.org/abs/2003.02979)，Hanabi 上 SAD 自己配合好，但和其他 SAD 互配失败）。
3. **语言漂移。** 只为沟通成功训练的 agent 会快速偏离人能读懂的协议，即使初始化自自然语言（[综述](https://arxiv.org/abs/2308.02541)、[Lee et al.](https://arxiv.org/abs/1909.04499)）。
4. **实时视觉键鼠 agent 上没人做过。** 上述 LLM 通信训练多是文本/回合制；GenCoord 虽在 Minecraft，但通信在技能层 DSL。我没找到在帧→键鼠的 VLA 模型上训练 agent 间通信的公开工作。

## 二、训练出的通信 vs 规则编码

结论：学出来的协议在"和自己配合"时更省更准，规则协议在"和别人配合"以及需要审计时更可靠。两者不是二选一，近期工作多走混合路线。

| 维度 | 学出来的协议 | 规则编码协议 | 证据 |
| --- | --- | --- | --- |
| 自博弈下的效率 | **优**：直接对任务奖励和 token 成本优化 | 受设计者预见限制 | s³ 每队生成 token 降约 37.4%；GenCoord 承诺时间降 68.2% |
| 何时说、说多少 | **优**：可学会先单干再共享 | 常见做法是遇到异常就说，引入噪声 | s³ 由 agent 自己决定工作多久、何时分享；Gated Coordination 显示默认多说有害 |
| 规模外推 | **优**：s³ 在训练两倍 agent 数下仍有效 | 需为新规模重新设计 | [s³](https://arxiv.org/abs/2611.08615) |
| 跨队友 / 人类兼容 | 劣：易形成私有约定 | **优**：双方按同一份协议就能配 | [Other-Play](https://arxiv.org/abs/2003.02979)；[SRPO](https://arxiv.org/abs/2602.21515) 指出 Hanabi 中私有协议对新队友失效 |
| 可解释 / 可审计 | 劣：语言漂移，甚至隐写 | **优**：字段含义固定 | 漂移研究；[2605.31170](https://arxiv.org/abs/2605.31170) 观察到在自然语言中嵌入隐藏信息的隐写协议 |
| 对抗/异常队友 | 双刃剑：可训练防御，也可被投毒 | 可验证，但不会自适应 | TalkMesh 串谋攻击下多数投票降到 0.000，带防御的网状结构保留 0.507 |
| 开发与算力成本 | 需环境 + RL 算力 | **优**：零训练，但每个游戏/关卡要手写 | 博客复现约 5 小时、约 50 美元（文本、两张 H200） |
| 延迟 | 可压到很短 | 结构化不等于短 | GenCoord：同字段 JSON 长度和延迟接近自由文本，成本来自生成文本的量 |

**混合路线是当前主流。** GenCoord 固定消息语法、学习分工；LMAC 让 LLM 设计协议内容；Gated Coordination 把"要不要说"变成一个决策。SEMA 应把混合协议作为独立条件，而不只比两个极端。

## 三、米哈游相关游戏 agent 产出

结论：米哈游（崩坏 AI 研发团队）的公开路线是"单智能体视觉-键鼠基座模型"，从持续预训练走到多轮 RL；截至 2026-11-29 未见公开的 agent 间通信或协作训练工作。

| 产出 | 时间 | 内容 | 多智能体 / 通信 |
| --- | --- | --- | --- |
| [Gamer](https://arxiv.org/abs/2611.18397)（[代码](https://github.com/RainBowLuoCS/Gamer)、[主页](https://mihoyo-gamer.github.io/)） | 2026-11 | 作者称由米哈游崩坏 AI 研发团队开发。纯截图输入，键鼠输出；持续预训练 + 稀疏思考指令微调 + 多轮 RL（TA-GRPO）；作者称可处理《崩坏：星穹铁道》主线 95% 以上挑战 | 单智能体；"同时服务多个游戏环境"是推理基建，不是 agent 间协作 |
| [GameScaling](https://arxiv.org/abs/2610.28698)（[权重](https://huggingface.co/THUSI-Lab/GameScaling)） | 2026-10 | 米哈游崩坏 AI 研究者与高校合作（[TechNode](https://technode.com/2026-10-23/mihoyo-team-open-sources-gamescaling-models-that-control-games-through-keyboard-and-mouse-actions/)）。Qwen3.5 0.8B～27B，120 组配置研究模型大小、数据量、数据多样性；作者承认模仿学习有上限，需要持续预训练之外的训练阶段 | 单智能体；模型卡未提多智能体或合作；无训练代码 |
| [《The Rise and Potential of LLM Based Agents》](https://arxiv.org/abs/2309.07864) | 2023-09 | 与复旦 NLP 组合作的 86 页综述 | 论述了单智能体、多智能体和人机协同三类场景；综述层面 |
| [Agentopia](https://arxiv.org/abs/2606.07513)（[代码](https://github.com/Neph0s/Agentopia)） | 2026-06 | **不是米哈游本身**：署名单位无 Anuttacon，但多位作者曾在/仍在蔡浩宇创立的 Anuttacon。100 个 agent 模拟 10 年，用 life reward 做拒绝采样训练；角色扮演基准 +15.6% | 多智能体对话，但是社会模拟，不是任务协作通信；一次运行耗 137 亿 token |

几个观察：

- **GameScaling 和 Gamer 是同一条线。** 两篇作者都有 Kuan Zhang、Run Luo，路线是"规模化持续预训练（GameScaling）→ 多轮 RL 产品化（Gamer）"。
- **多轮 RL 在键鼠 VLA 上已可行。** Gamer 的 TA-GRPO 针对有限上下文、rollout 误差累积和稀疏奖励，正是 SEMA Phase 2 会遇到的问题。其仓库是否含 RL 训练代码尚未核实。
- **通信和协作是他们公开工作里的空白。** SEMA 与这条路线互补：在他们的单 agent 基座上加通信通道并训练协作。
- Anuttacon 方面，据 2026-07 报道，多个项目暂停，蔡浩宇领英更新为独立大模型与智能体开发者（[量子位/36氪](https://www.36kr.com/p/3919218516209032)）。

## 四、项目背景

SEMA 要回答的是：在异构双人协作游戏里，给视觉键鼠 agent 训练出的通信机制，相比人写协议在哪些条件下更好、哪些条件下更差。

### 动机

- 文本场景已经证明小模型能学会通信（s³），但没和人写协议比，也没测等预算收益。
- 游戏场景已有强的单 agent 视觉键鼠基座（GameScaling、Gamer），但都是单人。
- 两者的交叉点没有公开工作：实时、部分可观测、角色异构的协作通信。森林冰火人的异构角色（火只过火、水只过水）天然制造分工需求。

### 研究问题

1. **RQ1**：只给团队奖励，视觉键鼠 agent 能否学出有信息量的通信（通过因果干预检验，而不是只看消息数）？
2. **RQ2**：与人写、LLM/prompt 优化设计、混合协议相比，它在自博弈、交叉配合、消息噪声下分别表现如何？
3. **RQ3**：信息不对称程度变化时，学习协议的优势如何变化？

### 卡点

| 卡点 | 为什么卡 | 应对 |
| --- | --- | --- |
| 原版游戏几乎不需要通信 | 全屏共享视角，双方都看得到全图，通信只在"何时一起动"上有用 | 自建环境，加局部视野、私有信息（只一方知道哪个按钮开哪扇门）、时序耦合机关，并做成可调变量 |
| GameScaling 没有通信通道 | 输入是帧 + 动作历史，输出 200ms 键鼠动作块 | 在 `<think>` 与动作之间加 `<msg>`，注入队友下一轮 prompt |
| 没有训练代码 | GameScaling 仓库无训练代码 | 先用文本版验证（复用 TRL 的 s³ 示例）；核实 Gamer 是否开放 TA-GRPO |
| 长时程、稀疏奖励 | 一关几百到上千个动作块，只给团队结果奖励时信用分配极难 | 回合制步进（思考时游戏暂停）；中间里程碑奖励（宝石、按钮、到门）；短关卡课程 |
| 算力 | 本地 M5 24GB 只够推理和调试；带图像的 VLA RL 比文本贵得多，开销尚未估算 | 训练租卡；先用文本版把负结果提前暴露 |
| 评测陷阱 | 消息数上升不等于传递了信息；交叉配合需要多个独立种子，成本成倍 | 消息清空/互换的因果干预；至少 3 个种子做交叉配合矩阵 |
| 奖励钻空子 | agent 可能绕开消息通道，用动作时序等隐式信号传信息 | 把隐式通信当作观察对象记录，而不是 bug |

### 目标与交付物

- 一个开源的精简版森林冰火人环境：PettingZoo 并行接口，同时支持图像和文本观测，信息不对称可调。
- 一组可复现的对照条件：无通信、共享视角上界、人写结构化协议、prompt 自由文本、prompt 优化发现的协议（接 Agon）、RL 自由文本、RL 离散符号、混合协议。
- 一份结果报告：成功率、步数、每次成功的 token 数、交叉配合矩阵、消息丢失/延迟/加噪下的表现、新关卡泛化、因果干预。

### 预期效果（可证伪假设）

- **H1**：自博弈下，RL 协议的成功率不低于人写协议，而每次成功的 token 更少。
- **H2**：交叉配合和消息加噪下，人写协议更稳；除非训练时引入队友多样性（如 Other-Play 式打乱）。
- **H3**：信息不对称越强，RL 协议相对人写协议的优势越大。
- **H4**：混合协议同时拿到两边大部分优势。

如果结果是负的（学出的不如人写），也有发表价值：它和 Tran & Kiela 的等预算结论形成具身场景的对照。

### 为什么要通过训练

1. **人写协议不能跨世界复用。** GameScaling/Gamer 的目标是跨游戏的通用 agent；每个游戏、每类机关都手写协议，成本随世界数线性增长。
2. **"何时说、省略什么"很难手写。** 实时场景里多说会引入噪声（Gated Coordination），RL 可以直接对任务结果和通信成本做权衡。
3. **只靠 prompt 对话太贵太慢。** GenCoord 中提示词对话产生 2.8 倍输出 token；200ms 一步的控制容不下长对话，训练可以把消息压短。
4. **协作不在预训练分布里。** GameScaling 的数据是单人游戏录像，作者自己也说需要持续预训练之外的训练阶段。
5. **训练不是前提，而是被检验的对象。** 项目的价值在对比；所以 prompt 优化和人写协议都保留为对照，训练赢了才算数。

## 五、下一步与开放问题

1. **Phase 0 环境**：精简版森林冰火人，局部视野 / 私有信息 / 时序耦合三个开关，图像 + ASCII 双观测。本地完成。
2. **Phase 1 文本验证**：改 TRL `async_grpo_s3_aggregation`，Qwen3-0.6B，跑全部对照条件，每个 RL 条件 3 个种子做交叉配合。租卡训练。
3. **核实 Gamer 仓库**：是否开放 TA-GRPO 与 Streaming-vLLM，决定 Phase 2 用 GameScaling 还是 Gamer 做底座。
4. **Phase 2 视觉版**：加 `<msg>` 段，回合制步进，LoRA + GRPO，里程碑奖励。
5. **Phase 3**：用 Agon 的"外部 agent 自改 prompt"演化协议，作为不改权重的学习条件。

开放问题：

- 租卡预算上限是多少？这决定 Phase 2 能跑几个条件、几个种子。
- 是否要加人类玩家对照（人与 agent 搭档）？这是最有说服力的交叉配合测试，但成本最高。
- 是否只用自建环境，还是同时在 Collab-Overcooked 上跑一个外部可比的结果？

## 参考文献

- [Swarms, Flocks, Gangs（HF 博客）](https://huggingface.co/blog/training-swarms)
- [s³: Simple Scaling of Swarms via Cooperative Multi-agent RL](https://arxiv.org/abs/2611.08615)
- [TalkMesh: RL of Communication in a Mesh of Small Language Models](https://arxiv.org/abs/2609.30578)
- [GenCoord: Executable Commitments for Embodied LLM Agents](https://arxiv.org/abs/2608.22055)
- [Gated Coordination for Multi-Agent Collaboration in Minecraft](https://arxiv.org/abs/2604.18975)
- [LMAC: LLM-Guided Communication for Cooperative MARL](https://arxiv.org/abs/2605.18077)
- [Collab-Overcooked](https://arxiv.org/abs/2502.20073)
- [LLM-Coordination](https://www.alphaxiv.org/abs/2310.03903)
- [MECoBench](https://arxiv.org/abs/2606.31966)
- [Single-Agent LLMs Outperform Multi-Agent Systems Under Equal Thinking Budgets](https://arxiv.org/abs/2604.02460)
- ["Other-Play" for Zero-Shot Coordination](https://arxiv.org/abs/2003.02979)
- [SRPO: Training Generalizable Collaborative Agents via Strategic Risk Aversion](https://arxiv.org/abs/2602.21515)
- [The Five Ws of Multi-Agent Communication（综述）](https://arxiv.org/abs/2602.11583)
- [Towards More Human-like AI Communication（涌现通信综述）](https://arxiv.org/abs/2308.02541)
- [Countering Language Drift via Visual Grounding](https://arxiv.org/abs/1909.04499)
- [Beyond tokens: latent communication 综述](https://arxiv.org/abs/2606.05711)
- [Gamer（米哈游崩坏 AI）](https://arxiv.org/abs/2611.18397)
- [Scaling in Games / GameScaling](https://arxiv.org/abs/2610.28698)、[模型卡](https://huggingface.co/THUSI-Lab/GameScaling)
- [The Rise and Potential of LLM Based Agents](https://arxiv.org/abs/2309.07864)
- [Agentopia](https://arxiv.org/abs/2606.07513)
- [量子位：米哈游蔡浩宇 AI 创业生变](https://www.36kr.com/p/3919218516209032)
