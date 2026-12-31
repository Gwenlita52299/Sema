# strict-v3.3：正式代码交付说明（2026-12-31 UTC）

分支 `claude/strict-v33-mech2`，从 `claude/strict-v3-production` 的 d5de392 开出。规则全文见 [`docs/ARCHITECTURE_V3.md`](../../docs/ARCHITECTURE_V3.md) §4.1、§5.2。
**没有做的事**：没有重训、没有运行选关、没有打开正式测试种子、没有打开任何留出关的地图或参考路线。

## 改了什么

| 内容 | 位置 |
|---|---|
| 第 7 种消息 `REPORT`、协议 `strict-v3.3`、393 维观测 | `tools/recorder/batch_rollout.js`、`tools/strict_v3.py`、`tools/teacher_obs.py` |
| 隐藏规则 `decider-is-blind-v1`（场景字段 `hiding_rule`、`hidden`） | `tools/conflict_scenarios.py`，画面在 `tools/recorder/page_recorder.js` |
| 反转组与操作者名单 `mech2-groups-v1` | `configs/mech2_groups.json` |
| 换人漏洞的搜索结果 | `configs/mech2_swap_search.json` |
| 选关 `conflict-set-v2`（上锁） | `tools/stage05_conflict_set.py` |
| 判定：≥ 4 关，基准 max(较强不通信, 50%)，原算法并列 | `tools/stage05_bench.py` |
| 训练参数 `--mix`、`--tune-steps`、`--rounds`、`--distill-batch`、`--b-practice` | `tools/stage05_train.py` |
| 旧权重补零列 | `tools/pad_checkpoint.py`，结果在 `teachers_v33_bases/` |

训练参数的默认值是小试的：混合 20/40/40（无干扰 / 机制 I / 机制 II）、80 万步、蒸馏 18 轮 × 1 万步、θ=B 半路练习关闭。正式训练用什么值由用户定。

## 必须知道的限制

- 关数门槛 6 → 4 和基准 max(·, 50%) 是 2026-12-31（UTC）改的，**改之前看过 5 关小试的结果**；正式测试种子当时没有打开。
- `REPORT` 直接说出被藏的那一位状态。通信赢了只说明通道有用，**不能证明学会一问一答**。
- 操作者名单是用 `teachers_v31` 的 `view` 实测的。换了 `view` 要重新统计。
- 留出关没有操作者名单，怎么测还没定。代码遇到留出关会报错；只有明写 `hiding="plain-fog"` 才能按现行迷雾开局，结果里带这个标记。
- `teachers_v31` 的四家族是旧观测、旧场景训的，产数和评测都会拒绝。现在还没有可用于正式产数的教师。

## 实现时做的选择（请复核）

1. 名单外的关仍用 Sidecar 选出的反转组；没有单一操作者的组不隐藏，选关时落选。
2. 四家族、`view`、`skill` 都用 393 维输入，包括不通信家族；不通信家族的消息部分恒为 0。
3. “开”指离开原位，或风正在吹。
4. 学生说假的 REPORT 也会送达，由校验器判 `false_report`；看不见却说，判 `report_not_seen`。
5. 文字输入里常留一行 `Last report from …`，与教师观测里的“最近听到的一条”对应。
6. 出口处“不该再说话”的标签抑制，对真实的 REPORT 不适用。
7. 固定规则基线从不说 REPORT；被瞒的组也不求助。
8. 训练内部的模型选择仍包含机制 I 对局，与小试相同。静默对照关的“少说话”门槛也仍包含机制 I 局，没有放宽。
9. 选关时没搜过换人漏洞、但其余条件都通过的关，标 `unchecked`，名单不能冻结。
10. L28 除 `view` 外，换人搜索也找到漏洞（6 对中 2 对），两条都会使它落选。
11. 选关只打机制 II；机制 I 的数字只在正式报告里作描述。
12. `--b-practice` 用小试的写法，默认关闭，见文末。
13. 图像版本升为 `…/decider-is-blind-v1`，提示词约定新增消息版本；旧样本、旧模型不能与新的混用。

## 测试：删了什么、改了什么

没有跳过或禁用任何测试。下面是删掉或改了含义的断言。

| 测试 | 改动 | 原因 |
|---|---|---|
| `test_stage05_redesign::test_acceptance_on_the_frozen_levels` | 删去机制 I 的 PASS / FAIL 断言；改为机制 II 的 0、3、4 关三种情形 | 机制 I 停掉正式判定；门槛 6 → 4。机制 I 数字仍在报告里，由同一测试检查 |
| `…::test_bench_summarise_tiered_dual_fairness_and_orphan_gates` | 原来全部门槛通过；现在 ΔJ 一项为不通过，其余仍须全部通过 | 没有冻结名单时，不再用全部结构关的均值当门槛 |
| `…::test_choice_of_real_conflict_levels` | 删去 `budget_too_short`（时限不足）三条断言；改测操作者、换人、来得及三个条件 | 活跃预算只属于机制 I，选关已不含机制 I |
| `…::test_frozen_list_has_to_follow_from_its_own_numbers` | 机制 I 名单和 `budgets` 的破坏例换成机制 II 的，另加 6 例 | 冻结文件不再有机制 I 名单 |
| `test_conflict_vision_v3::test_pure_sidecar_…` | Sidecar 期望值不变，改查 `sidecar_flip_group`；另查名单后的结果 | L17、L27 由名单指定 |
| `test_conflict_vision_v3::test_level_splits_and_holdout_guard`、`test_marl_voi_v3`、`test_stage4` 的留出关部分 | 先查不写明就报错，再用 `plain-fog` 走原断言 | 留出关没有操作者名单 |
| `test_release_rule::test_orphans_and_the_cut_channel` | 玩家由 `teachers_loose` 换成随机权重 | 那批权重读 384 维 |
| 其余 | 只改维数（384 → 393、16 → 17、64 → 80）和下标（路标 374 → 383，雾标记 382 → 391，冻结标记 383 → 392） | 观测布局变了 |

新增：`tests/test_strict_v33.py`（名单、隐藏、REPORT、补零列、留出关报错、实机里操作者看不到门），以及选关锁、来得及判定、50% 基准、无手写排除等测试。

## 核对结果


全部在 24 个训练关上做，用随机、补零列或小试权重；不是正式数据。原始结果在 `experiments/train_prep/strict_v33/`。

| 核对 | 结果 | 文件 |
|---|---|---|
| 规则与 REPORT 全关，对现有生产内核 | 4 种开法 × 336 局逐字节一致 | `unchanged.json` |
| 打开，对试验版内核 | 336 局逐局一致（含 7423 条 REPORT） | 无存档，见 `unchanged.json` 同批种子 |
| `view`、`skill` 补零列 | 24 关各 192 局逐局相同；`teachers_v31` 未动 | 由 `tools/pad_checkpoint.py` 重做 |
| 内核记录对 Python 重算 | 616 局、送达 19513 条、REPORT 10370 条，差异 0；为被瞒组说话（机制 II）0；看不见却报 0 | `orphans.json` |
| 文本消息对内核 | 2889 条全同 | `text.json` |
| 实机观测对 Python 观测 | 消息、REPORT、标记 0 差；位置类只有已知的取整差 | `obs.json` |
| 泄漏（成对局，队友或 θ 不同） | 观测相同处动作遮罩 0 差；192 px 外机关 0 | `leak.json` |
| 画面 | 该藏却画出 0；该见却没画 0（只查 θ=A，且不含下节的岩石遮挡） | `drawn.json`、`pictures.json` |
| 全仓测试 | 43 个文件，0 失败。`test_message_sampling` 首轮有 1 个失败（写死 6 种消息），改为 7 种后单独重跑通过 | |
| 小规模试产 | 小试权重，L17、21、27、31：29 局留 23 局，8754 样本；逐张看过一部分样本，未见矛盾 | 标 `not_for_training`，未入库 |

机制 I 里有 933 条 HOLD 涉及被瞒的组：这种 HOLD 不看门也合法，规则允许，单独计数。

试产里操作者的决定：θ=A 的 6 局有 5 局没收到报告就操作；θ=B 的 4 局都是收到报告后不操作。样本很少，只说明当前策略像是“默认操作，听到报告才改”。

## 门缩进岩石：等用户决定

有些门打开后滑进岩石，学生画面里看不到，教师却看得到并会说 `REPORT open`。24 关 89 扇门里 14 扇几乎看不见（10 扇完全看不见），包括反转组 L15/2 和 L17/1。
要求“画面里有依据”时，来得及的报告：L15 74%，L17 0%，L21、L27、L31 100%；不加这个要求都是 100%。（`gates_in_rock.*`、`reports_seen_in_picture.py`）

**现在的正式画面没有改。** 做法 A 的原型在 `gates_in_rock_prototype/`，没有接入任何正式路径：把门以 50% 透明度画在岩石上层。

- `L15_group2.png`、`L17_group1.png`：现在 / 改后。
- 在 L15、L17 上逐个拿掉门比较改后的画面：不该看见的 1716 次，变动 0 像素（其中 32 次是在 192 px 内、只靠隐藏规则挡住）；该看见的 102 次都画出来了。
- 局限：只查了这两关的参考路线。半透明叠加作用于整层平台，关着的门与岩石重叠的边缘也会略变（L15 一例 314 像素）。

## θ=B 半路练习

默认关闭。写法直接取自 L15 小试（重训会话 77f54fc），本分支原来那版已删除。

- 开启：`--b-practice DIR`，读 `DIR/level_XX.json`。文件由 `tools/b_practice.py --level N --teachers DIR --out FILE` 做（`view` 赢下的前 8 局 θ=B），四家族用同一份。
- 作用：蒸馏段和强化段里，半路开局有一半从 θ=B 局开始。没有机制 II 冲突的关不用。
- 起点为 0、文件是别的局、或局不再能赢，都报错。
- 权重元数据写明文件名、SHA-256、起点数和比例。
- 与小试核对（L15）：全部起点、起始记忆、抽取的 48 局及其观测逐位相同；用极短训练（3 轮蒸馏 + 6000 步强化，只作核对）跑 `oracle_comm` 和 `oracle_comm_gru`，全部权重逐位相同，只有元数据字段不同。两个不通信家族没有比：小试里它们读 384 维，正式版读 393 维，初始权重就不同。脚本在 `experiments/train_prep/strict_v33/b_practice_same_as_trial/`（路径按当时的草稿目录写）。

是否启用等 L15 结果和用户决定。

启用前还要定一件事：`view` 在 32 局 θ=B 里赢不到 8 局的关做不出文件，开着 `--b-practice` 时这种关会报错、训不了。建议事先写死：这种关四家族一律不用半路练习，并列在报告里。现在没有实现。

## 复核后补的（2026-12-31 UTC）

重训会话复核 e5bab87，没有发现规则或判定错误（报告在 `claude/stage05-diagnose-hidden-comm` 的 86af77a，`review_v33/REVIEW.md`）。按它的 4 条和协调会话的要求补了：

1. **选关种子只开一次**：第一局之前写 `experiments/stage05/selection_seeds_opened.json`（种子段、提交号、时间、全部权重 SHA-256）。已有记录就拒绝；中断后只能用 `--resume` 在同一提交、同一权重上重复同样的局。正式测试用同一个函数。正式测试还要求这份记录已提交、已完成、与名单文件对得上。
   限制：记录没提交前若被人手工删掉，代码查不出来。所以开封后应立即提交。
2. **四家族训练方式必须相同**：比较场景比例、蒸馏量、半路练习（文件、SHA-256、起点数、比例）、是否半路开局、种子、步数。不一致时，选关和正式测试在开封之前就拒绝；报告里的公平检查也不通过。
3. **半路练习起点为 0 时报错**。
4. **“来得及”至少要 29 对可比**（`MIN_COMPARABLE`，**待定，须由用户同意**），不足就写“不下结论”，该关不入选；结果里报出对子数。
   理由：真实比例若只有 90%，29 对全部来得及的概率是 0.9^29 ≈ 4.7%；少于 29 对，即使全部来得及也说明不了达到 90%。它只排除这种情况：刚好 29 对时 27 对来得及就能过，那并不证明真实比例达到 90%。
   这个数是看过诊断种子的对子数之后定的：64 对里可比的，五个试验关是 L15 58、L17 63、L21 63、L27 59、L31 55，另外量过的 L9 59、L23 53、L28 44。正式选关是 128 对。它只会让关落选，不会多放关进来；按这些数，不改变已知各关的结果。

复核 1669ca0：4 处都补对，没有发现代码错误。该提交的全仓测试：44 个文件，0 失败。
