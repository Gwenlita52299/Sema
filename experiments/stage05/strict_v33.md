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
12. `--b-practice` 是通用开关：从 `view` 赢下的 θ=B 局中途开始练。重训会话若定了别的做法，以它为准。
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

