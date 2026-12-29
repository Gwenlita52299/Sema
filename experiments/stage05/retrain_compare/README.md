# 四家族重训：新旧对照

`compare.md` / `compare.json` 由 `compare.py` 从训练记录生成，24 关 × 4 家族，96 段，两边都齐。
旧：`teachers_v31_old_waypoints/`（旧路标记忆规则）。新：`teachers_v31/`（own-sight-v3.1，L8 另用球路标）。

- 每段一个种子，新旧差别不能都算作修正的效果。
- 表里含通信家族成绩。决定选关规则时请先看 `../conflict_rules/`，那张表不含。
- 四家族每关的环境步数上限、种子和活跃预算相同。学习步数按数据量不同，合计（蒸馏 / PPO）：
  no_comm_mlp 21746 / 258259，no_comm_gru 43492 / 176729，oracle_comm 21746 / 248173，oracle_comm_gru 43492 / 170939。
