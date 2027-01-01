# 正式测试的报告工具（测试前写好）

正式种子 1_500_000_000 没有打开；以下都只在彩排数据（旧权重、诊断种子）上试过。

- `report.py REPO [TALK.json]`：只从已提交的 `oracle_delta.json`、`conflict_set.json`、`conflict_set_channel.json` 生成中文报告，不做任何挑选。
- `talk33.py`：换话对照，在诊断种子 1_299_502_000 上另打，只作描述。用小试权重重打 6400 局，与小试记录的胜负、结局、步数逐局相同。正式测试打完之后才用新权重跑。
- `recheck.py DIR notrial`：不用 `stage05_bench.py` 的汇总，从 `episodes.json` 另算 ΔJ、基准、自助区间和合格教师列。
