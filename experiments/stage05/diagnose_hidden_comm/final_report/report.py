"""The Chinese report of the final test, from the committed files alone; every number in it is in them.
  python report.py REPO [TALK.json] > REPORT.md        REPO/experiments/stage05 holds oracle_delta.json, conflict_set*.json
Written before the final test, tried on the rehearsal. Chooses nothing and leaves nothing out."""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1]) / "experiments/stage05"
rep, S, C = (json.loads((D / f).read_text()) for f in ("oracle_delta.json", "conflict_set.json", "conflict_set_channel.json"))
talk = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else None
R, rows, G, real = rep["real_conflict"]["mech2"], rep["rows"], rep["gates"], rep["opened"]
NAME = {"oracle_comm": "通信 MLP", "oracle_comm_gru": "通信 GRU", "no_comm_mlp": "不通信 MLP", "no_comm_gru": "不通信 GRU"}
FAM = tuple(NAME)
pc, pp = (lambda x: f"{100 * x:.1f}"), (lambda x: f"{100 * x:+.1f}")
ok = lambda b: "过" if b else "**不过**"  # noqa: E731
by, out = {r["level"]: r for r in rows}, []
p = out.append

p(f"# Stage 0.5 正式测试（strict-v3.3）：{ {'PASS': 'ΔJ 门槛通过', 'FAIL': 'ΔJ 门槛不通过'}.get(R['result'], '场景不足') }\n")
p(f"种子 {rep['seed0']} 起，24 个训练关，每关每机制 {real['pairs']} 对，无干扰 {real['pairs']} 局。开封 {real['opened']}，提交 `{real['commit'][:7]}`；中断后续跑 {len(real['resumed'])} 次；"
  f"报告重做 {len(real.get('reports', []))} 次。只打了一次，没有剔除任何关。\n")
p("## 1. ΔJ 判定（只判机制 II，名单在选关种子上冻结）\n")
p("| 条件 | 要求 | 结果 | |\n|---|---|--:|---|")
p(f"| 关数 | ≥ {R['min_levels']} | {len(R['levels'])} | {ok(len(R['levels']) >= R['min_levels'])} |")
p(f"| 平均 ΔJ | ≥ +25.0 | {pp(R['delta'])} | {ok(R['delta'] >= .25)} |")
p(f"| 层级自助法 95% 下限 | > 0 | {pp(R['ci95'][0])}（上限 {pp(R['ci95'][1])}） | {ok(R['ci95'][0] > 0)} |\n")
p("| 关 | 通信代表 | 通信 | 较强不通信 | 不通信 | 基准 max(不通信, 50) | ΔJ | 不设 50 时 | 两名教师无干扰都 ≥90% | 断信 |\n|--:|---|--:|---|--:|--:|--:|--:|---|--:|")
for lv, x in R["per_level"].items():
    m = by[int(lv)]["mech2"]
    p(f"| {lv} | {NAME[x['oracle']]} | {pc(x['comm_wins'])} | {NAME[x['strong_no_comm']]} | {pc(x['no_comm_wins'])} | {pc(max(.5, x['no_comm_wins']))} | {pp(x['delta'])} | {pp(x['plain_delta'])} | {'是' if x['qualified'] else '否'} | {pc(m['cut'])} |")
q, pl = R["qualified"], R["plain"]
p(f"\n- 只算合格教师的关（不判定）：{len(q['levels'])} 关 {q['levels']}" + (f"，ΔJ {pp(q['delta'])}，区间 [{pp(q['ci95'][0])}, {pp(q['ci95'][1])}]。" if q["levels"] else "。"))
p(f"- 不设 50% 基准的旧算法（不判定）：{pp(pl['delta'])}，区间 [{pp(pl['ci95'][0])}, {pp(pl['ci95'][1])}]。")
p("- 两方获胜用时（步）：" + "；".join(f"L{lv} 通信 A {f(a['A'])} / B {f(a['B'])}，不通信 A {f(b['A'])} / B {f(b['B'])}" for f in (lambda v: "—" if v is None else f"{v:.0f}",)
                              for lv in R["levels"] for a, b in [(by[lv]["mech2"]["steps_won"]["oracle"], by[lv]["mech2"]["steps_won"]["strong_no_comm"])]) + "。")
if talk:
    p(f"\n### 换话对照（诊断种子 {talk['seed0']} 起，每关 {talk['pairs']} 对；测试后另打，只作描述）\n")
    p("| 关 | 正常 | 断信 | 开关对调 | 换成同一分支的话 | 换成另一分支的话 |\n|--:|--:|--:|--:|--:|--:|")
    for lv, x in talk["levels"].items():
        p(f"| {lv} | " + " | ".join(pc(x["win_rate"][c]) for c in ("normal", "muted", "flipped", "speech_same", "speech_other")) + " |")
p("\n## 2. Stage 0.5 其他门槛\n\n| 门槛 | 结果 |\n|---|---|")
names = {"teacher wins": "每个训练关无干扰 ≥90%（入选通信教师）", "teacher mean": "无干扰平均 ≥90%", "levels 1-8": "L1–L8 都 ≥90%", "Delta J": "ΔJ（见上）",
         "Zero orphan": "孤儿消息 0", "Equal family": "四家族训练预算与种子相同", "Silent controls": "静默对照 ≤0.5 条/局"}
for k, v in G.items():
    p(f"| {next(n for s, n in names.items() if k.startswith(s))} | {ok(v)} |")
o, sm = rep["orphan_audit"], rep["summary"]
p(f"\n- 孤儿消息 {o['orphan_msgs']} / {o['total_msgs']}。静默对照每局消息：" + "、".join(f"{n} {sm[f'{m} | controls']['msgs']:.2f}" for m, n in (("none", "无干扰"), ("mech1", "机制 I"), ("mech2", "机制 II"))) + "。")
p(f"- 公平检查：{'没有发现不同' if rep['fairness']['fair'] else '；'.join(rep['fairness']['issues'])}。环境步数相同；实际梯度步数：" + "、".join(f"{NAME[f]} {n}" for f, n in rep["fairness"]["ppo_grad_steps"].items()) + "。")
p(f"- 入选通信教师无干扰 ≥90% 的关：{len(rep['solved_nominal'])} / 24；L1–L8 没过的：{[lv for lv in range(1, 9) if lv not in rep['solved_nominal']] or '无'}。")
p("\n## 3. 24 关逐关胜率（%）\n\n`*` = 判定或模型选择定下的代表。“不用于产数” = 该教师无干扰 <90%。\n")
p("| 关 | " + " | ".join(f"无干扰 {NAME[f]}" for f in FAM) + " | 不用于产数 | " + " | ".join(f"机制 II {NAME[f]}" for f in FAM) + " |\n|--:|" + "--:|" * 4 + "---|" + "--:|" * 4)
for r in rows:
    c = lambda m: " | ".join(pc(r[m][f]) + ("*" if f in (r[m]["oracle_family"], r[m]["strong_family"]) else "") for f in FAM)  # noqa: E731
    bad = rep["not_for_production"].get(str(r["level"]), {})
    p(f"| {r['level']} | {c('none')} | {'、'.join(NAME[f] for f in bad) or '—'} | {c('mech2')} |")
p("\n## 4. 机制 I（只描述，没有门槛）\n\n| 关 | B_L | 时限不足 | 通信（活跃） | 不通信（活跃） | 通信（固定 H） | 不通信（固定 H） | 断信（活跃） |\n|--:|--:|---|--:|--:|--:|--:|--:|")
for r in rows:
    m = r["mech1"]
    p(f"| {r['level']} | {r['active_budget']} | {'是' if r['budget_too_short'] else ''} | {pc(m['best_oracle'])} | {pc(m['strong'])} | {pc(m['raw_oracle'])} | {pc(m['raw_strong'])} | {pc(m['cut'])} |")
p("\n## 5. 分组汇总（不判定）\n\n| 组 | 关数 | 通信 | 不通信 | ΔJ | 95% 区间 | 断信 | 消息/局 |\n|---|--:|--:|--:|--:|---|--:|--:|")
for k, s in sm.items():
    p(f"| {k.replace(' | ', ' · ')} | {s['levels']} | {pc(s['oracle'])} | {pc(s['strong_no_comm'])} | {pp(s['delta'])} | [{pp(s['ci95'][0])}, {pp(s['ci95'][1])}] | {pc(s['cut'])} | {s['msgs']:.1f} |")
p("\n## 6. 选关（1_400_000_000 起，每关 128 对，一次）\n\n| 关 | view A / B | 较强不通信 | 来得及 | 入选 | 没入选的原因 |\n|--:|---|--:|--:|---|---|")
why = (("未解出", "view 未达 90%"), ("来得及不下结论", "可比对数不足"), ("来不及", "消息来不及"), ("no single", "没有单一操作者"), ("the other character", "换人漏洞"), ("no_comm", "不通信 >70%"))
for lv, x in S["levels"]["mech2"].items():
    p(f"| {lv} | {pc(x['view'][0])} / {pc(x['view'][1])} | {pc(x['no_comm'][x['strong_no_comm']])} | {'—' if x['in_time'] is None else pc(x['in_time'])} | {'是' if x['in_set'] else ''} | "
      + "；".join(next(n for s, n in why if w.startswith(s)) for w in x["why_not"]) + " |")
p("""
## 7. 读这些数字时要知道的

- 关数门槛（6 改 4）和基准 max(不通信, 50%) 是看过 5 关小试后改的；“至少 29 对可比”是看过诊断数据后定的。两者都在打开正式种子之前，由用户同意。
- θ=B 的训练势能是看到先导结果后改的；L8 的球路标是看到结果后改的。
- 四家族各只有 1 个训练种子，没有加、没有挑；`view` 是每关 3 个种子择优。
- 不通信教师胜率低，只说明在这个训练预算下没学会，不证明不通信就做不到。换人搜索“没找到”只指在搜索上限内；L4、L15、L17、L23 和 L28 的两组，同样的搜索连平常的操作者也没搜成（对照为 0），所以这几关的“没找到”说服力弱；入选的 L15、L17 在内。
- 50/25/25 是抽签比例，不是步数比例。长关 L15、L16、L23 的强化步数是其他关的 3 倍，四家族相同。
- 断信只作辅助：它也打乱了教师习惯的输入，不等于不通信的对手。
- L16、L28 因换人漏洞不在名单里（L28 的 `view` 也未达 90%）；L30 没法搜。L19、L30 的 θ=B `view` 解不出，原因未证明，不写“不可解”。""")
print("\n".join(out))
