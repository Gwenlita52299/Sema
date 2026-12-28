#!/usr/bin/env bash
# The commit both machines retrain from. Run only after the user has approved the retraining; it commits here and pushes nothing.
#   git fetch origin && git switch -c <claude/branch> origin/claude/stage05-memory-fix
#   SESSION_URL=... experiments/stage05/memory_fix/handover.sh yes|no        yes: level 8 goes to the ball
set -euo pipefail
L8=$1 HALF1=a0f3474 HALF2=4f09e15 L8_COMMIT=3debcca FIX=$(git rev-parse HEAD)      # 48 old family runs on each half
[ "$L8" = yes ] || [ "$L8" = no ]
[ -z "$(git status --porcelain --untracked-files=no)" ]
MSG=$'\n\nCo-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>\nClaude-Session: '${SESSION_URL:?}
cd "$(git rev-parse --show-toplevel)"
git fetch -q origin claude/stage05-phase4-full claude/strict-v3-downstream claude/stage05-l8-dry
git merge -q --no-edit -m "Merge the families of levels 15 to 31 (old waypoints)$MSG" $HALF2
git merge -q --no-edit -m "Merge the families of levels 1 to 12 and 16 (old waypoints)$MSG" $HALF1
P=experiments/stage05/teachers_v31 O=experiments/stage05/teachers_v31_old_waypoints; mkdir -p $O
SUMS=$(cd $P && find *comm* -type f | sort | xargs sha256sum)
for f in oracle_comm no_comm_gru oracle_comm_gru no_comm_mlp; do git mv $P/$f $O/$f; done
for x in $(git ls-files $P | grep "/\(families_\|half1_\)[^/]*sha256$"); do git mv "$x" $O/; done
echo "$SUMS" > $O/SHA256SUMS; (cd $O && sha256sum -c --quiet SHA256SUMS)
[ "$(ls $O/*comm*/*.done | wc -l)" = 96 ]
[ -z "$(ls -d $P/*comm* 2>/dev/null)" ]
cat > $O/README.md <<R
# 旧路标的四家族权重（作废，只留档）

这里的四家族在有缺陷的内核上训练：有遮罩时，路标会指回自己刚拉过的拉杆（见 ../memory_fix/README.md）。
**不能与新权重混用或比较。** json 里没有 memory_rule 标记，选关脚本和正式评测会拒绝读取。

- 来源：claude/strict-v3-downstream $HALF1（1–9、11、12、16 关），claude/stage05-phase4-full $HALF2（15、17、19–21、23、24、26–28、30、31 关）。
- 共 96 段。文件按原样移动，没有改动；校验值见 SHA256SUMS。
- 起点是 view，那部分不受缺陷影响，仍在使用。第 8 关若已换新 view，这里的第 8 关是从旧 view（../teachers_v31_l8_button/）蒸馏的。
R
if [ "$L8" = yes ]; then git cherry-pick -n $L8_COMMIT; fi
python3 - <<'Y'
import hashlib
from pathlib import Path
P = Path("experiments/stage05/teachers_v31")
files = sorted(p for d in ("view", "view_seeds") for p in (P / d).rglob("*") if p.is_file()) + [P / "budgets.json"]
(P / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(P)}\n" for p in files))
Y
git add experiments tests tools
git commit -qm "Stage 0.5 phase 4: families with the old waypoints set aside$([ "$L8" = yes ] && echo '; level 8 goes to the ball')$MSG"
git log --oneline -1
git diff --stat "$FIX" HEAD -- tools configs tests scripts
