# 旧路标的四家族权重（作废，只留档）

这里的四家族在有缺陷的内核上训练：有遮罩时，路标会指回自己刚拉过的拉杆（见 ../memory_fix/README.md）。
**不能与新权重混用或比较。** json 里没有 memory_rule 标记，选关脚本和正式评测会拒绝读取。

- 来源：claude/strict-v3-downstream a0f3474（1–9、11、12、16 关），claude/stage05-phase4-full 4f09e15（15、17、19–21、23、24、26–28、30、31 关）。
- 共 96 段。文件按原样移动，没有改动；校验值见 SHA256SUMS。
- 起点是 view，那部分不受缺陷影响，仍在使用。第 8 关若已换新 view，这里的第 8 关是从旧 view（../teachers_v31_l8_button/）蒸馏的。
