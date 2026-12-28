# view 在 L1 / L4 上的排查（2026-12-28，只用训练或选模种子）

权重未入库；这里保留重评输出。`old` = 4491b4a（机制 I 带遮罩），`dly` = 552205b（随机角色、20–80 步），`wait` = 1d492d7（再加停顿练习，掐断上限 80 + 延迟）。均为 5e5 步。

## old 与 wait：种子 1_030_000 起，每分支 128 局

```
L4 v4_wait_s1 ckpt 301k T0.0 P90 111 B_L 136
  none      win 0.99 | won median 103 | lost: death 1 (median step 104) timeout 0
  tau80_fb  win 0.00 in budget 0.00 | won median 0 | lost: death 0 (median step 0) timeout 128
  tau80_wg  win 1.00 in budget 1.00 | won median 177 | lost: death 0 (median step 0) timeout 0
  open_A    win 0.99 | won median 103 | lost: death 1 (median step 104) timeout 0
  open_B    win 0.95 | won median 74 | lost: death 3 (median step 64) timeout 3
L1 l1_old_s1 ckpt 503k T1.0 P90 285 B_L 270
  none      win 0.91 | won median 229 | lost: death 8 (median step 16) timeout 4
  tau80_fb  win 0.75 in budget 0.75 | won median 298 | lost: death 8 (median step 16) timeout 24
  tau80_wg  win 0.53 in budget 0.53 | won median 308 | lost: death 37 (median step 117) timeout 23
  open_A    win 0.91 | won median 229 | lost: death 8 (median step 16) timeout 4
  open_B    win 0.85 | won median 244 | lost: death 7 (median step 16) timeout 12
L4 v4_wait_s0 ckpt 302k T0.5 P90 132 B_L 157
  none      win 0.98 | won median 120 | lost: death 2 (median step 106) timeout 0
  tau80_fb  win 0.00 in budget 0.00 | won median 0 | lost: death 0 (median step 0) timeout 128
  tau80_wg  win 0.99 in budget 0.98 | won median 198 | lost: death 0 (median step 0) timeout 1
  open_A    win 0.98 | won median 120 | lost: death 2 (median step 106) timeout 0
  open_B    win 1.00 | won median 97 | lost: death 0 (median step 0) timeout 0
L1 l1_old_s0 ckpt 402k T1.0 P90 299 B_L 270
  none      win 0.94 | won median 242 | lost: death 2 (median step 26) timeout 6
  tau80_fb  win 0.80 in budget 0.80 | won median 297 | lost: death 3 (median step 101) timeout 23
  tau80_wg  win 0.05 in budget 0.05 | won median 333 | lost: death 113 (median step 146) timeout 8
  open_A    win 0.94 | won median 242 | lost: death 2 (median step 26) timeout 6
  open_B    win 0.88 | won median 268 | lost: death 1 (median step 16) timeout 15
L1 v1_wait_s2 ckpt 500k T1.0 P90 279 B_L 270
  none      win 0.92 | won median 232 | lost: death 4 (median step 26) timeout 6
  tau80_fb  win 0.77 in budget 0.77 | won median 287 | lost: death 7 (median step 97) timeout 22
  tau80_wg  win 0.81 in budget 0.81 | won median 298 | lost: death 5 (median step 35) timeout 19
  open_A    win 0.92 | won median 232 | lost: death 4 (median step 26) timeout 6
  open_B    win 0.95 | won median 246 | lost: death 1 (median step 18) timeout 6
L1 v1_wait_s0 ckpt 501k T1.0 P90 298 B_L 270
  none      win 0.80 | won median 249 | lost: death 14 (median step 28) timeout 11
  tau80_fb  win 0.66 in budget 0.66 | won median 304 | lost: death 13 (median step 28) timeout 31
  tau80_wg  win 0.66 in budget 0.66 | won median 298 | lost: death 9 (median step 94) timeout 34
  open_A    win 0.80 | won median 249 | lost: death 14 (median step 28) timeout 11
  open_B    win 0.71 | won median 265 | lost: death 7 (median step 33) timeout 30
L1 l1_old_s2 ckpt 203k T1.0 P90 318 B_L 270
  none      win 0.79 | won median 241 | lost: death 1 (median step 35) timeout 26
  tau80_fb  win 0.48 in budget 0.48 | won median 310 | lost: death 5 (median step 101) timeout 62
  tau80_wg  win 0.28 in budget 0.28 | won median 317 | lost: death 15 (median step 115) timeout 77
  open_A    win 0.79 | won median 241 | lost: death 1 (median step 35) timeout 26
  open_B    win 0.73 | won median 270 | lost: death 5 (median step 18) timeout 29
L1 v1_wait_s1 ckpt 303k T1.0 P90 298 B_L 270
  none      win 0.85 | won median 251 | lost: death 7 (median step 16) timeout 12
  tau80_fb  win 0.64 in budget 0.64 | won median 302 | lost: death 14 (median step 97) timeout 32
  tau80_wg  win 0.52 in budget 0.52 | won median 308 | lost: death 14 (median step 92) timeout 48
  open_A    win 0.85 | won median 251 | lost: death 7 (median step 16) timeout 12
  open_B    win 0.02 | won median 266 | lost: death 13 (median step 22) timeout 113
```

## 其他版本（同一批种子；机制 I 两个角色合计）

`two` = 4b202f2（只加两段选择）；`mech1_80` 为限时内胜率。

```
L 1 l1_two_s0 chosen 200855 T 1.0 B_L 270 {'none': 0.65, 'mech1_0': 0.58, 'mech1_80': 0.34, 'open_A': 0.65, 'open_B': 0.08, 'm1raw0': 0.65, 'm1raw80': 0.34}
L 1 l1_two_s1 chosen 300754 T 0.5 B_L 270 {'none': 0.96, 'mech1_0': 0.61, 'mech1_80': 0.5, 'open_A': 0.96, 'open_B': 0.88, 'm1raw0': 0.96, 'm1raw80': 0.5}
L 1 l1_two_s2 chosen 500208 T 1.0 B_L 270 {'none': 0.86, 'mech1_0': 0.61, 'mech1_80': 0.49, 'open_A': 0.86, 'open_B': 0.46, 'm1raw0': 0.86, 'm1raw80': 0.49}
L 1 l1_old_s0 chosen 402079 T 1.0 B_L 252 {'none': 0.94, 'mech1_0': 0.7, 'mech1_80': 0.4, 'open_A': 0.94, 'open_B': 0.88, 'm1raw0': 0.94, 'm1raw80': 0.4}
L 1 v1_dly_s0 chosen 404051 T 1.0 B_L 270 {'none': 0.76, 'mech1_0': 0.45, 'mech1_80': 0.41, 'open_A': 0.76, 'open_B': 0.05, 'm1raw0': 0.76, 'm1raw80': 0.41}
L 1 v1_dly_s1 chosen 500975 T 1.0 B_L 270 {'none': 0.9, 'mech1_0': 0.62, 'mech1_80': 0.66, 'open_A': 0.9, 'open_B': 0.81, 'm1raw0': 0.9, 'm1raw80': 0.66}
L 1 v1_dly_s2 chosen 501666 T 1.0 B_L 270 {'none': 0.91, 'mech1_0': 0.7, 'mech1_80': 0.67, 'open_A': 0.91, 'open_B': 0.92, 'm1raw0': 0.91, 'm1raw80': 0.67}
L 1 old/trial2_stopped chosen 503024 T 1.0 B_L 252 {'none': 0.78, 'mech1_0': 0.62, 'mech1_80': 0.51, 'open_A': 0.78, 'open_B': 0.0, 'm1raw0': 0.78, 'm1raw80': 0.51}
L 4 v4_dly_s0 chosen 403606 T 0.5 B_L 144 {'none': 0.98, 'mech1_0': 0.96, 'mech1_80': 0.48, 'open_A': 0.98, 'open_B': 0.98, 'm1raw0': 0.98, 'm1raw80': 0.49}
L 4 old/trial2_stopped chosen 501977 T 0.0 B_L 126 {'none': 1.0, 'mech1_0': 1.0, 'mech1_80': 0.5, 'open_A': 1.0, 'open_B': 1.0, 'm1raw0': 1.0, 'm1raw80': 0.5}
```

## 旧的 80 步掐断误伤多少局

归档 `no_comm_mlp`，去掉遮罩，每关 32 局，tau = 80。"would have won" = 不掐断能赢、掐断后没赢的局占全部局的比例。

```
L1 win uncut 0.84 | stall 80: ended early 0.03, of these would have won 0.00 | stall 160: 0.00, 0.00
L2 win uncut 0.62 | stall 80: ended early 0.22, of these would have won 0.00 | stall 160: 0.03, 0.00
L4 win uncut 0.97 | stall 80: ended early 0.62, of these would have won 0.59 | stall 160: 0.00, 0.00
L5 win uncut 1.00 | stall 80: ended early 0.00, of these would have won 0.00 | stall 160: 0.00, 0.00
L7 win uncut 0.94 | stall 80: ended early 0.25, of these would have won 0.19 | stall 160: 0.06, 0.03
L8 win uncut 0.94 | stall 80: ended early 0.03, of these would have won 0.03 | stall 160: 0.00, 0.00
L11 win uncut 1.00 | stall 80: ended early 0.31, of these would have won 0.31 | stall 160: 0.00, 0.00
L15 win uncut 0.94 | stall 80: ended early 0.12, of these would have won 0.06 | stall 160: 0.09, 0.03
L19 win uncut 1.00 | stall 80: ended early 0.00, of these would have won 0.00 | stall 160: 0.00, 0.00
L20 win uncut 0.94 | stall 80: ended early 0.06, of these would have won 0.00 | stall 160: 0.03, 0.00
L21 win uncut 0.97 | stall 80: ended early 0.03, of these would have won 0.00 | stall 160: 0.00, 0.00
L23 win uncut 0.88 | stall 80: ended early 0.06, of these would have won 0.00 | stall 160: 0.03, 0.00
L24 win uncut 0.91 | stall 80: ended early 0.03, of these would have won 0.00 | stall 160: 0.00, 0.00
L27 win uncut 1.00 | stall 80: ended early 0.00, of these would have won 0.00 | stall 160: 0.00, 0.00
L30 win uncut 0.94 | stall 80: ended early 0.06, of these would have won 0.00 | stall 160: 0.03, 0.00
L31 win uncut 1.00 | stall 80: ended early 0.00, of these would have won 0.00 | stall 160: 0.00, 0.00
```

## L4，Fireboy 延迟 80 步：view（wait 种子 0，温度 1.0，每行 48 局）

```
no pause               win 0.00 return fb 1.72 wg 1.43 | wg over the first 80 steps 1.35 | lost games: wg 1.43, won: wg nan | mean logp of wg's first 60 actions -0.4
training pause         win 0.29 return fb 6.08 wg 6.22 | wg over the first 80 steps 0.83 | lost games: wg 2.32, won: wg 15.68 | mean logp of wg's first 60 actions -3.4
pause from 0 for 85    win 0.94 return fb 15.17 wg 15.11 | wg over the first 80 steps 0.17 | lost games: wg 6.48, won: wg 15.69 | mean logp of wg's first 60 actions -1.5
pause from 0 for 109   win 0.96 return fb 15.15 wg 15.08 | wg over the first 80 steps 0.17 | lost games: wg 4.13, won: wg 15.56 | mean logp of wg's first 60 actions -1.5
```

## open_A 与无干扰局等价

view 去掉遮罩后，24 关的 open_A 与 none 逐位相同（每关 8 对局：动作、状态、观测、奖励；同一权重与种子）。所以 view 的训练配比按 none 0.15、mech1 0.30、open_A 0.05、open_B 0.50 调整，open_B 份额不变。

## open_B 失败的次数

被选中的无遮罩 view 里，open_B ≤ 0.08 的有 trial2_stopped、two_s0、dly_s0、wait_s1，共 4 / 10。其中 trial2_stopped 与 two_s0 是同一段训练（同代码路径、同种子 0），只是选中的检查点不同；按独立训练计是 3 / 9。修复前是 0 / 3。
