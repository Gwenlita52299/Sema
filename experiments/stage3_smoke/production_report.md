# Stage 3 / 4 链路试跑（试跑，不可用于训练或结论）

Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39，设置 {
 "note": "试跑，不可用于训练或结论",
 "model": "models/GameScaling-0.8B-S3",
 "device": "cpu",
 "scale": "tiny"
}

| 环节 | 结果 | 实测 |
|---|---|---|
| Stage 3，极小模型 | 通过 | 3 次迭代，搭档 ['self_play', 'frozen_sft', 'historical']；12 条消息，6 条做了真实分叉（VoI -0.0803、-0.0803、-0.0922、-0.0922），分叉重放与主轨迹一致；动作/门控/内容 token [104, 96, 96]，96 条回答（8 条发言）逐条对照原文，0 条不符；88/88 个张量有变化，最大 3.01e-04；重算 logprob 最大差 1.1e-06、平均差 1.9e-07（float32）；没有动作的回答 0 次 |
| Stage 3，中断后续训，重新采样 | 通过 | 第 1 次迭代后停下再续到第 3 次，与不中断相比：采样 token 全部相同，Critic 最大差 0.0，策略权重最大差 8.2e-06（还没有续训的第 1 次迭代已差 1.5e-07：303 张画面的装饰动画相位不同） |
| Stage 3，中断后续训，同一批轨迹 | 通过 | 读回不中断那次录下的轨迹和画面，第 1 次迭代后停下再续到第 3 次：策略权重最大差 0.0，优化器 0.0，Critic 0.0 |
| Stage 3，真实 0.8B | 通过 | 3 次迭代，搭档 ['self_play', 'frozen_sft', 'historical']；18 条消息，4 条做了真实分叉（VoI -0.1304、-0.1220、-0.1099、-0.0992），分叉重放与主轨迹一致；动作/门控/内容 token [48, 32, 132]，32 条回答（11 条发言）逐条对照原文，0 条不符；25/473 个张量有变化，最大 3.01e-05；重算 logprob 最大差 7.6e-02、平均差 1.9e-04（bf16）；没有动作的回答 0 次 |
| Stage 3，真实 0.8B 的 logprob 用 float32 复算 | 通过 | 2 条真实回答 132 个 token，逐 token 走缓存与整段一次算：float32 最大差 0.0e+00，bf16 最大差 3.2e-03、平均差 7.5e-05，即差别来自 bf16 舍入 |
| Other-Play 与 PLR 抽样 | 通过 | 搭档 {'frozen_sft': 0.2555, 'self_play': 0.50275, 'historical': 0.24175}；24 关抽到 24 关，单关概率最高 0.1500 |
| 终局势能对比 | 通过 | {"episodes": [{"episode": "L05_v0_00000", "outcome": "timeout", "zero": -1.7619, "keep": -1.7619}, {"episode": "L05_v0_00001", "outcome": "death", "zero": -4.1686, "keep": -0.9612}], "messages": [{"event": "L05_v0_00000/0005/fb", "msg": "NEED green platform @5,4", "delta_j_keep": 4.0638, "delta_j_zero": 1.5768, "voi_h32_keep": 1.0167, "voi_h32_zero": 1.0167}, {"event": "L05_v0_00000/0006/wg", "msg": "ACK #1: acknowledged your request, moving toward the trigger now", "delta_j_keep": 0.0, "delta_j_zero": 0.0, "voi_h32_keep": 0.0, "voi_h32_zero": 0.0}, {"event": "L05_v0_00000/0025/fb", "msg": "AC |
| Stage 4，8 组对照 | 通过 | oracle_comm：条件 oracle_comm，消息 8；sft_dagger：条件 sema，消息 8；prompt_evolved：条件 prompt_evolved，消息 8；frozen_comm_rule_rl：条件 frozen_rule，消息 8；sham_comm：条件 sham_comm，消息 12；equal_compute_no_comm：条件 equal_compute_no_comm，消息 0；no_comm：条件 no_comm，消息 0；sema：条件 sema，消息 8 |
| Stage 4，算力对齐 | 通过 | 配对的 40 次决策思考 token 数全部相同；每次决策前向次数 SEMA 20.0，对照 20.55 |
| Stage 4，假消息 | 通过 | 12 条，例：'NEED green platform @5,4: stuck here' 发出 'NEED yellow lever @9,5: and some t' |
| Stage 4，统计与曲线 | 通过 | 48 局，未测量 ['silent_controls', 'false_done_release'] |

| 命令 | 耗时 s | 峰值内存 MB |
|---|---|---|
| stage1 | 18.9 | 847 |
| pack | 0.1 | 1 |
| check | 13.4 | 988 |
| batch | 0.0 | 1 |
| tiny_model | 6.0 | 999 |
| sft_tiny | 93.7 | 1549 |
| sharpen | 1.6 | 526 |
| rl_tiny | 122.4 | 4030 |
| rl_stopped | 51.6 | 3268 |
| rl_resumed | 82.2 | 3848 |
| rl_replay_stopped | 22.1 | 1806 |
| rl_replay | 22.7 | 1853 |
| rl_lambda_0 | 59.1 | 3212 |
| rl_lambda_0.05 | 62.8 | 3284 |
| sampler | 1.0 | 11 |
| sft_real | 242.4 | 11498 |
| rl_real | 1540.7 | 13305 |
| logp_real | 59.5 | 6578 |
| voi | 68.0 | 1228 |
| teacher | 1.6 | 531 |
| matrix_config | 0.1 | 2 |
| matrix | 482.9 | 2562 |
