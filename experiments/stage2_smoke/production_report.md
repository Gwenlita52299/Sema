# Stage 2 / 2.5 链路试跑（试跑，不可用于训练或结论）

Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39，设置 {
 "note": "试跑，不可用于训练或结论",
 "model": "models/GameScaling-0.8B-S3",
 "device": "cpu",
 "scale": "tiny",
 "full_params": false
}

| 环节 | 结果 | 实测 |
|---|---|---|
| stage1 | 通过 | 116 步，232 条主样本，2 组孪生（128 条），CoT 与动作一致率 1.0 |
| check | 通过 | 90 块逐 token 核对，360 轮，监督 15991 token，最长 4021 token |
| tiny_resume | 通过 | 中断后续训与不中断的权重最大差 0.0 |
| overfit | 通过 | loss 1.191 → 0.043（10 步），重载后 logits 最大差 0.0 |
| sft_eval | 通过 | 4 条，ce 0.486，ccg10_nll 2.6451 |
| play | 通过 | L5 走 6 步，12 次请求，其中 3 次思考段被截断并补上 </think>，错误 {'illegal_keys': 0} |
| dagger | 通过 | 1 局，触发 {'stall_no_help': 1}，接管 1 次，合格 0 次，不合格 {'no_progress': 1}，0 条纠偏样本 |
| merge | 通过 | 合并后 360 条，重新打包并逐 token 核对 90 块 |
| voi | 通过 | 11 个事件（5 个 ΔJ≠0），H=['32', '64', '8', 'tau_event']，Critic 损失 2.694 → 0.006 |

| 命令 | 耗时 s | 峰值内存 MB |
|---|---|---|
| stage1 | 19.2 | 857 |
| pack | 0.1 | 2 |
| check | 21.6 | 988 |
| tiny_model | 7.0 | 976 |
| tiny_train | 29.3 | 2280 |
| tiny_resume | 19.1 | 2163 |
| batch | 0.0 | 2 |
| overfit | 719.6 | 13121 |
| sft_eval | 2055.5 | 4727 |
| play | 153.7 | 3873 |
| teacher | 2.1 | 521 |
| dagger | 682.8 | 4009 |
| merge | 0.2 | 1 |
| pack_merged | 0.1 | 1 |
| check_merged | 15.0 | 997 |
| voi | 97.4 | 1402 |
