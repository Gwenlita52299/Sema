# 改过的共用代码（给下游合并用）

分支 `claude/stage1-3-v33-smoke`。Stage 0.5 的内核（`batch_rollout.js`）、观测、选关和正式测试代码一行没改。按重要性排：

| 提交 | 文件 | 改了什么 | 不合并会怎样 |
|---|---|---|---|
| a7961f9、9f8b80c | `matrix_runner.py`（另 `behavior_metrics.py`、`eval_matrix.py` 新增 REPORT 计数） | **矩阵每局记录带上场景**：前一提交管模型组，后一提交管 oracle 组 | θ=B 时 REPORT 真假判反，看不见的门判成看得见 |
| 3a7241f | `voi_offline.py`、`eval_sema.py` | VoI 的局种子和模型请求的种子都低于 1_299_000_000 | 抽到选关和正式测试的种子段 |
| 38f2275 | `gen_teacher_data.py`、`dagger_rewind.py`、`voi_offline.py`、`live_env.py`、`prompt_contract.py`、`sema_format.py`、`mech_validator.py` | REPORT 说的是开关；画面正相反的不当标签。**提示词版本变了**，旧数据和旧权重会被拒。`mech_validator.py` 只把“所指的门”提成函数，判定结果不变 | 学生会学到与画面相反的话 |
| ae9d6f9 | `dagger_rewind.py` | 原地起跳也算卡住 | 学生原地跳到超时，教师从不接管 |
| 9f8b80c | `gen_teacher_data.py` | 不当标签的消息只送消息头，不带模板说明 | 队友读到不实的说明 |
| 9f8b80c | `eval_sema.py` | 假消息组的假 REPORT 只说门 | 假 REPORT 说“拉杆开着”，一眼能认出 |
| 8e22f6c、38f2275 | `gen_teacher_data.py` | `--max-twins-per-episode`、`--max-twin-share-per-level`，默认值不变 | 孪生到不了 5,000 组 |
| cff171f、2e1d081 | `gen_teacher_data.py` | 删掉没留用的孪生的图片 | 约多占 20% 空间 |
| 2e1d081 | `eval_twins.py`（新） | Stage 2 的 ΔP 门检命令 | 门检没法测 |
| 8e22f6c、9f8b80c | `configs/rl/ctde_ccg_v3.json`、`configs/sft/v33_sema.json`（新） | 起点权重路径；v3.3 的 SFT 配置 | RL 找不到权重；没有现成 SFT 命令 |
| a7961f9 | `gen_teacher_data.py`、`dagger_rewind.py`、`voi_offline.py`、`pack_sft.py`、`train_sft.py`、`train_grpo.py`、`prompt_contract.py`、`sft_eval.py`、`smoke_models.py` | 试跑教师开关（默认关）和 `not_for_training` 标记的拒绝 | 试跑数据可能混进正式训练 |
| f2346a6 及其后 | `tape.py`、`render_records.py`、`compare_datasets.py`（新）；`gen_teacher_data.py`、`dagger_rewind.py` 加 `--record-only` | 先记录、后渲染。默认关 | 云端没法在没有大磁盘时产数 |
| f2346a6 | `live_env.py`（`LivePool.open(look=)`） | 同一起点每次加载画面都一样。**不给 `look` 就和以前完全相同**；产数和 DAgger 现在都给。物理不变（新旧校验值相同） | 宝石浮动的相位随加载快慢变，图片无法重画 |
| f2346a6 | `voi_offline.py`、`voi_estimator.py` | 名额按消息种类分配；汇总加按次数加权和按种类两张表；门槛和判定不变 | REPORT 几乎量不到 |
| 0746c88 至 4a85f8c | `record_run.py`、`scripts/gpu_setup.py`、`requirements-lock.txt`（新） | 长时间产记录的外壳；GPU 机器准备 | 正式产数没有自动保存和续跑 |
| 同上 | `train_sft.py` | 训练结束写 `cost.json`：每步时间、峰值显存、推算总时间。训练本身不变 | 量不到时间和显存 |
| 同上 | `gen_teacher_data.py` | `--no-extra-steps`；续跑时丢掉写了一半的日志行 | 孪生不够会自动加步数；被杀后可能读不了日志 |
| ed5f11a | `matrix_runner.py` | 步数上限不大于前缀时开跑前报错 | 除零 |

只用于检查和试跑，可以不合并：`check_stage1_data.py`、`smoke_v33.py`、`scripts/smoke_v33.sh`、`smoke_stage3.py`。

合并时注意：38f2275 依赖前面几次对 `gen_teacher_data.py` 的改动，建议整个分支一起合并，不要挑单个提交。
