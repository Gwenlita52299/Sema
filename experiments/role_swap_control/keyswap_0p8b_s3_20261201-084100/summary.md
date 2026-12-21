# Zero-shot baseline: GameScaling-0.8B-S3 on GameWorld Fireboy & Watergirl

Raw results: `/Users/gwenlita/Documents/ai_product/Sema/results/keyswap_0p8b_s3_20261201-084100`

| task | status | score | progress | steps | duration (s) |
|---|---|---|---|---|---|
| 12_01 | fail | 1.0 | 0.5 | 100/100 | 649.557 |
| 12_01 | fail | 0.0 | 0.0 | 100/100 | 593.367 |
| 12_01 | fail | 1.0 | 0.5 | 100/100 | 598.244 |
| 12_02 | error |  |  | / | 1.011 |
| 12_02 | fail | 1.0 | 0.14285714285714285 | 100/100 | 596.173 |
| 12_02 | fail | 0.0 | 0.0 | 100/100 | 599.115 |
| 12_03 | fail | 4.0 | 0.25 | 100/100 | 673.856 |
| 12_03 | fail | 4.0 | 0.25 | 100/100 | 599.885 |
| 12_03 | fail | 6.0 | 0.375 | 100/100 | 596.046 |
| 12_04 | fail | 6.0 | 0.3 | 100/100 | 669.978 |
| 12_04 | fail | 6.0 | 0.3 | 100/100 | 665.301 |
| 12_04 | fail | 3.0 | 0.15 | 100/100 | 619.782 |
| 12_05 | fail | 2.0 | 0.16666666666666666 | 100/100 | 663.862 |
| 12_05 | fail | 1.0 | 0.08333333333333333 | 100/100 | 681.187 |
| 12_05 | fail | 0.0 | 0.0 | 100/100 | 627.233 |

## Suite summary

```json
{
  "suite_name": "sema_zero_shot_fbwg_paused",
  "suite_yaml": "/Users/gwenlita/Documents/ai_product/Sema/third_party/GameScaling/evaluation/bench_eval/gameworld/benchmark/suites/sema_zero_shot_fbwg.yaml",
  "started_at": "2026-12-01T08:41:13.492591",
  "ended_at": "2026-12-01T11:08:28.130137",
  "run_count": 15,
  "overall": {
    "total_runs": 15,
    "success_runs": 0,
    "fail_runs": 14,
    "error_runs": 1,
    "task_avg_success_rate": 0.0,
    "task_avg_progress": 0.21556122448979592,
    "task_avg_dur_sec": 588.9731333333333
  },
  "by_model": [
    {
      "total_runs": 15,
      "success_runs": 0,
      "fail_runs": 14,
      "error_runs": 1,
      "task_avg_success_rate": 0.0,
      "task_avg_progress": 0.21556122448979592,
      "task_avg_dur_sec": 588.9731333333333,
      "model_spec": "qwen3-vl-8b-sft-g1"
    }
  ]
}
```
