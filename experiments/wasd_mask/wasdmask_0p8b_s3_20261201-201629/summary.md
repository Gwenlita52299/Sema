# Zero-shot baseline: GameScaling-0.8B-S3 on GameWorld Fireboy & Watergirl

Raw results: `/Users/gwenlita/Documents/ai_product/Sema/results/wasdmask_0p8b_s3_20261201-201629`

| task | status | score | progress | steps | duration (s) |
|---|---|---|---|---|---|
| 12_01 | fail | 1.0 | 0.5 | 100/100 | 776.592 |
| 12_01 | fail | 0.0 | 0.0 | 100/100 | 859.118 |
| 12_01 | fail | 1.0 | 0.5 | 100/100 | 858.918 |
| 12_01 | fail | 1.0 | 0.5 | 100/100 | 792.655 |
| 12_02 | fail | 0.0 | 0.0 | 100/100 | 768.715 |
| 12_02 | fail | 1.0 | 0.14285714285714285 | 100/100 | 979.468 |
| 12_02 | fail | 1.0 | 0.14285714285714285 | 100/100 | 751.106 |
| 12_02 | fail | 1.0 | 0.14285714285714285 | 100/100 | 787.779 |
| 12_03 | fail | 4.0 | 0.25 | 100/100 | 823.204 |
| 12_03 | fail | 4.0 | 0.25 | 100/100 | 985.321 |
| 12_03 | fail | 6.0 | 0.375 | 100/100 | 754.655 |
| 12_03 | fail | 6.0 | 0.375 | 100/100 | 777.765 |
| 12_04 | fail | 5.0 | 0.25 | 100/100 | 818.147 |
| 12_04 | fail | 6.0 | 0.3 | 100/100 | 1114.463 |
| 12_04 | fail | 8.0 | 0.4 | 100/100 | 685.61 |
| 12_04 | fail | 6.0 | 0.3 | 100/100 | 780.139 |
| 12_05 | fail | 0.0 | 0.0 | 100/100 | 803.691 |
| 12_05 | fail | 0.0 | 0.0 | 100/100 | 970.829 |
| 12_05 | fail | 0.0 | 0.0 | 100/100 | 747.968 |
| 12_05 | fail | 3.0 | 0.25 | 100/100 | 768.93 |

## Suite summary

```json
{
  "suite_name": "sema_zero_shot_fbwg_paused",
  "suite_yaml": "/Users/gwenlita/Documents/ai_product/Sema/third_party/GameScaling/evaluation/bench_eval/gameworld/benchmark/suites/sema_zero_shot_fbwg.yaml",
  "started_at": "2026-12-01T20:16:44.279081",
  "ended_at": "2026-12-02T00:53:29.406793",
  "run_count": 20,
  "overall": {
    "total_runs": 20,
    "success_runs": 0,
    "fail_runs": 20,
    "error_runs": 0,
    "task_avg_success_rate": 0.0,
    "task_avg_progress": 0.23392857142857143,
    "task_avg_dur_sec": 830.25365
  },
  "by_model": [
    {
      "total_runs": 20,
      "success_runs": 0,
      "fail_runs": 20,
      "error_runs": 0,
      "task_avg_success_rate": 0.0,
      "task_avg_progress": 0.23392857142857143,
      "task_avg_dur_sec": 830.25365,
      "model_spec": "qwen3-vl-8b-sft-g1"
    }
  ]
}
```
