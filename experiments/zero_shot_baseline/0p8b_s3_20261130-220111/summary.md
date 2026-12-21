# Zero-shot baseline: GameScaling-0.8B-S3 on GameWorld Fireboy & Watergirl

Raw results: `/Users/gwenlita/Documents/ai_product/Sema/results/zero_shot_0p8b_s3_20261130-220111`

| task | status | score | progress | steps | duration (s) |
|---|---|---|---|---|---|
| 12_01 | error |  |  | / | 1.006 |
| 12_02 | fail | 0.0 | 0.0 | 100/100 | 497.828 |
| 12_03 | fail | 4.0 | 0.25 | 100/100 | 488.877 |
| 12_04 | fail | 6.0 | 0.3 | 100/100 | 497.898 |
| 12_05 | fail | 3.0 | 0.25 | 100/100 | 492.876 |

## Suite summary

```json
{
  "suite_name": "sema_zero_shot_fbwg_paused",
  "suite_yaml": "/Users/gwenlita/Documents/ai_product/Sema/third_party/GameScaling/evaluation/bench_eval/gameworld/benchmark/suites/sema_zero_shot_fbwg.yaml",
  "started_at": "2026-11-30T22:01:22.937260",
  "ended_at": "2026-11-30T22:34:21.434977",
  "run_count": 5,
  "overall": {
    "total_runs": 5,
    "success_runs": 0,
    "fail_runs": 4,
    "error_runs": 1,
    "task_avg_success_rate": 0.0,
    "task_avg_progress": 0.2,
    "task_avg_dur_sec": 395.697
  },
  "by_model": [
    {
      "total_runs": 5,
      "success_runs": 0,
      "fail_runs": 4,
      "error_runs": 1,
      "task_avg_success_rate": 0.0,
      "task_avg_progress": 0.2,
      "task_avg_dur_sec": 395.697,
      "model_spec": "qwen3-vl-8b-sft-g1"
    }
  ]
}
```
