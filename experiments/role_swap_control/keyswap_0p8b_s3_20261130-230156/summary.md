# Zero-shot baseline: GameScaling-0.8B-S3 on GameWorld Fireboy & Watergirl

Raw results: `/Users/gwenlita/Documents/ai_product/Sema/results/keyswap_0p8b_s3_20261130-230156`

| task | status | score | progress | steps | duration (s) |
|---|---|---|---|---|---|
| 12_01 | fail | 1.0 | 0.5 | 100/100 | 623.754 |
| 12_02 | fail | 0.0 | 0.0 | 100/100 | 665.102 |
| 12_03 | fail | 6.0 | 0.375 | 100/100 | 626.587 |
| 12_04 | fail | 5.0 | 0.25 | 100/100 | 596.517 |
| 12_05 | fail | 0.0 | 0.0 | 100/100 | 585.884 |

## Suite summary

```json
{
  "suite_name": "sema_zero_shot_fbwg_paused",
  "suite_yaml": "/Users/gwenlita/Documents/ai_product/Sema/third_party/GameScaling/evaluation/bench_eval/gameworld/benchmark/suites/sema_zero_shot_fbwg.yaml",
  "started_at": "2026-11-30T23:02:07.705876",
  "ended_at": "2026-11-30T23:53:45.560868",
  "run_count": 5,
  "overall": {
    "total_runs": 5,
    "success_runs": 0,
    "fail_runs": 5,
    "error_runs": 0,
    "task_avg_success_rate": 0.0,
    "task_avg_progress": 0.225,
    "task_avg_dur_sec": 619.5688
  },
  "by_model": [
    {
      "total_runs": 5,
      "success_runs": 0,
      "fail_runs": 5,
      "error_runs": 0,
      "task_avg_success_rate": 0.0,
      "task_avg_progress": 0.225,
      "task_avg_dur_sec": 619.5688,
      "model_spec": "qwen3-vl-8b-sft-g1"
    }
  ]
}
```
