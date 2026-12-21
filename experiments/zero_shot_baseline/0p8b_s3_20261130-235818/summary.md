# Zero-shot baseline: GameScaling-0.8B-S3 on GameWorld Fireboy & Watergirl

Raw results: `/Users/gwenlita/Documents/ai_product/Sema/results/zero_shot_0p8b_s3_20261130-235818`

| task | status | score | progress | steps | duration (s) |
|---|---|---|---|---|---|
| 12_01 | fail | 0.0 | 0.0 | 100/100 | 648.262 |
| 12_01 | fail | 1.0 | 0.5 | 100/100 | 659.757 |
| 12_01 | fail | 1.0 | 0.5 | 100/100 | 492.914 |
| 12_02 | fail | 1.0 | 0.14285714285714285 | 100/100 | 655.513 |
| 12_02 | fail | 0.0 | 0.0 | 100/100 | 674.209 |
| 12_02 | fail | 1.0 | 0.14285714285714285 | 100/100 | 506.237 |
| 12_03 | fail | 2.0 | 0.125 | 100/100 | 602.76 |
| 12_03 | fail | 4.0 | 0.25 | 100/100 | 493.529 |
| 12_03 | fail | 2.0 | 0.125 | 100/100 | 596.206 |
| 12_04 | fail | 5.0 | 0.25 | 100/100 | 599.995 |
| 12_04 | fail | 6.0 | 0.3 | 100/100 | 499.352 |
| 12_04 | fail | 3.0 | 0.15 | 100/100 | 591.593 |
| 12_05 | fail | 2.0 | 0.16666666666666666 | 100/100 | 596.524 |
| 12_05 | fail | 0.0 | 0.0 | 100/100 | 492.443 |
| 12_05 | fail | 3.0 | 0.25 | 100/100 | 593.319 |

## Suite summary

```json
{
  "suite_name": "sema_zero_shot_fbwg_paused",
  "suite_yaml": "/Users/gwenlita/Documents/ai_product/Sema/third_party/GameScaling/evaluation/bench_eval/gameworld/benchmark/suites/sema_zero_shot_fbwg.yaml",
  "started_at": "2026-11-30T23:58:30.646444",
  "ended_at": "2026-12-01T02:23:33.296776",
  "run_count": 15,
  "overall": {
    "total_runs": 15,
    "success_runs": 0,
    "fail_runs": 15,
    "error_runs": 0,
    "task_avg_success_rate": 0.0,
    "task_avg_progress": 0.1934920634920635,
    "task_avg_dur_sec": 580.1741999999999
  },
  "by_model": [
    {
      "total_runs": 15,
      "success_runs": 0,
      "fail_runs": 15,
      "error_runs": 0,
      "task_avg_success_rate": 0.0,
      "task_avg_progress": 0.1934920634920635,
      "task_avg_dur_sec": 580.1741999999999,
      "model_spec": "qwen3-vl-8b-sft-g1"
    }
  ]
}
```
