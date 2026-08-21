# Task-Utility V2U - D1/D2 diagnostic package

Chạy sau một base run Task-Utility đã hoàn tất.

```bash
PYTHONPATH=src python tools/run_d1_d2_diagnostics.py \
  --config configs/task_utility_final.yaml \
  --observations <CP3_protocol/observations.parquet> \
  --ground-truth <CP3_protocol/ground_truth.parquet> \
  --base-run <work/real_run/task_utility_v2_reviewed_cp3> \
  --output <work/real_run/task_utility_d1_d2_diag> \
  --resume
```

Đọc kết quả cuối tại:

- `CPD3_comparison/CPD3_primary_140bps_tracking.csv`
- `CPD3_comparison/CPD3_primary_paired_CI.csv`
- `CPD3_comparison/CPD3_frontier_paired_CI.csv`
- `CPD3_comparison/CPD3_budget_utilization.csv`
- `CPD4_decision/CPD4_diagnostic_decision.csv`
- `DIAGNOSTICS_COMPLETE.json`

D1 dùng ground truth online và chỉ là oracle diagnostic. D2 không dùng ground truth, nhưng vẫn là post-hoc diagnostic vì held-out của run 1 đã được mở.
