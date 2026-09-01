# D1/D2 diagnostic CSV templates

Các file chỉ chứa header. Kết quả thật được tạo bởi `tools/run_d1_d2_diagnostics.py`.

## CPD1/CPD2
- `CPD1_summary_all_rates.csv`, `CPD1_tracking_all_rates.csv`, `CPD1_sequence_metrics_all_rates.csv`.
- `CPD2_summary_all_rates.csv`, `CPD2_tracking_all_rates.csv`, `CPD2_sequence_metrics_all_rates.csv`.

## CPD3/CPD4
- `CPD3_primary_140bps_tracking.csv`: AMOTA/MOTA tại budget tham chiếu.
- `CPD3_primary_paired_CI.csv`: paired CI theo sequence tại 140 bit/s.
- `CPD3_frontier_paired_CI.csv`: paired CI của frontier theo achieved bitrate.
- `CPD3_budget_utilization.csv`: mức dùng ngân sách của TU gốc, D1 và D2.
- `CPD3_headroom_recovery.csv`: phần cooperation headroom được thu hồi.
- `CPD4_diagnostic_decision.csv`: kết luận chẩn đoán và bước tiếp theo.
