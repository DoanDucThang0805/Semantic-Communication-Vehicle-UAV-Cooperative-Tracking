# CSV/JSON bắt buộc - Submission Lock v1.5

Các bảng dưới đây phải được giữ nguyên sau lần chạy cuối. Không chỉnh số liệu bằng tay.

- `T2_validation_metrics.csv`: Spearman, AUROC, MAE/RMSE của predictor cố định trên validation.
- `T2_validation_sequence_validity.csv`: độ ổn định theo sequence.
- `T2_validation_calibration.csv`: calibration score - temporal utility.
- `T5_fold_model_reports.csv`: kết quả predictor ở từng fold.
- `T5_OOF_predictor_validity.json`: gate predictor ngoài mẫu theo sequence.
- `T5_OOF_sequence_predictor_validity.csv`: phân tích dịch chuyển giữa sequence.
- `T5_OOF_calibration.csv`: calibration OOF.
- `T5_OOF_primary_paired_CI.csv`: paired CI tại 140 bit/s.
- `T5_OOF_frontier_paired_CI.csv`: paired CI của achieved-bitrate AMOTA/MOTA frontier.
- `T5_OOF_frontier_support_by_sequence.csv`: miền bitrate chung dùng cho frontier.
- `T5_OOF_tracking_metrics.csv`: AMOTA, AMOTP, sAMOTA, MOTA, MOTP, MT, ML, IDS, FRAG, FP, FN.
- `T5_OOF_budget_utilization.csv`: bitrate thực và tỷ lệ sử dụng ngân sách.
- `T6_channel_robustness.csv`: stress test mất gói/trễ.
- `T7_gate_summary.csv`, `T7_lock_decision.json`, `TEMPORAL_LOCK_COMPLETE.json`: trạng thái khóa.

`tools/collect_submission_artifacts.py` tự thu các bảng này và tạo ZIP để gửi kiểm tra.
