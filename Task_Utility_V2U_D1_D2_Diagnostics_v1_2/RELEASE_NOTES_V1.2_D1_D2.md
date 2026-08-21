# Release v1.2 - D1/D2 diagnostics

Ngày: 21/08/2026

Mục tiêu: chỉ chẩn đoán nguyên nhân G3/G5/G6 FAIL của lượt chạy Task-Utility lần 1. Không thay utility target, tracker, evaluator, codec 208 bit, split, rate grid hoặc baseline đã khóa.

## D1 - ground-truth counterfactual oracle

- Thêm `replay_oracle_task_policy()` trong `src/rba_v2u/task_experiment.py`.
- Utility được tính tại trạng thái tracker hiện tại bằng cùng tracking loss đã khóa.
- Ground truth được dùng online chỉ trong diagnostic oracle.
- Chỉ truyền utility dương và dùng cùng 208-bit token bucket.
- Xuất decisions, trajectories, tracking metrics và sequence metrics theo từng rate.

## D2 - exact-budget learned ranking

- Dùng đúng TU predictor của base run.
- Giữ nguyên thứ tự score nhưng đặt `positive_only=false`.
- Truyền top-K tới giới hạn token hiện có khi đủ candidate.
- Không dùng ground truth trong quyết định D2.

## So sánh và quyết định

- Paired CI tại 140 bit/s.
- Frontier AUC theo **achieved bitrate** và common support của từng sequence.
- Budget utilization và all-object headroom recovery.
- `CPD4_diagnostic_decision.csv/json` đưa ra một trong ba hướng: sửa utility target; sửa budget/calibration; hoặc sửa feature/predictor ranking.

## Kiểm thử

- `tests.test_d1_d2_diagnostics`: PASS 2/2.
- Synthetic base fixture CP1-CP8: PASS.
- Synthetic D1/D2 fixture: PASS, tạo `DIAGNOSTICS_COMPLETE.json`.
- Full `test_core.py` cần package `zstandard` như đã ghi trong `requirements-lite.txt`; môi trường đóng gói hiện tại không có package này nên không dùng full-suite làm shipping gate ở đây.
