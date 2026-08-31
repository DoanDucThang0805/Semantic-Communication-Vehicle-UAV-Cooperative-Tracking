# Manifest - Temporal Lock v1.4

## File chính

- `tools/run_temporal_lock_pipeline.py`: runner T0-T7, resume/hash/checkpoint.
- `src/rba_v2u/temporal_learning.py`: temporal labels, feature set, model fit/selection.
- `src/rba_v2u/tracker.py`: feature online mở rộng; batch Hungarian giữ nguyên.
- `src/rba_v2u/task_experiment.py`: thêm policy `temporal_tu` vào replay 208 bit.
- `configs/task_utility_temporal_lock_v1_4.yaml`: config khoa học đã khóa.
- `guide/huong_dan_TemporalLock_v1_4.pdf`: hướng dẫn tiếng Việt IEEE một cột.
- `guide/huong_dan_TemporalLock_v1_4.tex`: nguồn LaTeX.
- `outputs_template_temporal_lock/`: schema CSV/JSON cần lưu.
- `tests/test_temporal_lock_v1_4.py`: test feature, temporal label và model selection.
- `SMOKE_TEST_REPORT_V1.4.md`: trạng thái kiểm thử.

## Thành phần tái sử dụng từ v1.3

Các tool R0-R4, detector export, codec, tracker evaluator và D1-D4 được giữ để tái lập protocol cũ. `configs/task_utility_realhf_v1_3.yaml` chỉ phục vụ backward test; không dùng cho T0-T7 v1.4.
