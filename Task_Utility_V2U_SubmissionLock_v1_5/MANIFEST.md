# Manifest - Submission Lock v1.5

## Chạy chính
- `tools/run_submission_lock_pipeline.py` - pipeline T0-T7.
- `configs/task_utility_submission_lock_v1_5.yaml` - config khoa học đã khóa.
- `src/rba_v2u/submission_predictor.py` - predictor v1.5 cố định.
- `tools/collect_submission_artifacts.py` - thu CSV/JSON và tạo ZIP gửi kiểm tra.

## Thành phần tái sử dụng đã khóa
- `src/rba_v2u/temporal_learning.py` - tạo temporal labels H=5, gamma=0.9.
- `src/rba_v2u/task_experiment.py` - token bucket, 208-bit replay, baselines.
- `src/rba_v2u/tracker.py` - receiver tracker, batch Hungarian external update.
- `src/rba_v2u/tracking_evaluation.py` - AMOTA/MOTA và metric tracking.
- `src/rba_v2u/codec.py` - object codec 208 bit.

## Kiểm thử và hướng dẫn
- `tests/test_submission_lock_v1_5.py` - test predictor/feature/weighting.
- `SMOKE_TEST_REPORT_V1.5.md` - trạng thái kiểm thử.
- `guide/huong_dan_SubmissionLock_v1_5.tex` - hướng dẫn LaTeX IEEE một cột.
- `guide/huong_dan_SubmissionLock_v1_5.pdf` - PDF đã compile và kiểm tra render.
- `outputs_template_submission_lock/` - schema CSV cần giữ.

Các tool cũ được giữ để tái lập lịch sử v1.1-v1.4; không dùng chúng thay cho `run_submission_lock_pipeline.py` trong lần chạy v1.5.
