# Submission Lock v1.5.2

Bản tổng hợp mới từ v1.5 và v1.5.1, ngày 08/09/2026. Đọc [thiết kế đã đăng ký](DESIGN_V1.5.2.md) và [bảng so sánh kết quả nguồn](reports/comparison_v15_v151.csv).

## Predictor

Một policy duy nhất dùng `score = 0.5 * robust_core + 0.5 * arithmetic_box`:

- Robust core: 23 feature tương đối của v1.5, magnitude log; giữ sửa zero/weights/refit của v1.5.1.
- Arithmetic box: 34 feature của v1.5.1, weighted arithmetic leaf means.
- Hai nhánh huấn luyện mới bằng tập train của T2/từng fold, không nạp final model hay chọn kết quả CSV cũ.
- 50/50 cố định, không tìm weight/threshold/rate theo validation/OOF. Tổng score là một utility proxy, không tuyên bố kỳ vọng số học không thiên lệch.
- Cùng packet, target, tracker, evaluator, top-K positive-only và ngưỡng PASS. Chi phí model/inference tăng do có hai nhánh.

File chính: `src/rba_v2u/submission_blend.py`, factory tại `submission_predictor.py`, config `configs/task_utility_submission_lock_v1_5_2.yaml`.

## Chạy và theo dõi

Từ thư mục bản v1.5.2, dùng Python của môi trường đã cài dependencies:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 ../venv/bin/python -m unittest discover -s tests -v
../venv/bin/python tools/smoke_v152.py
../venv/bin/python tools/run_v152.py --stop-after T0
../venv/bin/python tools/run_v152.py --resume --stop-after T2
../venv/bin/python tools/run_v152.py --resume --stop-after T7
```

Hoặc `../venv/bin/python tools/supervise_v152.py` để chạy T0–T7 với báo cáo mỗi giờ. Không khởi động runner trực tiếp khi supervisor đang chạy. Kiểm tra PID/exit code trong `work_real/v152_run_status.json`, log `work_real/v152_run.log`, báo cáo `work_real/v152_progress_latest.md`. Supervisor ghi file, không gửi thông báo chat.

Input mặc định là R4_protocol_v2 của RealHF v1.3. Output riêng `work_real/SUBMISSION_LOCK_v1_5_2/`. T1 sinh lại để có provenance của code mới; không sửa output v1.5/v1.5.1. Thay code/config/input thì dùng output mới; resume kiểm tra checksum.

## Đọc kết quả

- Gate dùng **utility score của fixed_blend**, không dùng classifier AUROC hay score từng nhánh.
- `T2_branch_metrics.csv` và `T5_OOF_branch_metrics.csv` có ba hàng để chẩn đoán; chỉ fixed_blend có `used_for_gate=True`. Không có chọn nhánh theo kết quả.
- PDF mục VII nêu ba gate OOF. Code vẫn giữ điều kiện validation predictor của bản cũ; không gỡ gate T2 để cứu kết quả.
- Frontier báo đầy đủ sequence không có common bitrate support; không ngoại suy.
- Stage T6 là loss/deadline stress, còn mã gate T6 trong bảng T7 là primary OOF. Đọc cột name để tránh nhầm.
- `complete=true` là chạy xong, không phải PASS; xem `status`, `submission_ready` và gate CSV.
- Dữ liệu development previously seen. Không có fresh independent confirmation. Không bảo đảm phiên bản mới sẽ đạt tất cả gate.

`guide/`, các config/release note/assessment mang tên v1.4/v1.5/v1.5.1 là tài liệu lịch sử được kế thừa, không phải hướng dẫn hay kết quả của v1.5.2. Kiểm chứng bản hiện tại ghi tại `VALIDATION_V1.5.2.md`.
