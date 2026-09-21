# Submission Lock v1.5.2-r2

Revision bổ sung của v1.5.2 theo yêu cầu giữ ưu điểm hai bản và sửa thêm những gate chưa đạt. Đọc [thiết kế r2](DESIGN_R2.md). Bản v1.5.2 50/50 đang chạy được giữ nguyên để đối chiếu; output r2 riêng hoàn toàn.

## Thay đổi

Hai nhánh robust core23/log và arithmetic box34 vẫn trộn 50/50. R2 thêm **shrinkage magnitude học từ train**: score = prior + beta * (score_50_50 - prior). Prior dùng xác suất hiện tại và magnitude trung bình có trọng số sequence của train. Beta trong [0,1] được học bằng ba inner folds theo sequence và weighted squared utility error, có regularization 0.1 hướng về beta=1. Không dùng validation/outer OOF/AMOTA để chọn hệ số, không đổi threshold/rate.

T2 fit bằng 15 train sequences; T5 mỗi outer fold fit bằng 20 sequence còn lại. Inner folds chỉ chia các sequence đã được phép train. Imputation, scale, prior và hai nhánh đều fit từ tập train tương ứng. Audit xuất đầy đủ train/held-out IDs và beta. Model có ít hơn 3 sequence giữ beta=1; không thay sequence split bằng row split.

Mục tiêu là giảm biến động magnitude khi chuyển cảnh, không bảo đảm tăng AUROC/frontier hoặc giữ được mọi gate primary đã đạt ở v1.5.1. Cấu hình mới được đăng ký trước đánh giá r2.

## Chạy

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 ../venv/bin/python -m unittest discover -s tests -v
../venv/bin/python tools/smoke_v152_r2.py
../venv/bin/python tools/run_v152_r2.py --stop-after T0
../venv/bin/python tools/run_v152_r2.py --resume --stop-after T7
```

Supervisor: `../venv/bin/python tools/supervise_v152_r2.py`. Không chạy runner trực tiếp song song cùng output. Log `work_real/v152_r2_run.log`, trạng thái PID/exit code `work_real/v152_r2_run_status.json`, tiến độ mỗi giờ `work_real/v152_r2_progress_latest.md`. Supervisor chỉ ghi file, không gửi thông báo chat.

Input vẫn R4_protocol_v2, output `work_real/SUBMISSION_LOCK_v1_5_2_r2`. T1 sinh lại nhãn theo provenance mới. Không sửa output/code của các phiên bản trước.

## Artifact mới và cách kết luận

- `T2_shrinkage_audit.json`, `T5_crossfit/fold_*/shrinkage_audit.json`, `T7_final_shrinkage_audit.json`: kiểm tra beta và tách sequence khi fit.
- Branch metrics có 4 hàng: shrunk_blend, unshrunk_blend, robust_core, arithmetic_box. **Chỉ shrunk_blend dùng cho gate**; không chọn nhánh sau khi xem bảng.
- Giữ 208 bit, H=5, gamma=0.9, target/tracker/codec/evaluator, 140 bit/s, full rate grid, bốn baseline, bootstrap 2000/95%, gate validation predictor và ba gate OOF.
- Không đổi classifier AUROC thành utility-score AUROC để tính PASS. Frontier vẫn báo coverage và không ngoại suy.
- T0–T7 chạy xong không có nghĩa scientific PASS. Development đã xem nhiều lần; không gọi là fresh independent confirmation.

Code mới tại `src/rba_v2u/submission_shrinkage.py`. Config hiện tại `configs/task_utility_submission_lock_v1_5_2_r2.yaml`. Tài liệu/config mang tên phiên bản trước là lịch sử, không mô tả kết quả r2. Xem `VALIDATION_R2.md` cho kiểm chứng hiện tại.
