# Submission Lock v1.5.1

Bản cải tiến riêng từ v1.5, tạo ngày 07/09/2026. Không sửa phiên bản hoặc lần chạy v1.5. Các sequence development đã được xem trong nghiên cứu trước; không phải fresh confirmation.

Đọc [phân tích và thiết kế](IMPROVEMENT_PLAN_V1.5.1.md) trước khi chạy. Kiến trúc/config mới được khai báo trước lần đánh giá v1.5.1, không lựa chọn model bằng AMOTA/OOF.

## Sửa predictor

- Phân biệt ba trạng thái harmful/zero/beneficial. Score là `p_positive * mean_positive - p_negative * mean_negative`; utility bằng 0 đóng góp đúng 0.
- Cây học phân hoạch từ `log1p(magnitude/scale)`, nhưng mỗi lá dự đoán **trung bình magnitude gốc có trọng số**. Tránh gọi nghịch đảo trung bình log là kỳ vọng số học.
- Fallback cho lớp ít mẫu dùng weighted mean, và fit lại xóa expert cũ. Có thể xử lý fold chỉ có một trạng thái mà không tạo nhãn giả.
- Tập 34 feature bỏ absolute XYZ, bổ sung 11 biến so sánh box/confidence/innovation với receiver. Hàm dùng chung cho label và online, candidate qua cùng codec.
- Imputation median, scale, cây và leaf means chỉ học từ tập train của từng model/fold. Không dùng scaler cho X vì đây là tree model.
- Giữ Extra Trees 400 cây, depth=10, min_leaf=20, max_features=0.65 và cân bằng sequence. Inference batch theo frame, một thread mỗi expert.

## Protocol và độ tin cậy

Giữ 208 bit, receiver/tracker/evaluator của v1.5, H=5, gamma=0.9, loss weights 1/1/1/0, 140 bit/s primary, grid 80–2200, bốn baseline, 2000 bootstrap và CI 95%. Scheduler vẫn top-K score dương theo token bucket.

PDF v1.5 mô tả gate quyết định bằng OOF nhưng code v1.5 còn yêu cầu predictor validation đạt. Bản này **giữ điều kiện T2 của code**: validation và OOF đều phải đạt Spearman >= 0.20, AUROC >= 0.62, cùng primary/frontier CI dương. Không bỏ T2 để đổi FAIL thành PASS.

Frontier giữ định nghĩa và gate v1.5 trên common achieved-bitrate support. Bảng support ghi cả sequence bị loại và lý do; CI ghi số sequence tổng/hợp lệ/bị loại. Không ngoại suy và không áp thêm gate coverage=25 của v1.4.2. Bằng chứng chỉ áp dụng cho miền/sequence có support, phải báo coverage trong bài.

T6 giữ cùng scheduler nhưng chạy lại dưới loss/deadline, không cố định từng packet. Delay chỉ là deadline filter; không mô phỏng cập nhật đến muộn. Không tuyên bố channel-adaptive.

## Chạy

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
python tools/run_v151.py --stop-after T0
python tools/run_v151.py --resume --stop-after T2
python tools/run_v151.py --resume
```

Runner dùng `../Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/` và output `work_real/SUBMISSION_LOCK_v1_5_1/`. Có thể truyền đường dẫn input/output khác. Không cần chạy lại detector.

**T1 phải sinh lại** vì feature schema thay đổi. Reuse chỉ dành cho nhãn v1.5.1 có sidecar `.provenance.json` khớp hash input, code, target protocol và bytes của labels. Không reuse labels từ chính output hiện tại: resume bình thường không cần `--temporal-labels`.

Code/config/input/label nguồn đổi thì dùng output mới. Checkpoint kiểm tra hash artifact; model fold có checkpoint riêng, fold chỉ complete sau toàn bộ replay. Lỗi evaluator phải dừng để sửa, không lặng lẽ bỏ sequence khỏi CI.

Kết quả cuối nằm trong `TEMPORAL_LOCK_COMPLETE.json`: `complete=true` chỉ là chạy xong. Phải đọc status/gates. Unit tests và fixture không chứng minh PASS khoa học hoặc AMOTA tốt hơn v1.5.

## Đánh giá kết quả và theo dõi

Đọc [đánh giá v1.5 ngày 07/09](ASSESSMENT_V1.5_20260907.md) để xem từng gate validation, phần OOF còn thiếu và lý do sửa predictor. Công cụ sau chỉ đọc artifact và ghi báo cáo bên ngoài thư mục run:

```bash
python tools/review_submission_results.py --run-root work_real/SUBMISSION_LOCK_v1_5_1 --report work_real/v151_progress_latest.md
```

`tools/supervise_v151.py` chạy `run_v151.py --resume --stop-after T7`, ghi log `work_real/v151_run.log`, PID/exit code trong `work_real/v151_run_status.json`, và báo cáo mỗi giờ cùng báo cáo cuối. Có khóa ngăn chạy hai supervisor; không khởi động thêm runner trực tiếp khi supervisor đang chạy. `PENDING` nghĩa chưa có artifact, `FAIL` là đã có kết quả nhưng không đạt, `INVALID` là artifact không đủ/hợp lệ. Không có chức năng gửi thông báo vào chat.
