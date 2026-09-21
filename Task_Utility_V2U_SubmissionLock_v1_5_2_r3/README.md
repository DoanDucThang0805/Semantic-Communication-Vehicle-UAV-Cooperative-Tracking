# Submission Lock v1.5.2-r3

Bản phát triển riêng từ r2. Mọi code, cấu hình, mô hình, checkpoint và log mới nằm trong thư mục r3. Không ghi đè r2, không nạp trọng số utility đã huấn luyện ở r2.

Mục tiêu: PASS cả **validation cố định T2–T4** và **OOF T5–T7**. Chưa có kết quả thật của r3 tại thời điểm viết tài liệu; sửa code không đồng nghĩa với đã PASS.

## Tài liệu phương pháp

- `guide/phuong_phap_submissionlock_v1_5_2_r3_ieee.pdf`: bản PDF A4 hai cột theo phong cách IEEE, trình bày độc lập phương pháp, công thức toán và kiến trúc mô hình đề xuất gồm huấn luyện offline, ensemble bốn nhánh và suy luận online.
- `guide/phuong_phap_submissionlock_v1_5_2_r3_ieee.html`: nguồn có thể chỉnh sửa và xuất lại PDF.
- `guide/bao_cao_ket_qua_thu_nghiem_submissionlock_v1_5_2_r3_ieee.pdf`: báo cáo kết quả A4 theo phong cách IEEE, đối chiếu đầy đủ gate T0–T8, fixed-validation, OOF, channel stress và role-test.
- `guide/bao_cao_ket_qua_thu_nghiem_submissionlock_v1_5_2_r3_ieee.html`: nguồn chỉnh sửa của báo cáo kết quả.

## Thay đổi chính

1. **Sửa vận tốc có nhìn tương lai:** thay `np.gradient` bằng sai phân lùi theo sequence/agent/sender-track. Frame đầu của mỗi track có vận tốc bằng 0. Tái sử dụng box detector v1.3, chỉ tạo bảng observations mới và tạo lại nhãn temporal utility. GT và vai trò sequence giữ nguyên.
2. **Bổ sung dự đoán utility trực tiếp:** kết hợp hai đầu dự đoán của r2, một regressor HistGradientBoosting dự đoán utility có dấu, và một dự đoán từ xác suất × độ lớn trung bình của tập train.
3. **Học trọng số bằng dữ liệu train:** ba fold nội bộ theo sequence tạo dự đoán để học trọng số không âm, tổng bằng 1. Hàm mục tiêu xét cả sai số utility và dấu lợi/hại. Sau đó huấn luyện lại các đầu dự đoán trên toàn bộ phần train được phép dùng.
4. **Báo cáo đầy đủ mục tiêu mới:** giữ ngưỡng Spearman ≥ 0,20, AUROC ≥ 0,62, CI 95% có cận dưới > 0 so với cả bốn baseline; r3 yêu cầu đồng thời T2–T7. Ba gate OOF theo PDF vẫn được báo riêng.

Chi tiết công thức, phạm vi huấn luyện và giới hạn diễn giải: [DESIGN_R3.md](DESIGN_R3.md).

## Cách chạy

Từ thư mục workspace `rba_semantic`:

```bash
venv/bin/python Task_Utility_V2U_SubmissionLock_v1_5_2_r3/tools/run_v152_r3.py --resume --stop-after T7
```

Runner tự chuẩn bị `work_real/R4_causal_r3/` từ box detector trong `Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/`. Không chạy lại mạng detector. Nhãn r2 không được dùng lại vì dữ liệu vận tốc đã thay đổi.

Để ghi báo cáo tiến độ mỗi giờ trong khi pipeline đang chạy:

```bash
venv/bin/python Task_Utility_V2U_SubmissionLock_v1_5_2_r3/tools/supervise_v152_r3.py
```

Không khởi động cả hai lệnh đồng thời. Supervisor có khóa để tránh hai supervisor cùng chạy. Pipeline tiếp tục các bước đã định đến T7, kể cả khi một gate trước đó FAIL; không tự đổi mô hình hay ngưỡng khi thấy FAIL. Nếu tiến trình gặp lỗi, supervisor ghi mã lỗi và dừng; `--resume` chỉ dùng lại checkpoint có checksum và chữ ký phù hợp. Thay đổi code/config/input cần một thư mục kết quả mới.

Các vị trí chính:

- `configs/task_utility_submission_lock_v1_5_2_r3.yaml`: cấu hình thí nghiệm thật.
- `work_real/SUBMISSION_LOCK_v1_5_2_r3/`: toàn bộ kết quả T0–T7 của r3.
- `work_real/v152_r3_run.log`: log chạy thật qua supervisor.
- `work_real/v152_r3_run_status.json`: trạng thái tiến trình, cập nhật mỗi giờ và lúc dừng.
- `work_real/v152_r3_progress_latest.md`: gate hiện có; PENDING là chưa có kết quả.
- `work_real/v152_r3_hourly_progress.jsonl`: lịch sử kiểm tra theo giờ.
- `work_real/r3_registration.json`: dấu vết code/config/dữ liệu trước khi chạy thật.

## Kiểm tra phần mềm

```bash
cd Task_Utility_V2U_SubmissionLock_v1_5_2_r3
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ../venv/bin/python -m unittest discover -s tests -v
../venv/bin/python tools/smoke_v152_r3.py
```

Smoke test dùng dữ liệu tổng hợp, mô hình nhỏ và ít mức rate để kiểm tra T0–T7, serialize, tách fold, checkpoint/resume. PASS phần mềm **không phải** PASS khoa học trên dữ liệu thật. Các module, cấu hình và test phiên bản trước được giữ làm kiểm tra hồi quy; entry point r3 là `run_v152_r3.py`.

Tập official `val` gồm 9 sequence có role `test` đã được xem ở r2. Không đưa tập này vào học trọng số hay chọn cấu hình r3. Nếu đánh giá lại, đó là kiểm tra bổ sung trên dữ liệu đã thấy, không phải xác nhận độc lập mới.
