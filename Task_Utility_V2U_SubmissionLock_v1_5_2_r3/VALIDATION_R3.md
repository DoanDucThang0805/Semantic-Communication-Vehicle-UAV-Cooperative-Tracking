# Kiểm tra phần mềm r3 — 11/09/2026

- Unit/integration suite: **75 tests, OK**, 52,046 giây. Log lưu tại `work_real/r3_unittest.log`.
- Pipeline tổng hợp: **T0–T7 hoàn tất** với mô hình nhỏ dành riêng cho test.
- Resume: checksum và thời gian sửa của mô hình T2 cùng năm mô hình outer fold không đổi.
- Chẩn đoán predictor: sáu nhánh, chỉ score cuối `risk_ensemble` dùng để xét gate.
- Tách fold: outer-held sequence không xuất hiện trong training audit hoặc các inner fold của mô hình tương ứng.
- Serialize: dự đoán giữ nguyên sau lưu/nạp.
- Vận tốc: kiểm tra không thay đổi quá khứ khi sửa frame tương lai; không nối qua sequence/track; bảo toàn thứ tự hàng.
- Tổng kết gate: OOF PASS không che việc validation cố định FAIL.
- Bộ thu thập kết quả: xuất đủ artifact và ZIP thử nghiệm.

Kết quả máy đọc: `work_real/v152_r3_smoke_verification.json`. Dữ liệu thử tổng hợp và log chi tiết nằm tại đường dẫn được ghi trong JSON này.

Chuẩn bị dữ liệu thật: 33.148 observations, 131.938 GT rows, giữ nguyên 15 train/10 val sequence. Tính lại vận tốc của 30.280 hàng; mọi cột khác giữ nguyên. GT có SHA-256 giống nguồn. Không chạy lại detector.

**Các PASS trên là kiểm tra phần mềm. Chưa phải kết quả PASS của thí nghiệm khoa học r3.** Kết quả thật phải đọc từ `work_real/SUBMISSION_LOCK_v1_5_2_r3/` khi các gate được tính xong.
