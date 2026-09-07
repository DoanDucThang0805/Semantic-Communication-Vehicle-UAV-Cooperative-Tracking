# Hướng dẫn bổ sung v1.4.2

Ngày tạo: 06/09/2026. PDF v1.4 vẫn quy định các điều kiện khoa học; tài liệu này khai báo thay đổi và lệnh phiên bản mới.

## Lý do

v1.4 chọn Extra Trees với Spearman validation 0.2319, AUROC 0.5768; OOF Spearman 0.2677, AUROC 0.5968. CI AMOTA tại 140 bit/s đều chứa 0. v1.4.1 cũng chưa đạt gate. Không sửa kết quả cũ hoặc hạ ngưỡng để đổi status.

v1.4.2 kiểm tra giả thuyết rằng thông tin chất lượng box tương đối còn thiếu và loss bình phương trên utility có đuôi lớn làm giảm khả năng xếp hạng gần 0. Đây là giả thuyết phát triển phương pháp, chưa phải nguyên nhân đã chứng minh. Phép asinh đổi cách hồi quy và có thể giảm chất lượng utility kỳ vọng; downstream phải đánh giá lại đầy đủ.

## Quy trình

1. Chạy toàn bộ unit tests. Có FAIL thì sửa trước khi chạy dữ liệu thật.
2. `python tools/run_v142.py --stop-after T0`: audit input và tạo run signature.
3. `python tools/run_v142.py --resume --stop-after T2`: sinh lại nhãn, train hai model với cấu hình khai báo; chọn đúng quy tắc validation.
4. `python tools/run_v142.py --resume`: tiếp tục T3–T7, kể cả T2 không đạt gate.
5. Đọc bảng gate và status; không suy ra PASS từ việc chạy xong.

Mất điện: dùng đúng lệnh với `--resume`. Code/config/input đổi: output mới. Không thêm feature/tuning sau khi đọc OOF trong cùng thí nghiệm. Nếu cần thay đổi tiếp, khai báo phiên bản mới và giữ lịch sử kết quả đã mở.

## Điều kiện khóa

| Điều kiện | Ngưỡng bắt buộc |
|---|---|
| Predictor validation | Spearman >= 0.20 và AUROC >= 0.62 |
| Predictor OOF | Spearman >= 0.20 và AUROC >= 0.62 |
| AMOTA OOF tại 140 bit/s | CI 95% có cận dưới > 0 với từng baseline |
| Frontier AMOTA OOF | CI 95% có cận dưới > 0 với từng baseline |
| Baseline | uncertainty, innovation, KLD, ECD, đầy đủ cả bốn |

Giữ 2.000 bootstrap ghép cặp theo sequence và 5 fold theo sequence. CI chứa 0 là FAIL. AMOTA tổng hợp trajectories và AMOTA trung bình theo sequence là hai phép tổng hợp khác nhau; không trộn chúng trong CI.

## Phạm vi T6

Lưu `T6_fixed_decisions.csv.gz` làm tập lựa chọn cố định. Mọi scenario dùng chính tập đó; loss/deadline chỉ thay delivery. Giữ decisions từng scenario để audit. `T6_stress_protocol.json` mô tả mô hình delay.

Delay <= 120 ms chưa tạo cập nhật đến muộn: gói hợp lệ được áp dụng trong frame gốc. Không dùng kết quả này tuyên bố chịu trễ thực hoặc channel-adaptive scheduling.

## Mức bằng chứng

25 development sequences đã được xem trong các phiên bản trước. Nếu đạt gate, ghi rõ sequence-disjoint cross-fitted development evaluation. Chỉ external chưa từng dùng mới cung cấp independent confirmation. Không đổi previously_seen thành fresh cho dữ liệu cũ. Code từ chối fresh nếu ID sequence trùng development; người sử dụng vẫn phải khai báo trung thực lịch sử dữ liệu.
