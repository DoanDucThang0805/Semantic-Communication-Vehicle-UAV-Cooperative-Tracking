# Hướng cải tiến đã khai báo: v1.5.1

Ngày 07/09/2026. Phiên bản mới tách riêng v1.5 đang chạy. Không sửa các kết quả đã xem, không hạ gate và không cam kết PASS khi chưa có bằng chứng.

## Phát hiện từ code v1.5

1. Magnitude expert học log1p(y/s) rồi expm1 trung bình dự đoán: nghịch đảo của trung bình log không phải trung bình số học. Score được gọi là conditional expected utility nhưng chưa đúng ý nghĩa này.
2. Classifier gộp zero vào non-beneficial, trong khi negative expert chỉ học y<0. Dùng (1-p_positive)*m_negative tính nhầm cả phần xác suất zero thành tác hại.
3. Magnitude fallback dùng mean không có sequence weights; fit lại cùng object không xóa các expert cũ. Cả hai có thể cho hành vi không nhất quán với tập train hiện tại.
4. Feature còn thiếu độ đồng thuận box/confidence giữa sender và receiver. Đây là giả thuyết cải thiện, chưa có ablation chứng minh.
5. Reuse labels chưa gắn với hash input, code và file labels trong run signature. Checkpoint fold đánh dấu hoàn tất ngay sau fit, trước replay. Evaluator lỗi bị đổi thành NaN. Frontier bỏ sequence không có support mà không ghi lý do.
6. PDF v1.5 mô tả gate quyết định theo OOF; code còn bắt T2 validation đạt. v1.5.1 giữ điều kiện T2 của code, không gỡ gate để cứu kết quả; README sẽ nói rõ.

## Thiết kế sẽ triển khai

- Classifier ba trạng thái: harmful / zero / beneficial. Score p_positive*m_positive - p_negative*m_negative; zero đóng góp đúng 0.
- Extra Trees vẫn tạo phân hoạch từ log-magnitude để giảm ảnh hưởng đuôi lớn lên phép chia; giá trị mỗi lá được ước lượng lại bằng trung bình số học magnitude gốc với trọng số train. Không dùng nghịch đảo trung bình log để gọi là expected magnitude.
- Giữ 400 cây, depth=10, leaf=20, max_features=0.65, sequence weighting. Imputation, scale và leaf means chỉ fit trong từng tập train/fold.
- Thêm 11 features box tương đối; giữ loại bỏ absolute XYZ. Cùng hàm feature cho label và replay; candidate qua codec ở cả hai đường.
- Batch inference theo frame, một thread mỗi expert khi predict; giữ scheduler top-K score>0 và token bucket.
- Bảo vệ output signature và checksum checkpoint. Reuse chỉ với provenance v1.5.1 khớp đầy đủ; không tự coi label v1.4/v1.5 là tương thích.
- Báo mọi sequence không có common achieved-bitrate support, không ngoại suy hoặc đổi rate. Giữ phép CI/gate frontier v1.5, bổ sung báo coverage; không mang gate coverage=25 riêng của v1.4.2 sang.

## Kiểm chứng

Unit tests có dữ liệu phản ví dụ cho Jensen bias, zero inflation, weights/fallback, refit và train-only preprocessing; so feature offline/online; kiểm tra checksum và reuse. Chạy toàn bộ tests, rồi smoke T0-T7 và resume trên fixture. Kết quả fixture chỉ xác nhận phần mềm. So sánh thực nghiệm cần lần chạy mới độc lập về output, vẫn ghi previously_seen development, không fresh confirmation.
