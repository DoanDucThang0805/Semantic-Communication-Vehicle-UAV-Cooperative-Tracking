# Đánh giá v1.5 và lần kiểm chứng v1.5.1

Đọc trực tiếp `../Task_Utility_V2U_SubmissionLock_v1_5/guide/huong_dan_SubmissionLock_v1_5.pdf` và các CSV trong `work_real/SUBMISSION_LOCK_v1_5` của bản đó, ngày 07/09/2026. Báo cáo tự động có timestamp và số cụ thể tại `work_real/v15_assessment_latest.md`.

## Kết luận tại thời điểm kiểm tra

Chưa đủ điều kiện công nhận PASS. V1.5 đang chạy T5, chưa có OOF aggregate và marker hoàn tất. Các kết quả dưới đây là **validation 10 sequence**, không phải OOF 25 sequence.

| Kiểm tra validation | Kết quả | Đánh giá với ngưỡng khóa |
|---|---:|---|
| Spearman | 0.316849 | Đạt 0.20 |
| AUROC của utility score | 0.609754 | Chưa đạt 0.62 |
| Primary AMOTA CI so uncertainty | [-0.280124, 0.212840] | Chưa dương |
| Primary AMOTA CI so innovation | [-0.009966, 0.384440] | Chưa dương |
| Primary AMOTA CI so KLD | [0.002634, 0.276941] | Dương |
| Primary AMOTA CI so ECD | [-0.002931, 0.252239] | Chưa dương |
| Frontier CI so uncertainty | [-0.299705, 0.610909] | Chưa dương |
| Frontier CI so innovation | [-0.205213, 0.838059] | Chưa dương |
| Frontier CI so KLD | [0.268163, 1.099309] | Dương |
| Frontier CI so ECD | [0.319940, 1.241566] | Dương |

AMOTA 140 bit/s = 10.698491; oracle headroom recovery = 74.305%. Đây là mức trung bình/diagnostic, không thay thế điều kiện CI dương với đủ bốn baseline. So với v1.4.2, validation Spearman tăng từ 0.305870 lên 0.316849 nhưng AUROC chỉ từ 0.608815 lên 0.609754; chưa giải quyết gate phân loại.

PDF mục VI nói quyết định cuối dựa T5, mục VII quy định ba gate OOF. Code v1.5 còn bắt T2 validation predictor phải đạt; v1.5.1 giữ điều kiện nghiêm hơn này và báo riêng, không sửa ngưỡng hoặc bỏ gate để cứu kết quả.

## Nguyên nhân có bằng chứng và giới hạn suy luận

1. Nghịch đảo trung bình log-magnitude không bằng trung bình magnitude gốc. V1.5 dùng `expm1` trên dự đoán log nhưng gọi kết quả là expected magnitude. Đây là vấn đề toán học có phản ví dụ trong unit test. Validation nhóm score không dương có target trung bình -0.265944 nhưng score trung bình -0.168738; quan sát phù hợp với thiếu ước lượng tác hại, song chưa chứng minh chỉ một lỗi này gây ra toàn bộ khoảng cách.
2. Công thức v1.5 gán phần xác suất zero vào nhánh harm mặc dù expert harm chỉ fit y<0. Zero có 124/8627 mẫu train và 131/5567 mẫu val. Sửa đúng công thức là cần thiết, nhưng zero chỉ chiếm khoảng 1–2%, không nên coi đây là nguyên nhân chính đủ để PASS.
3. Generalization chưa ổn định: sequence `2025-07-17-17-07_6` có AUROC 0.472716; `2025-07-18-12-10_3` có AUROC 0.379032, latter chỉ có 8 positive/318 candidate nên AUROC riêng sequence cũng có độ bất định lớn. Không loại sequence, không đổi split hoặc dùng sequence ID làm feature để che điểm yếu.
4. Utility phải ước lượng giá trị cập nhật vào receiver, không chỉ chất lượng sender. Bổ sung độ đồng thuận box/confidence và innovation trong hệ trục receiver là giả thuyết có cơ sở từ đầu vào hiện có. Chưa có ablation chứng minh mức đóng góp của từng feature.

## Bản sửa đưa vào kiểm chứng

Bản v1.5.1 đã triển khai predictor ba trạng thái, weighted arithmetic leaf means, weighted fallback và reset khi refit; thêm 11 feature tương đối qua cùng đường codec offline/online. Giữ 400 cây, depth 10, leaf 20, weighting theo sequence, median/scale chỉ học từ train. Không thêm vòng thử cấu hình dựa trên các kết quả đang đọc.

Code/config khoa học khớp chữ ký T0 đã đăng ký trước đó:
`e675eb47eefe6f094268915b699597071f9ed463a76eddb4111b3c5bbca06deb`.
Các thay đổi bổ sung lần này là công cụ đọc gate và supervisor ghi tiến độ; không thay predictor đã đăng ký hoặc output v1.5. T1 v1.5.1 sinh lại nhãn vì feature mới; không tái sử dụng nhãn cũ thiếu provenance. Sau đó chạy T2–T7 để thu đủ predictor, primary, frontier và robustness.

Vì đã xem dữ liệu development từ các bản trước, kết quả bản sửa là nghiên cứu tiếp trên dữ liệu previously seen. Dù OOF đạt cũng không được gọi là xác nhận fresh độc lập. Không thể bảo đảm PASS trước khi có kết quả thực nghiệm.
