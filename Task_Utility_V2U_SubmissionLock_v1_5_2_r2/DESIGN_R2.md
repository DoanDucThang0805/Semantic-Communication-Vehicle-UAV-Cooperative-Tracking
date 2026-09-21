# v1.5.2-r2: giữ hai nhánh, sửa độ ổn định của magnitude

Đăng ký ngày 08/09/2026, trước đánh giá dữ liệu thật r2. Đây là revision riêng của v1.5.2 theo yêu cầu sửa thêm các điểm chưa PASS. Bản v1.5.2 50/50 đang chạy được giữ nguyên để so sánh; không thay code/output đang chạy.

## Bằng chứng dùng để xác định vấn đề

Đã đọc PDF `../Task_Utility_V2U_SubmissionLock_v1_5/guide/bao_cao_ket_qua_thu_nghiem_submissionlock_v1_5.pdf` và đối chiếu CSV của v1.5/v1.5.1.

- V1.5: OOF utility AUROC 0.615006, classifier AUROC 0.633767; primary AMOTA CI 3/4, frontier 4/4.
- V1.5.1: OOF utility AUROC 0.613389, classifier AUROC 0.644767; primary AMOTA CI 4/4, frontier 3/4.
- V1.5.1 calibration OOF: nhóm score thấp nhất có prediction mean -0.884617 nhưng target mean -0.586692. Có vùng magnitude dự đoán quá mạnh; ở sequence khác vẫn có thể dự đoán thiếu tác hại.
- Fold 2 thấp ở cả hai bản; v1.5.1 có Spearman 0.123183, AUROC 0.521174 tại fold này. Không loại sequence hoặc đổi split để né fold khó.
- Classifier AUROC cao hơn không chứng minh thay score bằng xác suất sẽ cải thiện tracking. Xác suất và utility có đơn vị/mục tiêu khác nhau; giữ dấu và biên độ utility trong score.

Điều chỉnh cách đọc PDF: frontier v1.5 thực tế có n_sequences=24 trong CSV, dù tiêu đề bảng nêu 25. T6 thực tế dùng validation model/10 validation sequences, không phải final T7 model trên 25 sequence như phần mô tả. CSV/code được dùng làm bằng chứng cho các chi tiết này. Official-val/test không được coi tự động là fresh chỉ dựa vào một run không nhận external input.

## Sửa bổ sung đã chọn

Giữ nguyên hai feature views và blend 50/50 của v1.5.2. Gọi score đó là L. Xác suất âm/zero/dương cũng được giữ nguyên. Từ tập train của model hiện tại, tính magnitude trung bình có trọng số sequence cho nhãn dương và âm: mu_plus, mu_minus.

Score prior G = p_positive * mu_plus - p_negative * mu_minus.

Score r2 = G + beta * (L - G), với beta trong [0,1]. Tương đương kéo mỗi magnitude cục bộ về magnitude trung bình train; utility zero vẫn đóng góp 0. Beta=1 giữ score v1.5.2; beta=0 dùng xác suất hiện tại cùng biên độ trung bình train. Không đổi threshold gửi score>0.

### Học beta chỉ bên trong tập train

1. Chia sequence của tập train hiện tại thành **3 inner folds** bằng SHA-256 của seed/sequence. Không chia ngẫu nhiên từng row.
2. Mỗi inner fold fit hai nhánh và tính mu_plus/mu_minus chỉ bằng các inner-train sequences; dự đoán L và G cho inner-held-out sequences.
3. Ghép dự đoán inner-OOF; tìm beta bằng nghiệm đóng của weighted squared utility error cộng regularization hướng về beta=1. Mỗi sequence có tổng trọng số bằng nhau.
4. Regularization cố định: `lambda = 0.1 * weighted_mean((L-G)^2)`; `beta = clip((weighted_mean((L-G)*(y-G))+lambda)/(weighted_mean((L-G)^2)+lambda),0,1)`.
5. Fit lại hai nhánh trên toàn bộ tập train hiện tại; lưu beta cùng các prior means tính từ tập train đó. Validation/test chỉ gọi predict.

Beta là một tham số model học từ train, không phải hệ số chọn bằng validation/outer OOF/AMOTA. Không grid search, không đổi 0.1/3 folds sau khi xem kết quả. Nếu ít hơn 3 sequence hoặc hai score không khác nhau, giữ beta=1; không thay bằng row-wise split.

Mục tiêu sửa: giảm biến động magnitude và sai số score khi chuyển sequence, hy vọng cải thiện AUROC và frontier uncertainty mà vẫn giữ tín hiệu utility. Đây là giả thuyết có kiểm chứng, không bảo đảm PASS. Một hệ số toàn cục không thể sửa mọi lỗi classifier/fold khó; việc fit trên inner folds nhỏ hơn cũng có thể không khớp hoàn toàn final model.

## Giữ những gì và kiểm tra những gì

- Giữ core23/log từ v1.5 và box34/arithmetic từ v1.5.1, sửa zero/weighted fallback/refit/train-only preprocessing.
- Giữ target, tracker, codec, evaluator, 208 bit, 140 bit/s, rate grid, bốn baseline và 2000 bootstrap 95%. Không ngoại suy frontier hoặc thay dữ liệu/sequence.
- Giữ gate T2 của code và ba gate OOF theo PDF. Không thay utility-score AUROC bằng classifier AUROC.
- Pipeline xuất T2_shrinkage_audit.json, audit mỗi outer fold và final audit. Có inner train/held-out sequence IDs, beta, prior means và objective; kiểm tra được không có outer test sequence đi vào fit.
- Branch metrics có shrunk_blend, unshrunk_blend, robust_core, arithmetic_box; chỉ shrunk_blend dùng cho gate. Không chọn nhánh dựa trên bảng chẩn đoán.
- Nested training làm tăng chi phí fit. Inference chỉ thêm phép tính scalar; không giữ/đánh giá lại inner models online.
- Code/config/output riêng tại `Task_Utility_V2U_SubmissionLock_v1_5_2_r2`; T1 sinh lại theo provenance mới. Chưa có kết quả dữ liệu thật r2 tại lúc đăng ký thiết kế.

Đây vẫn là development trên dữ liệu previously seen từ nhiều phiên bản. PASS OOF, nếu đạt, không trở thành fresh independent confirmation.
