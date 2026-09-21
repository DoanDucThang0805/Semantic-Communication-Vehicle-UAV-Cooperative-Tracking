# Tổng hợp v1.5 và v1.5.1 → thiết kế v1.5.2

Đăng ký thiết kế ngày 08/09/2026, trước khi đánh giá v1.5.2 trên dữ liệu thật. Hai kết quả cũ đã xem; đây là một thí nghiệm development mới trên previously seen sequences, không phải vòng xác nhận độc lập.

## Bằng chứng đã đọc từ hai lần chạy hoàn tất

| Chỉ số OOF | v1.5 | v1.5.1 |
|---|---:|---:|
| Spearman utility score | 0.294585 | 0.285371 |
| AUROC utility score | 0.615006 | 0.613389 |
| Classifier AUROC | 0.633767 | 0.644767 |
| MAE | 0.153574 | 0.174249 |
| RMSE | 0.402098 | 0.414024 |
| Primary AMOTA CI dương | 3/4 | 4/4 |
| Primary uncertainty CI | [-0.025546, 0.281780] | [0.014450, 0.414059] |
| Frontier AMOTA CI dương | 4/4 | 3/4 |
| Frontier uncertainty CI | [0.030532, 0.594337] | [-0.001909, 0.732404] |
| AMOTA gộp tại 140 bit/s | 10.212566 | 10.209906 |
| Bitrate thực tại 140 bit/s | 119.463487 | 115.171386 |

Nguồn: T2/T5/T7 và TEMPORAL_LOCK_COMPLETE.json trong hai thư mục `../Task_Utility_V2U_SubmissionLock_v1_5/work_real/SUBMISSION_LOCK_v1_5` và `../Task_Utility_V2U_SubmissionLock_v1_5_1/work_real/SUBMISSION_LOCK_v1_5_1`.

V1.5 có lỗi trạng thái: nhãn FRONTIER_ONLY không kiểm tra predictor trước; thực tế OOF AUROC vẫn dưới 0.62. Không coi chuỗi status thuận lợi hơn là predictor PASS. V1.5.1 giữ sửa lỗi này.

## Nhận định

- Không bản nào vượt trội đồng đều. V1.5 có sai số utility nhỏ hơn và frontier uncertainty chắc hơn; v1.5.1 qua primary uncertainty và có classifier AUROC tốt hơn.
- Cả hai đều FAIL AUROC score. Ghép hai model không có bảo đảm nâng AUROC lên 0.62.
- Arithmetic leaf means đúng nghĩa trung bình gốc nhưng có thể nhạy với tail và chuyển cảnh; inverse-log có thiên lệch nhưng là một score robust hữu ích để nghiên cứu. Đây là giả thuyết, chưa phải kết luận nhân quả từ ablation.
- Không thể ghép primary CSV của v1.5.1 với frontier CSV của v1.5 rồi gọi là v1.5.2: một policy duy nhất phải chạy lại toàn bộ rate/fold.

## Kiến trúc duy nhất được đăng ký

Hai nhánh cùng học H=5, gamma=0.9, utility gốc và cùng tập train trong mỗi fold:

1. **Robust core**: 23 feature tương đối của v1.5; magnitude lấy scale*expm1(dự đoán log). Classifier dùng ba trạng thái âm/zero/dương; giữ weighted fallback, reset khi refit và train-only imputation của v1.5.1. Đây không phải bản sao nguyên trạng v1.5 và không được gọi magnitude của nhánh này là arithmetic expectation.
2. **Arithmetic box**: giữ predictor 34 feature và weighted original-unit leaf means của v1.5.1.

Score duy nhất: `0.5 * robust_core_score + 0.5 * arithmetic_box_score`.

Hệ số 0.5 là lựa chọn cố định trước lần chạy, không tìm trên validation/OOF, không tối ưu theo AMOTA. Score cuối là blend của hai utility estimate, không tuyên bố là kỳ vọng số học không thiên lệch. Không trộn thêm xác suất phân loại vào score khác đơn vị để cố cứu AUROC.

Mỗi classifier/expert vẫn 400 cây, max_depth 10, min_samples_leaf 20, max_features 0.65. Tổng số cây và chi phí inference tăng vì có hai nhánh; batch inference theo frame được giữ. Không nạp final model cũ: train lại hai nhánh từ đầu trong T2 và từng fold OOF. Hai nhánh dùng cùng seed theo fold; không tìm seed tốt nhất.

Giữ schema label 37 feature, online model union 34 feature. Core bỏ 11 feature box trước imputation/fit/predict. Hai nhánh không dùng absolute XYZ, GT hoặc future trong feature. Imputation/scale/weights/leaf means chỉ học từ train của model hiện tại; X không dùng standard scaler vì cả hai là cây.

## Protocol, checkpoint và báo cáo

- Giữ tracker/evaluator/codec, 208 bit, receiver-only label roll-in, future UAV disabled, loss 1/1/1/0, 140 bit/s, full grid 80–2200, baseline và bootstrap/CI.
- Scheduler top-K score dương chạy trên blend; không chọn nhánh theo rate, sequence hay kết quả gate.
- Giữ gate T2 validation của code cùng ba gate OOF theo PDF; không hạ AUROC hoặc bỏ sequence để đạt gate.
- Frontier không ngoại suy; báo rõ coverage/exclusion. T6 giữ mô hình loss/deadline cũ.
- T2_branch_metrics.csv và T5_OOF_branch_metrics.csv chỉ chẩn đoán từng nhánh; gate chỉ dùng fixed_blend. Những bảng này không phải ablation đầy đủ về tracking và không kích hoạt chọn model.
- T1 sinh lại vì chữ ký code mới. Không giả mạo provenance để tái sử dụng nhãn/model cũ.
- Bản v1.5 và v1.5.1 được giữ nguyên. Output mới: work_real/SUBMISSION_LOCK_v1_5_2.

## Kiểm chứng trước chạy thật

Kiểm thử công thức blend, xác suất zero, hai feature views, train-only preprocessing, refit, serialize, query rỗng, index alignment, diagnostics và từ chối thay hệ số. Chạy toàn bộ unit tests, fixture T0–T7, resume/checksum và collector. Fixture chỉ kiểm chứng phần mềm. Kết luận cải thiện/PASS phải chờ dữ liệu thật của chính policy blend.
