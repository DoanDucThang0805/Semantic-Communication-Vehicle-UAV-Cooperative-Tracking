# Release notes v1.4

- Chuyển D4 oracle thành temporal supervision `u^(5)` với `gamma=0.9`.
- Nhãn chỉ dùng GT/future frame ngoại tuyến; online predictor chỉ dùng 26 biến khả dụng tại thời điểm quyết định.
- Thêm hai predictor tabular định trước: Random Forest và Extra Trees; chọn trên validation theo Spearman -> AUROC -> RMSE, không dùng AMOTA để chọn kiến trúc.
- Thêm `temporal_tu` vào cùng token bucket 208 bit và cùng receiver association với baseline.
- T1 ghi nhãn theo từng sequence bằng file nguyên tử và checkpoint riêng; mất điện chỉ tính lại sequence chưa hoàn tất.
- T3/T5/T6 checkpoint theo policy-rate/fold/scenario; `--resume` kiểm tra hash code+config+input.
- T5 bổ sung 5-fold sequence cross-fitting để đánh giá predictor/policy ngoài mẫu theo sequence.
- T7 chỉ báo `PAPER_LOCKED_CONFIRMATORY` khi có external dataset được đánh dấu `fresh` và CI chính qua gate; dữ liệu đã xem trước không được nâng cấp thành fresh test.
- 27/27 unit tests PASS; synthetic end-to-end T0-T7 và resume PASS.
