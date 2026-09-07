# Temporal Lock v1.4.2

Bản nghiên cứu tiếp theo của v1.4.1, tạo sau khi đã xem kết quả development của v1.4 và v1.4.1. **Chưa có cam kết PASS.** Đánh giá mới trên 25 sequence này vẫn là development/cross-fit, không phải xác nhận độc lập mới.

Giữ nguyên 208 bit/object, receiver batch Hungarian của v1.4.1, H=5, gamma=0.9, loss FN + FP + localization (lambda_ID=0), receiver-only label roll-in, primary 140 bit/s, reporting 100/300/900 bit/s, bốn baseline và mọi ngưỡng PASS. Hai họ model vẫn là Random Forest và Extra Trees; chọn trên validation theo Spearman, AUROC, RMSE. Không chọn bằng AMOTA hoặc kết quả OOF.

Thay đổi khai báo trước lần chạy v1.4.2:

- Thêm 11 features về box receiver, độ đồng thuận box, confidence và innovation theo hướng track. Chỉ dùng hai ước lượng hiện tại, không dùng GT.
- Dùng chung hàm feature cho nhãn và online replay, với candidate sau codec.
- Huấn luyện trong không gian `asinh(utility / scale)`, scale là median trị tuyệt đối các utility khác 0 của tập train của model đó. Predict trả utility về đơn vị gốc. Nhãn gốc và chỉ số đánh giá không đổi. Đây là thay đổi mục tiêu hồi quy, không bảo đảm tối ưu kỳ vọng utility hay AMOTA.
- Cân trọng số để mỗi sequence train có tổng trọng số bằng nhau.
- Predict theo batch cùng frame; inference tree dùng một thread. Replay độc lập dùng tối đa 3 process theo mặc định.
- Resume kiểm tra chữ ký và hash artifact; model fold có checkpoint riêng. Thay code/config/input bắt buộc output mới.
- T6 giữ đúng tập gói đã chọn trên validation ở kênh sạch. Delay chỉ là bộ lọc deadline 120 ms; chưa mô phỏng hàng đợi hoặc cập nhật đến muộn.
- Gate từ chối CI thiếu baseline, thiếu sequence, sai primary rate hoặc NaN.

Chạy từ thư mục này:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
python tools/run_v142.py --stop-after T0
python tools/run_v142.py --resume
```

Runner dùng bộ dữ liệu sibling `../Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/`, có hash khớp input của lần v1.4 đã đánh giá. Không cần chạy lại detector. Mặc định output là `work_real/TEMPORAL_LOCK_v1_4_2/`; có thể chỉ định `--output` và đường dẫn input. Không dùng lại checkpoint/model của v1.4 hoặc v1.4.1 trong output này.

Đọc `TEMPORAL_LOCK_COMPLETE.json` sau khi T7 hoàn tất. `complete=true` không có nghĩa PASS. Phương pháp chỉ khóa khi predictor validation và OOF đều đạt Spearman >= 0.20, AUROC >= 0.62, đồng thời CI AMOTA OOF tại 140 bit/s và frontier dương so với cả bốn baseline. T2 FAIL vẫn tiếp tục T3–T5 để đo downstream effect.

Xem [hướng dẫn bổ sung](guide/huong_dan_TemporalLock_v1_4_2.md) và [protocol khai báo](configs/task_utility_temporal_lock_v1_4_2.yaml).
