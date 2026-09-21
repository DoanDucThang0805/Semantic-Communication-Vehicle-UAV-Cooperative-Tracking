# Frozen external test: official val → role test

Theo yêu cầu ngày 2026-09-10, đánh giá model cuối v1.5.2-r2 trên cả 9 sequence có nhãn trong `data/V2U4Real/val` (2.474 frame ghép đủ hai agent). 25 sequence official train đã dùng để phát triển: 15 train + 10 validation, sau crossfit model cuối fit trên 25 sequence. `data/V2U4Real/test` không được dùng vì không có nhãn cần thiết.

Runner `tools/run_frozen_external_test.py` nạp `T7_final_temporal_model.joblib`, kiểm tra code/config theo chữ ký run development, ghi hash model và detector, kiểm tra sequence không trùng. Official val đã từng được xem trong các thí nghiệm trước: ghi `previously_seen`, không phải fresh confirmation. Không fit, chọn model, chỉnh ngưỡng hoặc chọn bitrate bằng kết quả test.

Quy trình: detector PointPillar checkpoint epoch 40, shared weights cho từng agent trước fusion, box trong hệ agent1; tạo ground truth từ annotation; observations chỉ từ detector. Giữ bộ chuyển đổi đang dùng cho development. Tất cả dòng canonical có `split=test`. Đánh giá predictor H=5, gamma=0.9 bằng nhãn offline rồi replay 14 bitrate × 5 policy, thêm receiver-only. Primary 140 bps, bootstrap theo sequence 2.000 lần với CI 95%; frontier dùng miền bitrate đạt được chung và công khai sequence bị loại.

**Hạn chế xác định khi chuẩn bị test:** `convert_opencood_npy.py` dùng `np.gradient` theo track để tính vận tốc, có truy cập detection ở thời điểm kế tiếp. Đây là phép tái lập preprocessing của run cũ, chưa chứng minh xử lý online hoàn toàn nhân quả. Để khẳng định điều đó cần một run riêng sửa vận tốc chỉ dùng quá khứ và huấn luyện/đánh giá lại. Không thay đầu vào hoặc gate cũ giữa lượt test này.

Output riêng: `work_real/EXTERNAL_TEST_v152_r2_official_val/`. Kết quả cuối gồm predictor metrics, primary CI, frontier CI/support, `EXTERNAL_TEST_COMPLETE.json`, `RESULTS.md`. T0–T7 development không bị ghi đè và không tự đổi trạng thái theo kết quả test.

Chạy bằng Python trong `venv` của workspace:

```bash
venv/bin/python Task_Utility_V2U_SubmissionLock_v1_5_2_r2/tools/run_frozen_external_test.py --audit-only
venv/bin/python Task_Utility_V2U_SubmissionLock_v1_5_2_r2/tools/supervise_external_test.py
```

Supervisor cập nhật `work_real/external_test_progress_latest.md` và JSON trạng thái mỗi phút, ghi lịch sử mỗi giờ và khi kết thúc. Tự chuyển qua các bước đến khi hoàn tất; nếu lỗi thì ghi exit code và dừng. Khi chạy lại, checkpoint đã có được kiểm tra hash trước khi tái sử dụng; thay code/model/config/input phải dùng output mới. Nhận diện file raw bằng đường dẫn, kích thước và mtime, không giả định đó là hash nội dung raw.

Kiểm tra ngày 2026-09-10: 5 unit test trong `tests/test_frozen_external_test.py` PASS (cấm trùng sequence, thiếu sequence/sai role, coverage của CI, không gọi fit). Smoke test nạp model thật và dùng 8 frame synthetic role test: sinh nhãn, predict đủ feature, replay receiver-only và 5 policy tại 140 bps, đọc lại checkpoint đều PASS. Smoke test chỉ xác minh tích hợp, không phải kết quả khoa học. Audit thực xác nhận 9 sequence/2.474 frame, không trùng 25 sequence huấn luyện, code/config khớp chữ ký development. Model SHA256: `a58d07f5437227240b602f2b9a89fc667333774f0daa0e93187fae1bbfb2566b`.
