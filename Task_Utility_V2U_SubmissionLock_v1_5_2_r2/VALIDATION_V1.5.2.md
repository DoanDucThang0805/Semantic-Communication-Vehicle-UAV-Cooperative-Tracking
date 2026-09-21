# Kiểm chứng v1.5.2 — 08/09/2026

- 53/53 unit tests PASS, 42.850 giây. Gồm 7 test mới cho hai nhánh/blend và các test kế thừa. Log `work_real/v152_unit_tests.log`.
- Fixture T0–T7: PASS, exit 0. 25 sequence × 3 frame, 8 cây/head, 4 rate 100/140/300/900, 4 tình huống kênh; 2000 bootstrap và CI 95% giữ nguyên.
- Fixture resume: PASS; SHA-256 và mtime của T2 model cùng 5 fold model không đổi.
- Bảng chẩn đoán T2/OOF có đủ 3 nhánh; chỉ fixed_blend được dùng cho gate.
- Artifact collector: PASS; đóng gói được cả hai bảng branch metrics và metadata version 1.5.2.
- Kết quả fixture tại `work_real/v152_smoke_verification.json`, chi tiết thư mục tạm được ghi trong file đó. Fixture không chứng minh scientific PASS.
- Real T0: PASS, 25 sequence, split 15/10, 37 feature trong schema label, 34 feature union dùng cho predictor, gói 208 bit, H=5, gamma=0.9.
- Real run signature: `ce396ff3a7666e56995953985eb751cc19d98d7c86c6ea3e4dd90a691dbaafe9`. Registration ghi trước T1–T7 trong `REGISTRATION_V1.5.2.json`.
- Đã khởi động real T0–T7 bằng `python tools/supervise_v152.py`. Trạng thái hiện tại xem `work_real/v152_run_status.json` và `work_real/v152_run.log`; báo cáo mỗi giờ `work_real/v152_progress_latest.md`.
- Tracker, tracking evaluator, codec, shared feature helper, temporal label builder và online replay byte-identical với v1.5.1. Không sửa output hai bản trước.

Chưa có kết quả T2/OOF dữ liệu thật của v1.5.2 tại thời điểm lập báo cáo này. Không tuyên bố blend tốt hơn hoặc PASS trước khi thu được bằng chứng.
