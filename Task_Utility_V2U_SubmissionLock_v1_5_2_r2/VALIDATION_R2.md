# Kiểm chứng v1.5.2-r2 — 08/09/2026

- 61/61 unit tests PASS, 46.691 giây. Log `work_real/v152_r2_unit_tests.log`.
- 8 test mới: nghiệm đóng/shrinkage bounds, inputs không hợp lệ, prior có sequence weights, quan sát trực tiếp tập sequence truyền vào inner fit, tính nhất quán score/serialize/imputation, fallback ít sequence, refit và cấu hình đã đăng ký.
- Fixture T0–T7 PASS: 25 sequence × 3 frame, 8 cây/head, 4 rate, 4 kịch bản kênh; giữ bootstrap 2000/95%.
- Fixture resume PASS: mtime và SHA-256 của T2 cùng 5 outer fold model không đổi.
- Kiểm tra inner train/held-out disjoint và không chứa outer test sequence PASS trên cả 5 fold.
- Branch diagnostics có đủ 4 nhánh; chỉ shrunk_blend dùng cho gate.
- Collector PASS, gồm audit shrinkage T2, 5 outer folds và final model. Kết quả fixture trong `work_real/v152_r2_smoke_verification.json`.
- Real T0 PASS: 25 sequence (15/10), 37 feature label/34 union predictor, H=5, gamma=0.9, packet 208 bit.
- Run signature `d4212d1c674457208e8c7e2978cfbfa3e9cd33036568836e64dde6d7636d4b26`; đăng ký trước T1–T7 trong `REGISTRATION_R2.json`.
- Đã khởi động T0–T7 bằng `tools/supervise_v152_r2.py`. Xem PID/exit code tại `work_real/v152_r2_run_status.json`, log `work_real/v152_r2_run.log`, báo cáo mỗi giờ `work_real/v152_r2_progress_latest.md`.
- Target/feature builder/online replay/tracker/evaluator/codec byte-identical với v1.5.2 đang chạy. Bản đối chứng 50/50 vẫn giữ nguyên.

Chưa có kết quả predictor/replay r2 trên dữ liệu thật tại thời điểm viết báo cáo này. Software PASS không chứng minh scientific PASS hay cải thiện ngoài mẫu.
