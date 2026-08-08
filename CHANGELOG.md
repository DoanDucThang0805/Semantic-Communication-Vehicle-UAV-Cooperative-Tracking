# Changelog

## 2026-08-08 — Chuẩn hóa phần khám phá và mô tả dữ liệu

- Tách mã khám phá vào `src/thangcode/data_exploration/` và artifact tái lập
  vào `data_exploration/`.
- Hợp nhất hai script đọc PCD trùng chức năng thành `inspect_pcd.py`.
- Dùng PCD reader nội bộ thay cho `pypcd4`; bổ sung docstring tiếng Việt cho
  schema, packed RGB, hệ tọa độ và phép ghép PCD--YAML.
- Bổ sung hình top-down PCD + oriented bounding boxes và fallback an toàn khi
  Open3D 0.18 chạy cùng NumPy 2.
- Sửa root path của script thống kê tổng, bổ sung tái tạo bảng coverage
  UAV--ego và thêm bốn unit test cho PCD/YAML.
- Loại toàn bộ `__pycache__`/`.pyc` khỏi Git và ignore dữ liệu, checkpoint,
  virtualenv, output thí nghiệm cục bộ.
- Thêm `data_description.md` với inventory thực tế, schema, số liệu phân bố,
  hạn chế official test và lệnh tái tạo.
- Sửa README dùng `requirements.txt` và đúng tham số exporter
  `--num-workers`; nâng yêu cầu Open3D lên 0.19 để tương thích NumPy 2.

## 2026-07-29 — Sửa 2 lỗi plumbing chặn đường chạy mặc định (không đổi công thức)

Phát hiện bằng cách chạy thật lệnh "Fast local verification" trong README
(`python tools/run_fixture_pipeline.py --output outputs/fixture`) thay vì chỉ đọc code.
Cả hai lệnh sửa đều **không đụng tới bất kỳ công thức/logic tính toán khoa học nào**
(quality_score, gates G0–G3, utility_target, codec, Kalman filter) — chỉ sửa đường dẫn
file và cách xử lý file rỗng.

### Bug 1 — `tools/run_fixture_pipeline.py` tham chiếu config không tồn tại

- **File/dòng:** `tools/run_fixture_pipeline.py:27`
- **Trước:** `cfg = yaml.safe_load((root / "configs/v2u4real_real.yaml").read_text())`
- **Sau:** `cfg = yaml.safe_load((root / "configs/resource_optimized.yaml").read_text())`
- **Nguyên nhân:** `configs/v2u4real_real.yaml` không tồn tại trong repo (thư mục `configs/`
  chỉ có `resource_optimized.yaml`) — có vẻ là tàn dư của việc đổi tên file config mà quên
  cập nhật chỗ gọi.
- **Tác động trước khi sửa:** lệnh đầu tiên trong README ("Fast local verification") crash
  ngay với `FileNotFoundError`, chặn bất kỳ ai làm theo hướng dẫn từ bước đầu tiên.

### Bug 2 — `tools/plot_results.py` crash khi channel sweep rỗng

- **File/dòng:** `tools/plot_results.py` (đọc `CP6_channel_sweep.csv` + đoạn vẽ
  `channel_sweep` figure)
- **Trước:** đọc và `pivot()` file `CP6_channel_sweep.csv` vô điều kiện.
- **Sau:** bọc `pd.read_csv(sweep_path)` trong `try/except pandas.errors.EmptyDataError`;
  nếu rỗng thì in thông báo và bỏ qua việc vẽ hình `channel_sweep`, vẫn vẽ bình thường
  hình `quality_bandwidth`.
- **Nguyên nhân:** cấu hình mặc định `runtime.run_channel_sweep: false` trong
  `configs/resource_optimized.yaml` (đúng như README/PDF khuyến nghị: tắt sweep tốn tài
  nguyên cho tới khi method ổn định) khiến `run_experiment.py` ghi ra
  `CP6_channel_sweep.csv` chỉ có 1 dòng trắng (không có cột nào) — không phải file 0 byte,
  nên kiểm tra bằng `stat().st_size > 0` ban đầu không bắt được, phải sửa lần 2 bằng
  `try/except`.
- **Tác động trước khi sửa:** với đúng config được khuyến nghị dùng, bước vẽ hình luôn
  crash (`pandas.errors.EmptyDataError: No columns to parse from file`).

### Xác minh sau khi sửa

- `python -m unittest discover -s tests -v` → 6/6 PASS, không regression.
- `python tools/run_fixture_pipeline.py --output outputs/fixture` → chạy hết trọn vẹn,
  exit code 0, sinh đủ `figures/quality_bandwidth.{pdf,png}`, in đúng thông báo bỏ qua
  channel-sweep figure vì rỗng.
