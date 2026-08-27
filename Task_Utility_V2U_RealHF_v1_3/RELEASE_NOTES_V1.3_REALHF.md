# Release notes v1.3 - Real Hugging Face V2U4Real

Ngày: 22/08/2026.

## Sửa theo nguồn dữ liệu thực

- Thêm `inspect_hf_v2u4real.py`: đọc metadata kho bằng `HfApi`, nhận archive `train/val/test/<sequence>__agent-{1,2}.tar.zst`, khóa resolved revision và kiểm tra đủ cặp agent.
- Thêm `plan_real_hf_protocol.py`: official-train -> train/val nội bộ; official-test -> test xác nhận; official-val loại khỏi xác nhận mới vì đã mở ở nghiên cứu trước.
- `materialize_subset.py`: tải đúng revision, kiểm tra kích thước file, receipt CSV, resume, Ouster-only extraction, tùy chọn SHA-256.
- `v2u4real.py`: frame hợp lệ phải có cả PCD và YAML; audit record lỗi; extraction hiểu remote HF path; fallback qua `zstd` hệ thống khi Python `zstandard` chưa có.
- Thêm `build_real_hf_protocol.py`: khóa mapping split và evidence label.

## Sửa receiver/utility

- Utility phản thực đánh giá chính state sau lượng tử hóa/giải mã 208 bit.
- Cập nhật nhiều object UAV cùng timestamp chuyển từ nearest-track tuần tự sang Hungarian theo lô.
- Giữ chế độ `sequential_nearest` chỉ để tái lập legacy diagnostic nếu cần.

## Chẩn đoán mới

- D3 `replay_sequential_set_oracle`: tính lại marginal utility sau mỗi object đã chọn; xuất initial/marginal-at-selection/change để đo non-additivity.
- D4 `replay_temporal_oracle`: utility chiết khấu trong H frame; hai nhánh nhận cùng ego observations tương lai; xuất utility cho mọi candidate.
- Runner `run_realhf_d3_d4_diagnostics.py`: chỉ chạy split development `val`, tự cấm `test`, tạo matched-budget baselines, per-sequence metrics, paired CI và quyết định bước tiếp theo.

## Không thay đổi

- Packet: 208 bit/object.
- PointPillar official late-fusion, shared weights, per-agent pre-fusion cache.
- AMOTA/MOTA/AMOTP/sAMOTA/MOTP/MT/ML/IDS/FRAG.
- Token bucket, seed và bootstrap theo sequence.
