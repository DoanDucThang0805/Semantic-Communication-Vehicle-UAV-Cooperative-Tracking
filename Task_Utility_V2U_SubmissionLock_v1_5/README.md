# Task-Utility V2U Submission Lock v1.5

Bản v1.5 là vòng sửa cuối của predictor trước khi đánh giá lại theo protocol đã khóa từ v1.4.

Các thành phần **không thay đổi**: V2U4Real/Real-HF protocol, packet 208 bit, batch-Hungarian receiver update, temporal target `H=5`, `gamma=0.9`, rate grid, primary rate 140 bit/s, baselines uncertainty/innovation/KLD/ECD, 2000 paired bootstrap theo sequence và metric AMOTA/MOTA.

Bản v1.5 chỉ xử lý hai vấn đề được v1.4 chỉ ra:

1. giảm phụ thuộc vào tọa độ tuyệt đối của scene bằng cách loại `candidate_x/y/z` khỏi predictor;
2. xử lý utility có dấu bằng predictor hai phần: xác suất update có lợi + độ lớn lợi ích/tác hại, với trọng số huấn luyện cân bằng theo sequence.

Kiến trúc predictor được **đóng băng trước khi chạy v1.5**. Không có model-family selection, không chọn model bằng AMOTA và không hạ gate sau khi xem kết quả.

Chạy chính:

```bash
python tools/run_submission_lock_pipeline.py \
  --config configs/task_utility_submission_lock_v1_5.yaml \
  --observations <R4_protocol/observations.parquet> \
  --ground-truth <R4_protocol/ground_truth.parquet> \
  --output work/submission_lock_v1_5 \
  --resume --stop-after T5
```

Nếu đã có `T1_temporal_labels.csv.gz` từ v1.4, thêm:

```bash
--temporal-labels <v1.4/T1_temporal_labels/T1_temporal_labels.csv.gz>
```

Code chỉ tái sử dụng khi audit xác nhận đúng `H=5`, `gamma=0.9`, 208 bit, sequence và split.

Sau khi T5 ổn, chạy tiếp:

```bash
python tools/run_submission_lock_pipeline.py ... --resume --stop-after T7
```

Thu gói kết quả:

```bash
python tools/collect_submission_artifacts.py \
  --run-root work/submission_lock_v1_5 \
  --output work/submission_lock_v1_5_send
```

Xem `guide/huong_dan_SubmissionLock_v1_5.pdf` để biết checkpoints, CSV và gate.
