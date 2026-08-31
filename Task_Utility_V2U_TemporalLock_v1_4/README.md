# Task-Utility V2U - Temporal Lock v1.4

Phiên bản v1.4 chuyển kết quả D4 thành **nhãn huấn luyện ngoại tuyến** và kiểm tra một chính sách có thể triển khai, không dùng ground truth hay khung tương lai khi ra quyết định.

Các tham số đã khóa từ v1.3:

- gói ngữ nghĩa: **208 bit/object**;
- receiver update: **batch Hungarian**;
- temporal utility: **H=5**, **gamma=0.9**;
- loss: `FN + FP + (1-IoU3D)`, `lambda_ID=0`;
- primary budget: **140 bit/s**;
- baseline bắt buộc: uncertainty, innovation, KLD, ECD.

Pipeline mới `T0-T7`:

1. audit input và chữ ký;
2. sinh temporal labels theo từng sequence, có resume;
3. huấn luyện/chọn predictor trên train/validation, không dùng AMOTA để chọn model;
4. replay chính sách `temporal_tu` trên validation;
5. paired CI, frontier và D4 oracle upper bound;
6. 5-fold sequence cross-fitting trên toàn bộ development sequences;
7. channel stress, final model, paper CSV và gate quyết định.

Lệnh chính:

```bash
PYTHONPATH=src python tools/run_temporal_lock_pipeline.py \
  --config configs/task_utility_temporal_lock_v1_4.yaml \
  --observations work_real/R4_protocol/observations.parquet \
  --ground-truth work_real/R4_protocol/ground_truth.parquet \
  --output work_real/TEMPORAL_LOCK_v1_4 \
  --resume
```

Không thay `H`, `gamma`, rate, model family hoặc gate sau khi xem OOF/external results. `TEMPORAL_LOCK_COMPLETE.json` là completion marker.

Xem `guide/huong_dan_TemporalLock_v1_4.pdf` để chạy theo checkpoint.
