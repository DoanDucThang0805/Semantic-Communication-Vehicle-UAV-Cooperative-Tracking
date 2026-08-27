# Task-Utility V2U - Real Hugging Face v1.3

Gói này dùng trực tiếp nguồn dữ liệu công khai `VJiaLi/V2U4Real` trên Hugging Face và mã chính thức V2U4Real.

Mục tiêu v1.3 là chẩn đoán đúng nguyên nhân D1/D2 thất bại trước khi sửa predictor:

- R0-R4: audit nguồn HF, protocol theo sequence, materialize Ouster, detector cache và canonical tables.
- R5/D3: oracle giá trị biên theo tập đối tượng trong cùng frame.
- R6/D4: oracle hậu quả bám theo cửa sổ thời gian.
- R7: uncertainty/innovation/KLD/ECD cùng budget, AMOTA/MOTA và paired bootstrap theo sequence.

Các nguyên tắc khóa:

1. Giữ packet 208 bit/object.
2. Utility offline dùng đúng state sau encode-decode 208 bit.
3. Cập nhật UAV cùng timestamp dùng batch-Hungarian ở phía thu.
4. D3/D4 dùng ground truth online nên chỉ là diagnostic, không phải phương pháp triển khai.
5. Development chỉ dùng official-train chia thành train/val nội bộ. Official-val không được dùng làm xác nhận mới; official-test chỉ mở sau khi khóa phương pháp.

## Chạy nhanh

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lite.txt
PYTHONPATH=src python -m unittest discover -s tests -v

python tools/inspect_hf_v2u4real.py \
  --repo-id VJiaLi/V2U4Real --revision main \
  --output work_real/R0_source

python tools/plan_real_hf_protocol.py \
  --inventory work_real/R0_source/HF_sequence_pairs.csv \
  --stage development --train-count 12 --validation-fraction 0.25 \
  --seed 20260728 --output work_real/R1_plan
```

Quy trình đầy đủ xem `guide/huong_dan_RealHF_Task_Utility_v1_3.pdf`.
