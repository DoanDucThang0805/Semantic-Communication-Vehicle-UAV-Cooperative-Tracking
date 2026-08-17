# `experiment_results/` — bằng chứng thực nghiệm

Toàn bộ kết quả của RBA-Update trên **tập đánh giá `val` cục bộ** (9 sequence). Mọi file mở được bằng Excel hoặc trình xem ảnh thông thường, không cần chạy code.

> ⚠️ **Không phải "official V2U4Real test".** Thư mục `test` chính thức không có file YAML nên không đánh giá được cục bộ. Mọi bảng mang nhãn `val_local_eval`.


## Đọc theo thứ tự này

1. **`BAO_CAO_KET_QUA.md`** — báo cáo đầy đủ, có kết luận.
2. **`figures/01_danh_doi_chat_luong_bit.png`** — hình trả lời câu hỏi trung tâm.
3. **`tables/01_bang_chinh.csv`** — bảng chính kiểu Bảng 6 bản thảo.
4. **`tables/02_gates.csv`** — phán quyết G0–G5.


## Hình

| File | Trả lời câu hỏi |
|---|---|
| `01_danh_doi_chat_luong_bit.png` | Chất lượng đổi lấy băng thông ra sao? |
| `02_ablation.png` | Nhóm đặc trưng nào thực sự đóng góp? |
| `03_quet_kenh.png` | Chính sách còn dùng được khi kênh xấu? (RQ3) |
| `04_feature_importance.png` | Mô hình dựa vào đặc trưng nào? |


## Bảng CSV

| File | Nội dung |
|---|---|
| `01_bang_chinh.csv` | Một dòng mỗi chính sách: Q, AMOTA, MOTA, bit, send% |
| `02_gates.csv` | Sáu gate G0–G5 kèm số liệu và hành động khi FAIL |
| `03_khoang_tin_cay_bootstrap.csv` | Khoảng tin cậy 95% ghép cặp theo sequence |
| `04_ablation.csv` | Bỏ từng nhóm đặc trưng rồi huấn luyện lại |
| `05_quet_kenh.csv` | 15 điểm quét trễ × mất gói |
| `06_feature_importance.csv` | Đóng góp từng đặc trưng |
| `07_chi_so_theo_sequence.csv` | Chi tiết theo từng (sequence, chính sách) |
| `08_clear_mot_theo_sequence.csv` | MOTA/MOTP/IDS/MT/ML chi tiết |
| `09_du_bao_utility_theo_nhom.csv` | Spearman/AUROC tách hai nhóm con |
| `10_anh_xa_checkpoint_huong_dan.csv` | Mốc CP0–CP7 ↔ artefact thực tế |


## Vì sao tên file khác hướng dẫn

`guide/huong_dan_toi_uu_tai_nguyen.pdf` Bảng 2 quy định tên file cho mốc CP0–CP7 do bộ `tools/*.py` sinh ra. Dự án này **cố ý tự viết pipeline theo bản thảo** thay vì chạy bộ script đó (quyết định ghi ở `src/main_code/feature_plan.md` mục 0), nên tên file khác. `tables/10_anh_xa_checkpoint_huong_dan.csv` cho phép đối chiếu từng mốc.


## Tái lập

```bash
venv/bin/python -m main_code.reporting.experiment_results
```


Sinh tự động từ `work/`. Số test của mã nguồn: xem `venv/bin/python -m pytest tests/main_code`.
