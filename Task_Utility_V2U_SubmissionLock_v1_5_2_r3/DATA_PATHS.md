# DATA_PATHS — r3 lấy dữ liệu ở đâu, cần gì ngoài thư mục này

Gói r3 **không tự chứa dữ liệu**. Code không gắn cứng đường dẫn tuyệt đối (không có `/media/...` trong file nào đã commit), mà tìm dữ liệu bằng đường dẫn **tương đối theo thư mục cha của r3** (`ROOT.parent`, gọi là *workspace*). Vì vậy r3 chỉ chạy được khi workspace có đúng cây thư mục bên dưới.

Tài liệu này mô tả phụ thuộc hiện có. Nó **không đổi code**: `code_sha256` của r3 (`b267a445…`) gắn với kết quả đã báo cáo, nên mọi chỉnh sửa trong `tools/` hoặc `src/rba_v2u/` sẽ làm lệch chữ ký đó.

## 0. Chốt: input của kết quả đã gửi thầy

Kết quả gửi thầy là zip `SubmissionLock_v1_5_2_r3_KetQua_CoreCSV_20260912.zip` (các file T2–T7 và T8). Input của nó đã được đối chiếu bằng mã băm trong `registration.json` và `causal_input_provenance.json`.

**Các file T2–T7 (development, 25 sequence official-train, chia 15 train / 10 val)**

- Input trực tiếp của pipeline:
  - `Task_Utility_V2U_SubmissionLock_v1_5_2_r3/work_real/R4_causal_r3/observations.parquet` (SHA `efacd96b…`)
  - `Task_Utility_V2U_SubmissionLock_v1_5_2_r3/work_real/R4_causal_r3/ground_truth.parquet` (SHA `d3dad2fc…`)
- Hai file trên do `tools/prepare_causal_r3.py` tạo từ:
  - `Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/observations.parquet` (SHA `87119eeb…`)
  - `Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/ground_truth.parquet` (SHA `d3dad2fc…`)
- Ở bước này r3 chỉ tính lại vận tốc bằng sai phân lùi; ground truth được sao chép nguyên byte.
- Nguồn xa hơn: các box detector đã cache sẵn (PointPillar epoch 40, 8723 frame) từ bộ HF `VJiaLi/V2U4Real`, revision `36f64423a639db7c5bbc8ac8575b1ee74d7b8e9a`. r3 không chạy lại detector cho phần này.
- Lưu ý: dữ liệu development nằm trong thư mục của v1.3 (`R4_protocol_v2`), không nằm trong r3.

**Các file T8 (held-out test, 9 sequence official-val, role = test)**

- Dữ liệu thô: `data/V2U4Real/val`. Detector được chạy lại bằng `models/point_pillar_late_fusion/net_epoch40.pth` và `Task_Utility_V2U_RealHF_v1_3/official_export/export_late_fusion_agents.py`.
- Model: `work_real/SUBMISSION_LOCK_v1_5_2_r3/T7_paper_lock/T7_final_temporal_model.joblib` (SHA `1123f2fe…`). Đây là output của lần chạy development, đóng băng, `refit: false`.
- Nhãn `previously_seen`: nghiên cứu D1/D2 trước đây đã đọc kết quả của tập này, nên không phải dữ liệu fresh.

**Dùng chung cho cả hai phần**

- Config: `configs/task_utility_submission_lock_v1_5_2_r3.yaml` (`config_sha256 4d41165c…`).
- Code: commit `d06be59` (`code_sha256 b267a445…`).
- Chữ ký chạy development: `ff1180e46bc61a63c271c0f523562af73e1d66d8f65484ac7fe666054ea0fed7`.

## 1. Cây thư mục bắt buộc

```
rba_semantic/                                   <- workspace (ROOT.parent)
├── venv/                                        <- interpreter dùng để chạy (README)
├── data/V2U4Real/val/                           <- dữ liệu thô 9 seq official-val (~11 GB)   [chỉ cần cho held-out test]
├── models/point_pillar_late_fusion/             <- detector: net_epoch40.pth, config.yaml     [chỉ cần cho held-out test]
├── V2U4Real/                                    <- repo detector chính thức (opencood)        [chỉ cần cho held-out test]
├── Task_Utility_V2U_RealHF_v1_3/
│   ├── work_real/R4_protocol_v2/                <- observations.parquet + ground_truth.parquet [BẮT BUỘC cho chạy development]
│   └── official_export/export_late_fusion_agents.py   <- script export detector              [chỉ cần cho held-out test]
└── Task_Utility_V2U_SubmissionLock_v1_5_2_r3/   <- gói này
    └── work_real/                                <- output sinh ra khi chạy (bị .gitignore)
```

## 2. Bảng phụ thuộc theo script

| Script (dòng) | Đường dẫn trỏ ra ngoài r3 | Dùng cho | Có trên GitHub? |
|---|---|---|---|
| `tools/prepare_causal_r3.py:73`, `tools/run_v152_r3.py:21` | `../Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2` | Chạy development T0–T7 (nguồn box detector) | Không — `work_real/` bị ignore |
| `tools/run_frozen_external_test.py:103` | `../data/V2U4Real` | Held-out test: dữ liệu thô official-val | Không — dữ liệu |
| `tools/run_frozen_external_test.py:107` | `../models/point_pillar_late_fusion` | Held-out test: checkpoint detector | Không — model |
| `tools/run_frozen_external_test.py:108` | `../V2U4Real` | Held-out test: repo `opencood` | Không — repo ngoài |
| `tools/run_frozen_external_test.py:109` | `../Task_Utility_V2U_RealHF_v1_3/official_export/export_late_fusion_agents.py` | Held-out test: script export detector | Có, trong gói RealHF v1.3 (không nằm trong r3) |

Hai đường dẫn dưới đây **nằm trong r3**, do runner tạo ra:
- `work_real/R4_causal_r3/` — quan sát đã tính lại vận tốc (xem mục 3).
- `work_real/SUBMISSION_LOCK_v1_5_2_r3/` và `work_real/EXTERNAL_TEST_v152_r3_official_val/` — output.

## 3. Hai chuỗi dữ liệu

### 3a. Development (25 sequence official-train: 15 train / 10 val)

```
HF VJiaLi/V2U4Real, revision 36f64423a639db7c5bbc8ac8575b1ee74d7b8e9a   (ghi trong R4_protocol_report.json)
  -> PointPillar late-fusion (epoch 40) đã chạy trên views_v2/train, cache 8723 frame
     (RealHF v1.3: work_real/R3_train_detector_v2/)
  -> RealHF v1.3: work_real/R4_protocol_v2/{observations,ground_truth}.parquet
  -> r3 `prepare_causal_r3.py`: tính lại vx, vy bằng sai phân lùi, sao chép ground truth nguyên byte
  -> work_real/R4_causal_r3/{observations,ground_truth}.parquet
  -> pipeline T0–T7
```

r3 **không chạy lại detector** cho development. `run_v152_r3.py` chỉ gọi `prepare_causal_r3` khi `--observations` giữ giá trị mặc định.

Chuỗi trên chi tiết theo từng bước. Các bước 2–5 nằm trong gói **RealHF v1.3**, không nằm trong r3:

| Bước | Thư mục / file | Nằm ở đâu |
|---|---|---|
| 1. Dữ liệu thô | `data/V2U4Real_realhf_v1_3/train` (25 sequence) | `data/` của workspace |
| 2. View | `Task_Utility_V2U_RealHF_v1_3/work_real/views_v2/train/*` (25 symlink trỏ vào bước 1, tạo 29/08) | Gói RealHF v1.3 |
| 3. Chạy detector | `Task_Utility_V2U_RealHF_v1_3/official_export/export_late_fusion_agents.py` với `models/point_pillar_late_fusion` (epoch 40). Ra `work_real/R3_train_detector_v2/` (8723 frame, tạo 30/08 01:40, thoát mã 0) | Script: gói RealHF v1.3. Model: `models/` của workspace |
| 4. Bảng detector | `Task_Utility_V2U_RealHF_v1_3/work_real/R3_train_detector_tables_v2/observations.parquet` (30/08 01:44) | Gói RealHF v1.3 |
| 5. Protocol | `Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/{observations,ground_truth}.parquet` (30/08 01:44) | Gói RealHF v1.3 |
| 6. Tính lại vận tốc | `work_real/R4_causal_r3/{observations,ground_truth}.parquet` | **r3**, bằng `tools/prepare_causal_r3.py` |

Mức độ xác nhận của từng bước:

- **Bước 2, 3, 5** được xác nhận bằng file ghi lại: symlink của `views_v2`, `CP2_cache_report.json` (`dataset_dir`, `model_dir`, 8723 frame), `wrapper.log` (`EXIT_CODE=0`) và `R4_protocol_report.json`.
- **Bước 4** (bảng detector đi từ `R3_train_detector_v2` sang `R4_protocol_v2`) được **suy ra** từ tên thư mục và giờ tạo gần nhau. `R3_train_detector_tables_v2/` không có file ghi nguồn đầu vào hay mã băm nên chưa được chữ ký nào xác nhận.
- **Bước 6** được xác nhận bằng `R4_causal_r3/causal_input_provenance.json`, trong đó ghi đường dẫn và SHA-256 của file nguồn ở bước 5.

Ngoại lệ: `models/point_pillar_late_fusion/net_epoch40.pth` không thuộc phiên bản code nào mà nằm ở cấp workspace; bước 3 dùng nó.

### 3b. Held-out test (9 sequence official-val, role = test)

```
data/V2U4Real/val  (9 sequence, ouster)
  -> export_late_fusion_agents.py + models/point_pillar_late_fusion  (chạy lại detector, cần GPU)
  -> work_real/EXTERNAL_TEST_v152_r3_official_val/detector_cache/   (2474 frame)
  -> tools/convert_opencood_npy.py -> bảng observations/ground_truth của test
  -> replay model đã đóng băng T7_final_temporal_model.joblib (refit = false)
```

Tập này không đi qua `R4_protocol_v2`, không dùng chung cache với development.

## 4. Mã băm để kiểm tra đúng dữ liệu (SHA-256, đã đối chiếu ngày 25/12/2026)

Cột "Vai trò" cho biết file là input của phần nào. **Không phải cả 6 dòng đều là input của kết quả development.**

| File | Vai trò | SHA-256 |
|---|---|---|
| `Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/observations.parquet` | Input gốc của development (chỉ đọc qua bước `prepare_causal_r3`) | `87119eeb754268d679a94aae545dba39257e67ce90d6b6867775418fc59ae4a8` |
| `Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/ground_truth.parquet` | Input gốc của development (chỉ đọc qua `prepare_causal_r3`) | `d3dad2fc57aa3e24a3f3151b4bed287383d25db2630461bc7e46707f5f80eb57` |
| `work_real/R4_causal_r3/observations.parquet` | Trung gian, **file pipeline development đọc thật** (vận tốc sai phân lùi) | `efacd96b80418a088bddc18db92abf30242f8679c3697e2102e5ed90c02bdd2e` |
| `work_real/R4_causal_r3/ground_truth.parquet` | Trung gian, pipeline development đọc thật (bản sao nguyên byte của nguồn) | `d3dad2fc57aa3e24a3f3151b4bed287383d25db2630461bc7e46707f5f80eb57` (giống nguồn) |
| `models/point_pillar_late_fusion/net_epoch40.pth` | Input **chỉ của held-out test** (chạy lại detector); development không dùng | `c6ef405f1b2047eb8f8293cbc1811032db2d104239ae053215791768027e5fac` |
| `work_real/SUBMISSION_LOCK_v1_5_2_r3/T7_paper_lock/T7_final_temporal_model.joblib` | **Output** của development (bước T7), rồi là input đóng băng của held-out test | `1123f2febc13eaee1cd65ce8c8a24a47106ed28cd4291fb7392eca0009c9ea2d` |

Tập input đầy đủ của từng bộ kết quả:
- **Development (T0–T7):** `R4_causal_r3` (obs + gt), `config`, `code`.
- **Held-out test:** dữ liệu thô `data/V2U4Real/val`, `net_epoch40.pth`, repo `V2U4Real`, script `export_late_fusion_agents.py`, `T7_final_temporal_model.joblib`, `config`, `code`.

Ngoài ra: chữ ký chạy development `ff1180e46bc61a63c271c0f523562af73e1d66d8f65484ac7fe666054ea0fed7`, `code_sha256 b267a4457f4ebbea19756062d128680d188cd8d8bd5130c71c27a6f03e1f5ea5`, `config_sha256 4d41165c83089902220d1f68bca3588f1c823b89d6ff81497aec73e70c0a7255` (trong `work_real/SUBMISSION_LOCK_v1_5_2_r3/T0_run_signature.json`).

Dữ liệu thô official-val chỉ được định danh theo đường dẫn + kích thước + mtime (`raw_identity_method: path_size_mtime_ns`), không phải băm nội dung đầy đủ.

## 5. Kiểm tra nhanh trước khi chạy

Chạy từ workspace `rba_semantic/`:

```bash
# 1. Các phụ thuộc có đủ không
for p in Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/observations.parquet \
         Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/ground_truth.parquet \
         Task_Utility_V2U_RealHF_v1_3/official_export/export_late_fusion_agents.py \
         models/point_pillar_late_fusion/net_epoch40.pth \
         data/V2U4Real/val V2U4Real/opencood; do
  [ -e "$p" ] && echo "OK   $p" || echo "THIẾU $p"; done

# 2. Dữ liệu nguồn có đúng bản đã dùng không (so với bảng mục 4)
sha256sum Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/*.parquet
```

Chỉ cần dòng THIẾU/mã băm lệch là biết dữ liệu không phải bản đã sinh ra kết quả.

## 6. Muốn chạy ở máy/thư mục khác

- **Giữ nguyên cây thư mục ở mục 1.** Cách nhẹ nhất là tạo symlink trong workspace, ví dụ `ln -s /đường/dẫn/thật/data data`. Không cần sửa code.
- **Không đổi code để đổi đường dẫn nếu muốn so khớp với kết quả đã gửi.** Sửa bất kỳ file nào trong `tools/run_submission_lock_pipeline.py` hoặc `src/rba_v2u/*.py` làm đổi `code_sha256`, và `--resume` sẽ từ chối checkpoint cũ (đúng thiết kế). `run_frozen_external_test.py` cũng kiểm tra `code_sha256` và dừng nếu lệch. Sửa file ngoài hai chỗ đó (ví dụ `run_v152_r3.py`, `prepare_causal_r3.py`) thì không đổi mã băm code, nhưng vẫn là thay đổi cần ghi lại.
- Output của `run_v152_r3.py` bắt buộc nằm trong `work_real/` của r3.
- Chỉ held-out test cần GPU. Chạy development chỉ cần CPU.

## 7. Môi trường Python

README dùng `venv/bin/python` của workspace. `venv/` hiện có `torch 2.13.0`, `spconv-cu126 2.3.8`, `open3d 0.19.0`. Log lúc chạy held-out test không ghi lại interpreter đã dùng, nên tôi không khẳng định được lần chạy gốc dùng đúng venv này.

## 8. Thư mục `data/` của workspace (đã kiểm tra ngày 25/12/2026)

`rba_semantic/data/` gồm ba lớp: file nén gốc, hai bản giải nén của cùng dữ liệu đó, và phần dư của lần tải dở.

| Thư mục | Là gì | Dung lượng | Được dùng ở đâu |
|---|---|---|---|
| `data/train/`, `data/val/`, `data/test/` | File nén `.tar.zst` gốc tải từ HuggingFace `VJiaLi/V2U4Real` (mỗi sequence có `agent-1` là xe và `agent-2` là UAV). 25 / 9 / 10 sequence. | 55G / 16G / 19G | Không script nào đọc trực tiếp. Là nguồn để giải nén ra hai bản bên dưới. |
| `data/V2U4Real_realhf_v1_3/` | Bản giải nén "ouster-only", ghim HF revision `36f64423a639db7c5bbc8ac8575b1ee74d7b8e9a`, kèm `CP0_download_receipts.csv` (SHA-256 từng archive, trạng thái PASS). Train 25 và val 9 sequence. | 46G | **Nguồn của cache detector development**: `Task_Utility_V2U_RealHF_v1_3/work_real/views_v2/train/*` là 25 symlink trỏ vào `data/V2U4Real_realhf_v1_3/train/*`. |
| `data/V2U4Real/` | Bản giải nén thứ hai của cùng các archive. Train 25, val 9, test 8 sequence. | 57G | **Held-out test**: `tools/run_frozen_external_test.py:103` đọc `data/V2U4Real/val`. |
| `data/.cache/huggingface/` | Cache của lần tải HF ngày 17/08. | 8,8G | Không code nào tham chiếu. Gồm 40 file `.incomplete` (tải dở, chủ yếu split test) và file metadata. |
| `data/hf_cache_v2u4real_realhf_v1_3/`, `data/.v2u4real-download.log` | Thư mục rỗng và log 0 byte. | ~0 | Không dùng. |

**Phần nào của kết quả dùng thư mục nào**

- **Development (T0–T7):** r3 không đọc `data/` trực tiếp. Nó dùng các box detector đã cache, và cache đó được tạo từ `data/V2U4Real_realhf_v1_3/train` (qua `views_v2`).
- **Held-out (T8):** đọc `data/V2U4Real/val` và chạy lại detector.
- **Không dùng:** split `test` (không có nhãn; 10 sequence nén, 8 sequence được giải nén) và `data/.cache/`.

**Hai bản giải nén gần như trùng nhau.** `data/V2U4Real/` và `data/V2U4Real_realhf_v1_3/` có cùng danh sách file và cùng kích thước (train 34.892 file; val 9.896 file, 10.855.504.416 byte mỗi bản). Việc so sánh mới dừng ở tên và kích thước, chưa băm nội dung. Vì vậy có khoảng 46 GB đang được lưu hai lần.

**Đính chính nguồn.** Một số tài liệu và script cũ (ví dụ `Task_Utility_V2U_SubmissionLock_v1_5_2_r2/tools/build_results_report_r2.py`, dòng 152) ghi development lấy từ `data/V2U4Real/train`. Theo symlink thực tế, cache detector development đọc từ `data/V2U4Real_realhf_v1_3/train`. Do hai bản có cùng danh sách file nên kết quả không bị ảnh hưởng, nhưng nguồn đúng là thư mục `_realhf_v1_3`.

**Cẩn thận khi dọn dẹp**

- Xóa `data/V2U4Real_realhf_v1_3/train` làm gãy 25 symlink của `views_v2`. Cache đã tính vẫn còn, nhưng không chạy lại được bước detector cho development.
- Xóa `data/V2U4Real/val` thì không chạy lại được held-out test.
- `data/.cache/` hiện không có script nào tham chiếu, nên là phần ít rủi ro nhất để dọn nếu cần chỗ.

## 9. Thư mục `input/` — bản đóng gói các input ngoài (tạo ngày 25/12/2026)

`input/` gom vào trong r3 các thành phần mà mục 2 liệt kê là nằm ngoài r3, để có một bản tự chứa. **Nó chưa được nối vào code**: các script vẫn đọc đường dẫn theo `ROOT.parent` như mục 2. Kết quả r3 đã gửi thầy không bị ảnh hưởng và `code_sha256` không đổi.

| Thư mục con | Nguồn | Cách đưa vào | Dung lượng |
|---|---|---|---|
| `input/R4_protocol_v2/` (`observations.parquet`, `ground_truth.parquet`, `R4_protocol_report.json`) | `Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2/` | copy | 12 MB |
| `input/models/point_pillar_late_fusion/` | `models/point_pillar_late_fusion/` | copy | 26 MB |
| `input/official_export/export_late_fusion_agents.py` | `Task_Utility_V2U_RealHF_v1_3/official_export/` | copy | 48 KB |
| `input/V2U4Real_repo/` | `V2U4Real/` (bỏ `.git`; commit nguồn `e099a3a7…` ghi trong manifest) | copy | 141 MB |
| `input/raw_official_val/` (9 sequence) | `data/V2U4Real/val/` | **hardlink** | 11 GB logic, 0 byte thêm trên đĩa |

**Đã kiểm tra khi tạo:**
- `observations.parquet` (`87119eeb…`), `ground_truth.parquet` (`d3dad2fc…`) và `net_epoch40.pth` (`c6ef405f…`) trong `input/` khớp SHA-256 với bản gốc.
- Repo (không `.git`), exporter và `net_epoch40.pth` khớp bản gốc theo `diff`.
- Cả 9.896 file trong `raw_official_val/` có cùng inode với file ở `data/V2U4Real/val/` (link count = 2). Dung lượng trống của ổ vẫn là 728G trước và sau.

**Lưu ý về hardlink:** hai tên trỏ cùng một dữ liệu, nên sửa file ở chỗ này cũng làm đổi chỗ kia. Xóa một tên không xóa dữ liệu; dữ liệu chỉ được giải phóng khi mọi tên đều bị xóa.

**Git:** toàn bộ `input/` bị `.gitignore` (kể cả `INPUT_MANIFEST.json` và `raw_official_val.sha256`). Đây chỉ là bản dự phòng cục bộ, không đưa lên GitHub.

**Muốn code thật sự đọc từ `input/`** thì phải sửa `run_v152_r3.py`, `prepare_causal_r3.py` và `run_frozen_external_test.py`. Các file đó không nằm trong `code_sha256`, nhưng `prepare_causal_r3.py` ghi đường dẫn nguồn và SHA của chính nó vào `causal_input_provenance.json`, và pipeline đưa SHA của file đó vào chữ ký chạy `ff1180e4…`. Vì vậy một lần chạy lại theo hướng này phải ghi vào thư mục output mới và sẽ có chữ ký chạy khác. Việc này chưa được làm.

## 10. Những gì KHÔNG có trong git

`.gitignore` loại: `work_real/` của mọi version, `packages/` của r3, `data/`, `models/`, `V2U4Real/`, `venv/`. Clone repo từ GitHub chỉ có code, config, tests, tài liệu; muốn chạy lại phải dựng đủ các thư mục ở mục 1.
