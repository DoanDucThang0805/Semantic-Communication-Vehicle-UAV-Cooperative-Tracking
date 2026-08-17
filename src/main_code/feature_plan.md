# Kế hoạch xây dựng 16 feature và 1 nhãn cho huấn luyện Random Forest (RBA-Update)

## 0. Nguyên tắc đọc và nguồn tham chiếu

Thứ tự thẩm quyền khi có mâu thuẫn giữa các nguồn — **bản thảo luôn thắng**:

1. `guide/rba_update_manuscript (1).pdf` — bản thảo gốc (phương châm tối cao nhất, mọi công thức lấy từ đây trước).
2. `guide/huong_dan_toi_uu_tai_nguyen.pdf` — hướng dẫn thực nghiệm/checkpoint (bổ trợ vận hành, không định nghĩa lại công thức toán).
3. `guide/Dien_giai_16_feature_va_tao_du_lieu_huan_luyen_RF_RBA_Update.pdf` — tài liệu diễn giải, chỉ dùng để đối chiếu cách trình bày, **không** dùng để thay thế công thức khi nó khác bản thảo.

Ràng buộc phạm vi bắt buộc:

- **Chỉ dùng dữ liệu LiDAR Ouster** (không Ruby, không M1) cho toàn bộ pipeline tạo feature/nhãn — đúng theo giới hạn dự án hiện tại.
- Đây là **kế hoạch cho code mới, độc lập** sẽ đặt trong `src/main_code/`. Không sửa công thức trong `src/rba_v2u/` (code tham khảo của thầy); chỉ đọc để hiểu thiết kế, không import/gọi lại.
- Ground truth **chỉ** được dùng trong bước tạo nhãn ngoại tuyến (offline utility). Không đưa GT ID, GT state, oracle gain hay nhãn beneficial vào 16 feature online, vào association online, hoặc vào payload (ràng buộc G0 của bản thảo).
- **Ranh giới tái sử dụng với `V2U4Real/` (repo gốc):** đã kiểm tra `V2U4Real/opencood/` — repo này đã có sẵn code xử lý dữ liệu ở **phía tiền-tracking**: `data_utils/datasets/basedataset.py` (quét sequence, load YAML, load point cloud), `data_utils/datasets/late_fusion_dataset.py` (đúng `LateFusionDataset` mà bản thảo trích dẫn — transform point cloud sang hệ agent 1), `data_utils/post_processor/base_postprocessor.py` (`generate_object_center` — tạo GT box chính thức từ trường `vehicles` trong YAML). Vì bản thảo **yêu cầu dùng đúng** `LateFusionDataset`/checkpoint chính thức (mục 3.1), phần **thư viện model/dataset** này **nên gọi trực tiếp từ `V2U4Real/opencood`**, không viết lại — khác với `src/rba_v2u/`. Đã xác nhận `V2U4Real/opencood/utils/eval_utils.py` **chỉ có AP/mAP cho detection, không có AMOTA/MOTA/AB3DMOT** — evaluator tracking chính thức mà bản thảo nhắc ở mục 5.5/Bảng 6 nằm ngoài repo này (khớp với phát hiện ở mục 2.4). Phần **hoàn toàn mới** phải tự xây trong `main_code` là receiver tracker, 16 feature, counterfactual utility và channel — V2U4Real không có gì cho phần này.
- **Không dùng `tools/*.py` và `official_export/*.py` (bộ script CLI đi kèm hướng dẫn tối ưu tài nguyên).** Đây là scaffold vận hành gắn với `src/rba_v2u/` (cùng nguồn với code tham khảo của thầy), không phải bản thảo. `main_code` sẽ **tự viết script riêng** để gọi `V2U4Real/opencood` (load checkpoint, chạy `LateFusionDataset`, xuất box/score, cache NPY) — logic bám theo đúng mô tả bản thảo mục 3.1, không copy lại cách hiện thực của `official_export/export_late_fusion_agents.py`. Vẫn giữ **tinh thần các mốc kiểm tra kiểu CP0-CP7** (chọn sequence → GT → detector cache → feature → nhãn → RF) để dễ resume/debug, nhưng là thiết kế mới, không phụ thuộc file/định dạng checkpoint của hướng dẫn cũ.

## 1. Một hàng dữ liệu huấn luyện là gì

Theo bản thảo mục 4.1–4.2, mỗi mẫu huấn luyện ứng với một UAV object candidate `j` tại frame `t` của sequence `q`:

```
φ_{t,j} ∈ R^16   (đặc trưng receiver-conditioned, tính online)
u_{t,j} ∈ R      (nhãn utility, chỉ tính được ngoại tuyến vì cần GT)
```

Bảng logic cần có (không nhất thiết trùng tên cột khi code, nhưng cấu trúc phải giữ):

| sequence_id | frame_id | candidate_id | φ1..φ16 | ℓ⁻ | ℓ⁺ | utility u |
|---|---|---|---|---|---|---|

## 2. Phạm vi sequence dùng để xây bảng huấn luyện RF — quyết định thực dụng: `train` để fit, `val` để đánh giá

⚠️ **Đây là chỗ tên gọi thư mục cục bộ (`data/v2u4real_dataset/{train,val,test}`) KHÔNG trùng nghĩa với thuật ngữ "official validation" / "official test" trong bản thảo.** Cần đọc kỹ mục này để không nhầm hai hệ quy chiếu.

### 2.1. Bản thảo nói gì (nguyên văn, dùng thuật ngữ riêng của nó)

- Mục 5.1: *"For the pilot, four selected official-validation sequences train the utility regressor, two calibrate the threshold, and the eight official-test sequences remain untouched until final evaluation."*
- Mục 4.2 (ngay sau eq. 8): *"No test candidate is used for fitting or threshold selection."*

→ Theo đúng câu chữ, bản thảo dùng **"official-validation"** để fit + hiệu chỉnh ngưỡng, và **"official-test"** để giữ nguyên đánh giá cuối. Đây là thuật ngữ của benchmark V2U4Real (không nhất thiết trùng tên thư mục vật lý trong bản tải về).

### 2.2. Giới hạn dữ liệu thực tế đã kiểm tra — buộc phải quyết định lại cách gán thư mục

Đã xác nhận trực tiếp (lượt trước): thư mục `data/v2u4real_dataset/test` **không có bất kỳ file YAML nào** (0/10 sequence, cả 2 agent) — không thể lấy GT từ đó bằng bất kỳ cách nào cục bộ. Ngược lại, cả `train` (25 sequence) và `val` (9 sequence) đều có YAML đầy đủ.

Vì `test` không dùng được, **không thể tái tạo đúng 3 vai trò (fit / calibrate / held-out-test) như bản thảo mô tả** bằng 3 thư mục vật lý tương ứng. Do đó, đây là **quyết định của người dùng dự án** (không phải trích dẫn từ bản thảo):

> **`data/v2u4real_dataset/train` → dùng để fit (và hiệu chỉnh ngưỡng) Random Forest.**
> **`data/v2u4real_dataset/val` → giữ nguyên hoàn toàn, chỉ dùng để đánh giá cuối** (đóng vai trò tương đương "official-test" trong bản thảo, vì `test` thật không có GT cục bộ).
> **`data/v2u4real_dataset/test` → không dùng được cho bất kỳ việc gì cần GT** (không có YAML); chỉ có thể dùng nếu sau này có quyền truy cập GT/evaluator chính thức của V2U4Real.

Bên trong `train` (25 sequence), tiếp tục chia nội bộ theo đúng tinh thần bản thảo (mục 5.1: *"four... train... two calibrate"*, tỉ lệ ~2:1) thành 2 phần:
- `utility_train` — **17 sequence**, dùng fit Random Forest.
- `utility_calibration` — **8 sequence**, dùng chọn ngưỡng `τ = Quantile₀.₇`.

✅ **Đã chốt tỉ lệ 17/8 (≈2:1), khớp đúng tinh thần bản thảo** (không dùng 8:2/80-20 vì lệch quy ước bản thảo đã dùng ở cả 2 profile pilot/full). Đã cân nhắc phương án thay thế dùng out-of-bag (OOB) prediction của Random Forest để không cần chia thêm, nhưng bản thảo mô tả tường minh việc tách train/calibration là một bước cố định của phương pháp (không phải chi tiết triển khai tùy chọn), nên giữ đúng theo bản thảo thay vì dùng OOB. Việc chọn **cụ thể sequence nào** vào phần nào cần làm xác định theo seed `20260728` (đã dùng xuyên suốt dự án) để tái lập được, không chọn tay — bổ sung vào mục 8 (bảng tham số cần khóa) bên dưới.

### 2.3. Phạm vi CHÍNH XÁC của tài liệu này (feature_plan.md)

Tài liệu này mô tả bảng **CP4 candidates dùng để fit RF và chọn ngưỡng** — bảng này **chỉ được xây từ sequence thuộc `train/utility_train` và `train/utility_calibration`**. `val` và `test` **không** được đưa vào bảng này dưới bất kỳ hình thức nào (không fit, không chọn ngưỡng, không tính Spearman/AUROC để chọn tham số).

### 2.4. `val` dùng để làm gì, và `test` thì sao?

- **`val` (9 sequence, có YAML, chưa hề bị chạm vào ở bước fit/hiệu chỉnh)** → tập đánh giá cuối thật sự: chạy chính sách `learned` (model `f_θ`, ngưỡng `τ` đã đóng băng) trên `val`, so khớp quỹ đạo track với GT của `val` để tính RMSE_p/recall/precision/Q (mục 5.5 bản thảo) và AMOTA/MOTA-style (Nhóm 9, `work_breakdown.md`). Đây là **đánh giá cục bộ thật, có GT thật**, nhưng cần ghi rõ trong báo cáo là *"đánh giá trên tập `val` cục bộ"*, không tự nhận là đúng y nguyên "official-test" của benchmark V2U4Real (vì không chắc thư mục `val` HuggingFace ánh xạ 1-1 với "official-test" mà bản thảo dùng để nộp bài chính thức).
- **`test` (không có YAML)** → không dùng được cho fit, hiệu chỉnh, hay đánh giá có GT. `feature_builder.py` vẫn chạy được trên `test` (suy luận SEND/NO-SEND không cần GT), nhưng mọi metric cần GT trên `test` giữ nguyên trạng thái `PENDING-REAL` như bản thảo tự ghi ở Bảng 6, cho đến khi có YAML test hoặc evaluator chính thức của V2U4Real.

→ Nói ngắn gọn: **"train" và "val" ở đây là tên thư mục cục bộ đã tải về, được project này gán lại vai trò (fit+calibrate / đánh giá) theo quyết định thực dụng ở mục 2.2** — không phải cách bản thảo tự nó dùng chữ "train". `feature_builder.py` (mục 8 dưới) chạy được trên cả 3 thư mục; chỉ `utility_label.py` khi build bảng **huấn luyện** mới giới hạn nguồn ở `train/utility_train` + `train/utility_calibration`.

## 3. Dữ liệu đầu vào cần chuẩn bị trước khi tính feature/nhãn

| Nguồn | Nội dung | Dùng cho |
|---|---|---|
| Detection cache (Ouster-only, hai nhánh agent1/agent2, đã ở hệ tọa độ agent 1) | box, score, class cho từng frame/agent | Toàn bộ 16 feature (tracker, sender, một phần channel) |
| YAML annotation Ouster (`lidar_pose`, `vehicles`) của cả 2 agent | vị trí/kích thước GT theo frame | Trên `train/utility_train`+`train/utility_calibration`: tính nhãn ngoại tuyến (ℓ⁻, ℓ⁺, u) cho RF. Trên `val`: **chỉ** dùng để đánh giá cuối (Nhóm 9, `work_breakdown.md`), không đi vào `utility_label.py`/fit RF (xem mục 2) |
| Metadata kịch bản kênh | `snr_db`, `p_loss`, `delay_ms`, `deadline d_max = 120 ms` (bản thảo mục 3.3, 5.4) | 4 feature nhóm Channel |
| Cấu hình codec object packet | payload cố định 208 bit / 26 byte (bản thảo mục 4.3, Bảng 3) | feature "bits" |
| Seed thực nghiệm xác định | dùng cho biến ngẫu nhiên đều `U_{q,t,j}` quyết định delivery (eq. 4) | không phải feature trực tiếp, nhưng cùng cơ chế dữ liệu |

## 4. Mô hình receiver tracker làm nền cho mọi feature/nhãn

Theo bản thảo mục 3.2:

- Trạng thái: `x_{t,i} = [x, y, v_x, v_y]^T`, belief `b_{t,i} = N(x̂_{t,i}, P_{t,i})` (eq. 2).
- Dự đoán constant-velocity: `x_{t|t-1} = F x_{t-1|t-1} + w_t`, `Δt = 0.1 s`, hiệp phương sai quá trình theo mô hình **white-acceleration** (eq. 3). Bản thảo **không nêu số cụ thể** cho phương sai gia tốc — ✅ **ĐÃ KHOÁ (WI-2.1)** là `PROCESS_NOISE_ACCEL_STD = 1,5 m/s²`, **đo từ ground truth** (phân vị 68 của gia tốc sau khi làm trơn 5 frame), là LỰA CHỌN KỸ THUẬT chứ không phải "theo bản thảo".
- Đo lường `z = [x, y, v_x, v_y]^T`, hiệp phương sai đo chéo (diagonal) từ độ bất định sender: `σ_p = max{0.25, 2.5(1-c)}`, `σ_v = max{0.5, σ_p}`, với `c` là confidence detector.
- Gán track: quan sát của vehicle (agent 1) dùng Hungarian theo khoảng cách Euclid tâm; UAV candidate được xét **tuần tự**, gán vào track gần nhất trong gate **5 m**.
- Track bị xóa sau **8 frame** liên tiếp không được cập nhật.
- Thứ tự bắt buộc mỗi frame: predict tất cả track → associate + update bằng quan sát vehicle **trước** → mới xét từng UAV candidate.

## 5. Định nghĩa chi tiết 16 feature

Bản thảo chia 4 nhóm: Receiver belief (6), Innovation (2), Sender (4), Channel (4) — khớp đúng 16 cột `POLICY_FEATURE_COLUMNS` trong `src/rba_v2u/schema.py` (chỉ dùng để đối chiếu số lượng/tên nhóm, không copy công thức).

Ký hiệu "🔒 Khóa" = bản thảo nêu công thức rõ ràng. "⚠️ Cần chọn" = bản thảo nêu khái niệm nhưng chưa khóa cách lấy scalar/hằng số — phải quyết định khi code và ghi chú lại là lựa chọn kỹ thuật, không phải trích dẫn bản thảo.

### Nhóm A — Receiver belief (6 feature)

| # | Feature | Trạng thái | Công thức / cách lấy | Ghi chú |
|---|---|---|---|---|
| 1 | `tr(P)` | 🔒 | `tr(P) = Σ_k P_kk` trên ma trận hiệp phương sai 4×4 của track receiver đã associate | Độ bất định tổng thể của track |
| 2 | `position_std` | ✅ **ĐÃ KHOÁ (WI-3.2)** — LỰA CHỌN KỸ THUẬT | `sqrt((P_xx + P_yy)/2)` trên khối `P[0:2,0:2]` | Chọn vì giữ đúng thứ nguyên mét và **cùng thang đo với feature 9**, điều kiện cần để feature 8 cộng được hai phương sai vào cùng mẫu số. `sqrt(P_xx+P_yy)` lớn hơn hệ số √2 nên phá vỡ điều đó; `max(σx, σy)` vứt bỏ trục còn lại. Trùng bản tham chiếu `rba_v2u/tracker.py:117` |
| 3 | `velocity_std` | ✅ **ĐÃ KHOÁ (WI-3.3)** — LỰA CHỌN KỸ THUẬT | `sqrt((P_vxvx + P_vyvy)/2)` trên khối `P[2:4,2:4]` | Cùng hàm gộp với feature 2 |
| 4 | `track_age` | ✅ **ĐÃ KHOÁ (WI-3.4)** — đơn vị **frame** | `track.age`, số frame kể từ khi track được sinh | Chọn frame vì mọi bộ đếm trong `Track` đều là số nguyên frame; quy đổi ra giây chỉ thêm một chỗ có thể nhầm. **Không có track: trả về 0,0** (LỰA CHỌN KỸ THUẬT) — tương đương một track sắp được sinh ra, trùng `rba_v2u/tracker.py:111` |
| 5 | `time_since_external_update` | ✅ **ĐÃ KHOÁ** (WI-2.1/2.5) — đơn vị **frame** | Số frame kể từ lần track này **thực sự nhận một UAV update** gần nhất (không tính update bằng quan sát vehicle) | Track chưa từng nhận UAV update: đếm từ mốc canh `NEVER_RECEIVED_EXTERNAL_UPDATE = 10 000`, tức giá trị = `10 000 + track_age`. Xem ghi chú dưới bảng. |

> **Ghi chú về mốc canh của feature 5 (LỰA CHỌN KỸ THUẬT, bản thảo im lặng).** Bản kế hoạch đầu nêu ví dụ "gán bằng `track_age`". **Đã KHÔNG chọn cách đó.** Lý do: gán bằng `track_age` làm một track *chưa bao giờ* hợp tác trở nên **không phân biệt được** với một track đã nhận tin UAV ngay lúc sinh ra rồi thôi — trong khi đây đúng là hai tình huống mà giá trị của một tin nhắn mới khác nhau nhiều nhất. Mốc canh 10 000 tách hẳn hai nhóm thành hai vùng rời nhau; Random Forest chia theo ngưỡng nên xử lý được ngay, không cần chuẩn hoá. Đã cài ở `constants.NEVER_RECEIVED_EXTERNAL_UPDATE` và có test chốt trong `test_lifecycle.py`.
| 6 | `receiver_speed` | ✅ Đã có nguồn trực tiếp | **Phát hiện khi làm WI-1.0:** file YAML annotation có sẵn khóa **`ego_speed`** (scalar, ví dụ `20.126985`) — chính là tốc độ của agent đang xét. Dùng thẳng `ego_speed` của agent 1, không cần tự tính từ vector vận tốc | Còn 1 điểm cần xác nhận khi code WI-3.6: **đơn vị** (m/s hay km/h) — giá trị ~20 hợp lý cho cả hai. Kiểm tra bằng cách đối chiếu với độ dịch chuyển `lidar_pose` giữa 2 frame liên tiếp (Δt = 0.1 s) |

### Nhóm B — Innovation (2 feature)

| # | Feature | Trạng thái | Công thức | Ghi chú |
|---|---|---|---|---|
| 7 | `innovation_norm` | 🔒 | `ν_{t,j} = z_{t,j} − x̂⁻_{t,i(j)}` (eq. 5); feature lấy **chuẩn Euclid của phần tâm (x,y)**: `‖Δp‖ = ‖[νx, νy]‖₂` | Bản thảo dùng chữ "center innovation" — chỉ phần vị trí, không gồm vận tốc |
| 8 | `nis` (normalized innovation) | 🔒 (dạng xấp xỉ) | Bản thảo mục 4.1: *"normalized score is approximated by the squared center innovation divided by receiver and candidate position variance"* → `NIS ≈ ‖Δp‖² / (σ_receiver_pos² + σ_candidate_pos²)` | Đây **không phải** dạng đầy đủ `νᵀS⁻¹ν`; phải dùng đúng dạng xấp xỉ theo bản thảo, không tự ý dùng công thức NIS chuẩn |

**Edge case chung cho nhóm A+B** (bản thảo mục 4.1): *"If no valid track exists, the implementation assigns the initial receiver uncertainty and a bounded large innovation."* → khi UAV candidate không có track hợp lệ trong gate:
- Các feature nhóm A dùng giá trị hiệp phương sai khởi tạo `P0` (uncertainty ban đầu khi spawn track) thay vì hiệp phương sai của track thật.
- `innovation_norm` và `nis` dùng một giá trị lớn nhưng **bị chặn trên** (bounded), không phải vô cực.
- ✅ **ĐÃ KHOÁ (WI-2.1 và WI-3.7/3.8):** `P0 = diag(2,0², 2,0², 15,0², 15,0²)`; `INNOVATION_NORM_BOUND = 50,0 m`; `NIS_BOUND = 615,38` (**dẫn xuất** từ hai hằng số trên, không phải tham số tự do). Danh sách `_CHUA_KHOA` trong `constants.py` nay **rỗng**.
- **Cách áp chặn cho feature 7 là KẸP (clip), không thay bằng hằng số.** Đã đo: ca này luôn là "có track nhưng ngoài gate" (chưa lần nào danh sách track rỗng), khoảng cách trung vị 17,89 m, max 67,28 m. Kẹp thoả cả hai chữ "bounded large" của bản thảo mà vẫn giữ được thông tin "lệch bao nhiêu" cho 97,7% nhóm đó.

### Nhóm C — Sender (4 feature)

| # | Feature | Trạng thái | Công thức | Ghi chú |
|---|---|---|---|---|
| 9 | `candidate_sigma_pos` (sender position uncertainty) | 🔒 | `σ_p = max{0.25, 2.5(1 − c)}`, `c` = confidence score của candidate | |
| 10 | `candidate_sigma_vel` (sender velocity uncertainty) | 🔒 | `σ_v = max{0.5, σ_p}` | Phụ thuộc trực tiếp feature 9 |
| 11 | `candidate_confidence` | 🔒 | Dùng thẳng confidence score `c` do detector/exporter cung cấp | Không tính lại, lấy nguyên từ cache |
| 12 | `sender_receiver_distance` (agent distance) | ✅ **ĐÃ KHOÁ (WI-3.12)** — LỰA CHỌN KỸ THUẬT | Chuẩn Euclid **3 chiều** giữa phần tịnh tiến `[x,y,z]` của `lidar_pose` hai agent | **Giữ trục z là bắt buộc**: UAV bay cao ~40 m nên độ cao là thành phần chi phối (một frame mẫu: lệch ngang 15,8 m nhưng lệch cao 44,3 m). Bỏ z sẽ biến "UAV ở xa hay gần" thành "UAV lệch ngang bao nhiêu". Bản thảo mục 6.1 có liệt kê một unit test tên *"pose-derived vehicle-UAV distance"*, xác nhận nguồn là pose |

### Nhóm D — Channel (4 feature)

| # | Feature | Trạng thái | Công thức | Ghi chú |
|---|---|---|---|---|
| 13 | `snr_db` | 🔒 (là metadata) | Lấy trực tiếp từ kịch bản channel đang replay | Bản thảo: *"SNR is an input feature... does not model bit errors"* — không sinh lỗi bit thật |
| 14 | `p_loss` | 🔒 (là metadata) | Lấy trực tiếp từ kịch bản channel; **không** phải xác suất delivery thực tế (delivery còn phụ thuộc biến ngẫu nhiên đều `U_{q,t,j}`, eq. 4) | |
| 15 | `delay_ratio` (normalized delay) | ✅ **ĐÃ KHOÁ (WI-3.15)** — LỰA CHỌN KỸ THUẬT | `delay_ms / d_max`, `d_max = 120 ms` (eq. 4) | `d_max` là thang chuẩn hoá **duy nhất bản thảo cung cấp** cho đại lượng này, và mốc 1,0 khi đó trùng đúng ranh giới trượt hạn của eq. 4. **Cố ý KHÔNG kẹp ở 1** — ba mức sweep 300/500/1000 ms cho 2,5 · 4,167 · 8,333, và chính phần vượt ngưỡng mới là thông tin |
| 16 | `message_bits_ratio` (bits) | ✅ **ĐÃ KHOÁ (WI-3.16)** — LỰA CHỌN KỸ THUẬT | `payload_bits / 208`, tức chuẩn hoá theo **chính codec chuẩn** của Bảng 3 | Bằng đúng **1,0** trong toàn bộ thí nghiệm chính (đã xác nhận trên 16.712 dòng thật, phương sai 0); chỉ đổi trong **ablation codec** ở mục 5.4 (*"compares quantized and floating-point object states"*) — đó là chỗ duy nhất bản thảo cho phép kích thước gói thay đổi, nên feature có nghĩa đúng ở chỗ cần. **Không** theo `rba_v2u` (`/1200.0`: số không xuất hiện trong bản thảo, không giải thích được). RF chia theo ngưỡng nên bất biến với phép co giãn — kết quả không đổi, chỉ khác ở chỗ giải thích được |

**Lưu ý quan trọng đã xác nhận ở lượt hỏi trước:** với cấu hình mặc định (SNR=10dB, p_loss=0.0, delay=20ms cố định — mục 5.4 bản thảo), 3/4 feature Channel gần như không có phương sai trong dữ liệu huấn luyện mặc định; chỉ khi bật `channel sweep` mới có biến thiên thật cho `p_loss`/`delay_ratio`.

## 6. Định nghĩa nhãn utility (counterfactual)

### 6.1. Ba tình huống biên cần phân biệt rõ (dễ nhầm lẫn)

| Tình huống | Xảy ra khi | Xử lý theo bản thảo |
|---|---|---|
| (a) Không có track receiver hợp lệ để tính **feature** | Không có track nào trong gate 5m tại thời điểm associate | Feature dùng uncertainty khởi tạo + innovation bị chặn trên (mục 4.1) — candidate **vẫn có** một hàng φ hợp lệ |
| (b) Không có track receiver hợp lệ để tính **nhãn** | Tương tự (a) nhưng ở bước tạo utility ngoại tuyến | Dùng **miss penalty 10 m** làm `ℓ⁻` (mục 4.2) |
| (c) Candidate không khớp được với GT nào | Offline matching không tìm thấy object GT tương ứng | Gán thẳng `u_{t,j} = 0`, **không** tính `ℓ⁻`/`ℓ⁺` (mục 4.2: *"Candidates without an offline ground-truth match receive zero utility"*) |

(a) và (b) là cùng một điều kiện gốc (thiếu track) nhưng ảnh hưởng tới hai đại lượng khác nhau (feature vs nhãn) với hai giá trị mặc định khác nhau — **không được dùng chung một hằng số** cho cả hai.

### 6.2. Công thức chính (mục 4.2, eq. 6–7 của bản thảo)

```
ℓ⁻_{t,j} = ‖ p̂⁻_{t,i(j)} − p^{gt}_{t,j} ‖₂        (eq. 6 — chuẩn Euclid, KHÔNG bình phương)
b⁺_{t,i(j)} = U( b⁻_{t,i(j)}, z_{t,j} )            (Kalman update giả định, trên bản sao tracker)
ℓ⁺_{t,j} = ‖ p̂⁺_{t,i(j)} − p^{gt}_{t,j} ‖₂
u_{t,j} = ℓ⁻_{t,j} − ℓ⁺_{t,j}                       (eq. 7)
```

✅ **Đã chốt: dùng L2 (chuẩn Euclid, mét — KHÔNG bình phương).** Tài liệu diễn giải phụ (`Dien_giai_16_feature...pdf`, mục 3.2/3.4) từng viết `ℓ = ‖·‖²` (khoảng cách bình phương) và tự flag nghi vấn ở mục 11 của chính nó, nhưng đối chiếu với ký hiệu gốc `‖·‖₂` trong bản thảo (chuẩn Euclid) thì đây là cách đọc đúng theo nguyên tắc "bản thảo là phương châm tối cao nhất". Ba căn cứ: (1) `‖·‖₂` là ký hiệu toán chuẩn cho chuẩn Euclid, không phải "bình phương chuẩn"; (2) ngưỡng beneficial `u > 0.02 m` chỉ tự nhiên khi `ℓ` cùng đơn vị mét như chính con số đó; (3) các metric khác trong bản thảo (RMSE_p, eq. 10) đều ở dạng căn — cùng thang khoảng cách thường. Quyết định này áp dụng cho toàn bộ `ℓ⁻`, `ℓ⁺`, `u` khi code `utility_label.py`.

### 6.3. Khớp GT ngoại tuyến (offline matching)

Bản thảo nêu: *"a sender candidate is matched to ground truth for supervision"* nhưng **không khóa thuật toán khớp cụ thể** (ngưỡng khoảng cách, one-to-one hay nearest-neighbor).

✅ **ĐÃ KHOÁ (WI-4.1) — LỰA CHỌN KỸ THUẬT, không phải trích bản thảo:**

- **Thuật toán: nearest-in-gate**, KHÔNG dùng gán một-một (Hungarian). Lý do giống hệt WI-2.4: mỗi candidate là một quyết định truyền tin **độc lập**, nên câu hỏi cần trả lời là *"candidate này nói về vật thể thật nào"*, chứ không phải *"phân chia vật thể thật cho các candidate sao cho tối ưu toàn cục"*. Hai candidate cùng trỏ về một object GT là **hành vi đúng** — đó là khi detector sinh hai hộp trùng cho cùng một xe.
- **Ngưỡng: 5 m** (`OFFLINE_GT_MATCH_GATE_METERS`), gợi ý ban đầu từ mục 5.5 bản thảo.

**Số đo biện minh** (16.712 candidate, 34 sequence) — phân bố khoảng cách tới GT gần nhất **lưỡng cực rõ rệt**:

| | p50 | p90 | p95 | p99 |
|---|---|---|---|---|
| Khoảng cách tới GT gần nhất | 0,42 m | 1,29 m | **11,91 m** | 38,78 m |

Tỉ lệ khớp theo gate: 1 m → 87,30% · 2 m → 91,57% · 3 m → 91,91% · **5 m → 92,19%** · 8 m → 93,69% · 10 m → 94,40%. Giữa 2 m và 8 m đường cong gần như **nằm ngang** (chỉ +2,1 điểm phần trăm trên quãng 6 m), tức có một "thung lũng" giữa hai cụm và 5 m rơi đúng giữa. **Kết luận không nhạy với con số cụ thể** — đó mới là căn cứ mạnh nhất, không phải bản thân con số 5. Nhóm không khớp được có khoảng cách GT trung vị **19,52 m**, tức gate không cắt ngang một vùng dày.

**Không khớp theo `object_id` như bản tham chiếu `src/rba_v2u`** (`experiment.py:82` tra khoá `(sequence, frame, source_object_id)`). Bảng cache của ta cố ý không có cột đó. Đây là lệch theo hướng **mạnh hơn**: khớp theo ID giả định detector biết sẵn mình đang nhìn object nào — thông tin không tồn tại khi triển khai thật — và còn tạo một đường để `object_id` rò ngược vào luồng online.

### 6.4. Ràng buộc bắt buộc khi tính nhãn

- Dùng **bản sao (deep copy)** của receiver tracker cho Kalman update giả định; **không được** cập nhật tracker thật đang dùng để sinh các candidate tiếp theo trong cùng frame.
- GT chỉ được đọc ở bước này; không rò rỉ vào φ, vào association online, vào payload.
- Nhãn nhị phân `beneficial = 1[u > 0.02 m]` **chỉ dùng để báo AUROC trên validation** — Random Forest học hồi quy trên `u` liên tục, không học phân loại.
- Chỉ thực hiện trên sequence thuộc **`train/utility_train` và `train/utility_calibration`** (mục 2) — không chạy bước này trên `val`/`test` khi mục tiêu là build bảng huấn luyện RF (dù `val` có YAML, nó dành riêng cho đánh giá cuối, không được lẫn vào đây).

## 7. Quy trình tạo một hàng dữ liệu (thứ tự bắt buộc)

```
với mỗi sequence q thuộc {utility_train, utility_calibration} (2 tập con của thư mục `train`, theo mục 2 — KHÔNG lặp trên val/test ở đây):
    khởi tạo receiver tracker rỗng
    với mỗi frame t theo đúng thứ tự thời gian, không trộn sequence:
        1. đọc detection cache Ouster của agent1 (vehicle) và agent2 (UAV) tại (q, t)
        2. predict toàn bộ receiver track hiện có (constant-velocity)
        3. associate + update receiver tracker bằng quan sát vehicle (Hungarian)
        4. với mỗi UAV candidate j tại frame t:
            a. tìm track receiver gần nhất trong gate 5m -> i(j) (hoặc None)
            b. build 16 feature φ_{t,j} từ (track receiver, candidate, kịch bản kênh)
               [nếu i(j) là None: dùng uncertainty khởi tạo + innovation bị chặn trên]
            c. gt = offline_match(candidate, ground_truth[q,t])
               nếu gt không tồn tại:
                   u = 0
               else:
                   ℓ⁻ = tracking_loss(track_receiver hoặc miss_penalty_10m, gt)
                   tracker_copy = deep_copy(receiver_tracker)
                   hypothetical_kalman_update(tracker_copy, i(j), candidate)
                   ℓ⁺ = tracking_loss(tracker_copy[i(j)], gt)
                   u = ℓ⁻ - ℓ⁺
            d. ghi hàng (q, t, j, φ_{t,j}[16], ℓ⁻, ℓ⁺, u) vào bảng candidate huấn luyện
        5. tracker thật (không phải bản sao) tiếp tục sang frame t+1

# Ghi chú: cùng logic build_16_features() ở bước 4.b sẽ được TÁI SỬ DỤNG khi chạy chính
# sách learned trên `val` (đánh giá cuối, Nhóm 9 work_breakdown.md) và trên `test` (suy
# luận SEND/NO-SEND không cần GT) — nhưng bước 4.c (offline GT/label) không chạy ở đó.
```

Điểm bắt buộc: bước 4.c **không bao giờ** được làm thay đổi trạng thái tracker thật ở bước 4.b/4.d của các candidate sau trong cùng frame.

## 8. Bảng tổng hợp tham số/công thức cần "khóa" trước khi viết code thật

Đây là danh sách những chỗ bản thảo **không** cho số/công thức cụ thể — phải quyết định tường minh (và ghi lại lý do) trước khi code `main_code`, tuyệt đối không code ngầm rồi coi như "theo bản thảo":

1. ✅ **ĐÃ KHOÁ (WI-2.1)** — Phương sai nhiễu gia tốc (`Q`) trong mô hình white-acceleration: `PROCESS_NOISE_ACCEL_STD = 1,5 m/s²`, **đo từ ground truth của chính bộ dữ liệu** (phân vị 68 của gia tốc sau khi làm trơn cửa sổ 5 frame), không phải số phỏng đoán.
2. ✅ **ĐÃ KHOÁ (WI-3.2/3.3)** — `sqrt((σ_a² + σ_b²)/2)` cho cả hai. Lý do đầy đủ ở bảng mục 5 nhóm A.
3. ✅ **ĐÃ KHOÁ (WI-2.1/2.5)** — Đơn vị `track_age` / `time_since_external_update` là **frame** (Δt = 0,1 s), nhất quán toàn hệ thống. Mốc canh cho track chưa từng hợp tác: xem ghi chú dưới bảng mục 5.
4. Giá trị "initial receiver uncertainty" `P0` ✅ **ĐÃ KHOÁ (WI-2.1)** = `diag(2,0² , 2,0² , 15,0² , 15,0²)`; **đã kiểm chứng ở WI-2.6** bằng phép thử NEES đối chiếu ground truth: độ bất định khai báo 0,442 m so với sai số bám thật 0,377 m (lệch 17%, lệch về phía thận trọng). ✅ **ĐÃ KHOÁ NỐT (WI-3.7/3.8):** `INNOVATION_NORM_BOUND = 50,0 m` (chọn từ phân bố khoảng cách thật: trên p90 của nhóm ngoài gate) và `NIS_BOUND = 615,38` (**dẫn xuất**: `bound²/(σ_P0² + σ_p,min²)`, có test quét toàn miền chứng minh là chặn toàn cục). Quy mô: **19,2% UAV candidate** không có track nào trong gate 5 m.
5. ✅ **ĐÃ KHOÁ (WI-3.12)** — chuẩn Euclid **3 chiều** giữa `[x,y,z]` của hai `lidar_pose`. Giữ trục z là bắt buộc (UAV bay cao ~40 m).
6. ✅ **ĐÃ KHOÁ (WI-3.15)** — `delay_ms / d_max`, không kẹp ở 1. Kèm theo **feature 16** cũng đã khoá (WI-3.16): chuẩn hoá theo chính codec 208 bit của Bảng 3, nên bằng 1,0 ở thí nghiệm chính và chỉ đổi trong ablation codec. **Không** theo `rba_v2u` (`/1200.0` — số không có trong bản thảo, không giải thích được).
7. ✅ **ĐÃ KHOÁ (WI-4.1)** — nearest-in-gate, ngưỡng 5 m, khớp theo **hình học** (không theo `object_id`). Đã kiểm chứng ngưỡng bằng phân bố lưỡng cực; xem mục 6.3.
8. Đơn vị `ℓ⁻`, `ℓ⁺` — dùng chuẩn Euclid (mét), theo đúng ký hiệu `‖·‖₂` trong bản thảo, **không** dùng bình phương dù tài liệu diễn giải phụ có viết vậy.
9. ✅ Đã khóa: chia 25 sequence `train` thành `utility_train` (17) / `utility_calibration` (8), tỉ lệ ≈2:1 theo mục 5.1 bản thảo (mục 2.2). Còn lại: chọn **cụ thể sequence nào** vào phần nào — dùng seed `20260728` để xác định, tái lập được.

## 9. Chia module cho `src/main_code` — theo thư mục con (đã dựng khung, xem work_breakdown.md)

`src/main_code` được tổ chức thành các thư mục con, mỗi thư mục ứng đúng 1 Nhóm trong `work_breakdown.md` (không để phẳng). Hai nhóm khác nhau về nguồn tham khảo:

**Nhóm A — tái sử dụng trực tiếp `V2U4Real/opencood`** (bản thảo yêu cầu dùng đúng official code/checkpoint, không viết lại) — nằm trong `data/`:

| File dự kiến | Trách nhiệm | Gọi vào V2U4Real |
|---|---|---|
| `data/detector_export.py` | Script **tự viết**: load checkpoint PointPillar late-fusion chính thức, chạy `LateFusionDataset` trên sequence Ouster đã chọn (agent 1 + agent 2), xuất box/score/class mỗi frame **sau post-processing đơn tác tử, trước box fusion** (đúng mô tả mục 3.1 bản thảo), lưu cache (định dạng tự chọn, ví dụ NPY/Parquet) — **không** gọi `official_export/export_late_fusion_agents.py` | `opencood.data_utils.datasets.late_fusion_dataset.LateFusionDataset`, `opencood.tools.train_utils.load_saved_model`, `opencood.hypes_yaml.yaml_utils.load_yaml` |
| `data/data_loader.py` | Đọc lại cache do `detector_export.py` tạo ra, ghép theo `(sequence_id, timestamp, agent_id)` thành bảng quan sát dùng cho `features/feature_builder.py` | Không gọi trực tiếp opencood — chỉ đọc output của `detector_export.py` |
| `data/gt_extractor.py` | Trích GT box từ YAML `vehicles` theo đúng quy ước chính thức (class filter, projection) — độc lập với detection cache, chỉ cần YAML train/val | `opencood.data_utils.post_processor.base_postprocessor.generate_object_center`, `box_utils`, `pose_utils` |

⚠️ **Thứ tự bắt buộc trước khi chạy trên dữ liệu thật:** `features/feature_builder.py`/`dataset/candidate_dataset.py` (Nhóm B) đọc detection cache ở bước 1 của quy trình (mục 7) — nên `data/detector_export.py` phải chạy xong (tạo cache) trước thì Nhóm A/B mới có dữ liệu thật để đọc. Việc **viết code** thì không cần chờ — `data/gt_extractor.py` code/test được ngay (YAML train/val đã có sẵn cục bộ). Đã xác nhận cục bộ: checkpoint `pointpillar/.../net_epoch40.pth` có sẵn, GPU khả dụng (NVIDIA GB10), nhưng thư mục checkpoint đang dùng tên file `point_pillar_late_fusion.yaml` thay vì `config.yaml` mà `opencood.hypes_yaml.yaml_utils.load_yaml` yêu cầu khi load qua `model_dir` ([yaml_utils.py:31](../../V2U4Real/opencood/hypes_yaml/yaml_utils.py#L31)) — `data/detector_export.py` cần tự xử lý việc này (copy/rename hoặc trỏ đường dẫn tường minh) khi viết code. Ngoài ra đã phát hiện `opencood` hiện chưa import được trong môi trường (matplotlib API cũ, thiếu `spconv`/`cumm`) — xem work_breakdown.md, phần rà soát môi trường.

**Nhóm B — viết mới hoàn toàn** (V2U4Real không có; chỉ tham khảo logic/thiết kế từ `src/rba_v2u`, không import lại):

| File dự kiến | Trách nhiệm |
|---|---|
| `core/schema.py` | Tên cột, dtype, dataclass `PolicyFeatures`/`CandidateRow`, danh sách cột bị cấm xuất hiện trong feature (GT id/state, oracle gain, beneficial) để tự kiểm tra ràng buộc G0 — **đã code xong, 10 test pass** |
| `core/constants.py` | Toàn bộ tham số đã khóa/chưa khóa (mục 8) — **đã code xong, 7 test pass** |
| `tracking/receiver_tracker.py` | Trạng thái track, predict CV, update Kalman, association Hungarian (vehicle) + nearest-in-gate (UAV), track aging/xóa track |
| `features/feature_builder.py` | Tính 16 feature φ từ (track receiver, candidate, kịch bản kênh) theo đúng Bảng mục 5 ở trên — dùng chung cho cả `utility_train`/`utility_calibration`/`val`/`test` |
| `labels/utility_label.py` | Offline GT matching + tính `ℓ⁻`, `ℓ⁺`, `u` bằng deep-copy tracker (mục 6) — **chỉ gọi khi build bảng huấn luyện RF, trên `utility_train`/`utility_calibration`** (2 tập con của `train`, mục 2). `val` có GT nhưng dùng ở module đánh giá riêng (`evaluation/`, Nhóm 9 `work_breakdown.md`), không qua hàm này. |
| `channel/channel_scenario.py` | Đọc/áp kịch bản kênh (SNR/p_loss/delay mặc định và sweep) |
| `dataset/candidate_dataset.py` | Orchestration xây bảng huấn luyện: lặp sequence/frame/candidate theo mục 7, giới hạn nguồn ở `utility_train`/`utility_calibration`, ghi bảng CP4-tương-đương |
| `model/train_utility_model.py` | Fit RF, chọn ngưỡng τ, đóng băng artifact (Nhóm 7) |
| `policy/policy_replay.py` | 7 baseline, channel delivery, update tracker thật (Nhóm 8) |
| `evaluation/diagnostics.py`, `evaluation/tracking_evaluator.py` | Đánh giá trên `val` (Nhóm 9) |
| `reporting/bootstrap.py`, `reporting/gates.py`, `reporting/report.py` | Thống kê, gates G0-G5, bảng kết quả cuối (Nhóm 10-11) |

Chi tiết vai trò/phụ thuộc/ranh giới "không được phụ thuộc ngược" của từng thư mục con đã ghi đầy đủ trong docstring của mỗi `__init__.py` tương ứng (`src/main_code/<thư_mục>/__init__.py`).

## 10. Checklist trước khi chạy trên dữ liệu thật

- [ ] Không có GT ID / GT state / oracle gain / beneficial lọt vào 16 feature.
- [ ] Chia sequence-disjoint giữa `utility_train`/`utility_calibration`/`val`; không random theo frame. `test` không có YAML nên không tham gia bất kỳ bước nào cần GT.
- [ ] Bảng CP4 candidates dùng để fit RF và chọn ngưỡng τ **chỉ chứa sequence thuộc `train/utility_train` và `train/utility_calibration`**; `val` và `test` không xuất hiện trong bảng này (mục 2).
- [ ] `feature_builder.py` chạy được trên cả `val`/`test` để phục vụ suy luận online/đánh giá cuối, nhưng `val`/`test` không bao giờ đi vào `utility_label.py`/fit model.
- [ ] UAV box trong cache đã ở hệ tọa độ agent 1 (theo late-fusion exporter chính thức).
- [ ] Chỉ dùng dữ liệu Ouster (không Ruby/M1) ở toàn bộ bước đọc cache và YAML.
- [ ] Counterfactual update chỉ chạy trên bản sao tracker, không ảnh hưởng tracker thật.
- [ ] `ℓ⁻`, `ℓ⁺` dùng đơn vị mét (chuẩn Euclid, không bình phương) — đã đối chiếu ký hiệu `‖·‖₂` trong bản thảo.
- [ ] Đã ghi rõ mọi tham số ở mục 8 thành hằng số/cấu hình tường minh trong code, kèm chú thích nguồn là "lựa chọn kỹ thuật" chứ không phải "theo bản thảo".
