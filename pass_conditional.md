# RBA-Update — PASS/FAIL Conditions

Tài liệu này dùng để đối chiếu kết quả thực nghiệm của **RBA-Update**. Điền số liệu vào cột `Kết quả`, sau đó đánh dấu `PASS` hoặc `FAIL`.

> **Quy tắc khóa:** Không thay đổi ngưỡng sau khi đã xem kết quả test. Mọi so sánh thống kê phải dùng đơn vị **sequence**, không dùng từng frame độc lập.

> **Lần đối chiếu đã điền:** 18/08/2026, từ kết quả dữ liệu thật trong
> `rba_v2u_resource_v2/work/remapped_full`. Giao thức thực tế là official-train
> cho train/validation và toàn bộ official-val làm held-out test. Official-test
> không được dùng vì bản phát hành không có YAML pose/ground truth. Tracking dùng
> bản tái lập metric AB3DMOT công khai; đây không phải adapter/evaluator V2U4Real
> chính thức chưa được tác giả công bố.
> Các thí nghiệm bổ sung của bản thảo (ablation, codec, matched-budget và
> channel sweep đủ baseline) nằm trong `work/remapped_full/manuscript`.

## 1. Ký hiệu

- `Receiver-only`: xe chỉ sử dụng quan sát của chính xe, không nhận packet UAV.
- `All-object`: gửi toàn bộ object candidate của UAV.
- `RBA`: chính sách RBA-Update.
- `Q = Recall - 0.05 × RMSE_p`.
- `Bits`: tổng số payload bit truyền đi.
- `bit/s`: bitrate trung bình.
- `Send%`: tỷ lệ object candidate được chọn gửi.
- `CI95%`: khoảng tin cậy 95% tính bằng paired bootstrap theo sequence.
- Biên không thua kém đã khóa: `δQ = 0.02`.

---

## 2. Các cổng bắt buộc của bản thảo: G0–G5

| Mã | Điều kiện kiểm tra | Công thức/ngưỡng PASS | Kết quả | PASS/FAIL |
|---|---|---|---:|:---:|
| G0 | Không rò rỉ ground truth | Không có GT ID, GT state hoặc oracle utility trong feature online, association và packet | Không phát hiện leakage; unit test PASS | **PASS** |
| G1 | Quan sát UAV thực sự hữu ích | `Q_All-object > Q_Receiver-only` | `0.071076 - 0.064871 = +0.006205` | **PASS** |
| G2 | RBA tiết kiệm truyền thông | `Bits_RBA < Bits_All-object` | `34,944 < 524,368` bit; giảm `93.34%` | **PASS** |
| G3 | RBA không tệ hơn Receiver-only quá biên cho phép | `Q_RBA - Q_Receiver-only ≥ -0.02` | `+0.004615 ≥ -0.02` | **PASS** |
| G4a | Utility dự đoán được trên validation | `Spearman ≥ 0.20` | `0.550388 ≥ 0.20` | **PASS** |
| G4b | Phân biệt được update hữu ích (`u > 0.02 m`) | `AUROC ≥ 0.62` | `0.698819 ≥ 0.62` | **PASS** |
| G5 | Kết luận được hỗ trợ thống kê | CI95% theo paired bootstrap trên sequence hỗ trợ kết luận quality–bit | `ΔQ_RBA-Receiver = +0.009409`, CI95% `[+0.001725, +0.019441]`, 9 sequence, 2,000 bootstrap | **PASS** |

### Quy tắc dừng

- **G0 FAIL:** kết quả online không hợp lệ do rò rỉ thông tin oracle.
- **G1 FAIL:** dừng kết luận về chính sách gửi; cần kiểm tra detector, tọa độ, đồng bộ, association và tracker.
- **G4a hoặc G4b FAIL sau khi G1 PASS:** utility hiện tại chưa đủ khả năng dự đoán; chưa được kết luận RBA học được object nào đáng gửi.
- **G2 FAIL:** RBA không đạt mục tiêu tiết kiệm tài nguyên.
- **G3 hoặc G5 FAIL:** chưa có bằng chứng an toàn về chất lượng tracking.

---

## 3. Điều kiện giữ chất lượng so với All-object

Các điều kiện sau cần thiết để tuyên bố: **RBA dùng ít bit hơn nhưng giữ gần như toàn bộ lợi ích tracking của All-object**.

| Mã | Điều kiện kiểm tra | Công thức/ngưỡng PASS | Kết quả | PASS/FAIL |
|---|---|---|---:|:---:|
| Q1 | RBA không thua All-object quá biên cho phép | `Q_RBA - Q_All-object ≥ -0.02` | `-0.001590 ≥ -0.02` | **PASS** |
| Q2 | Tracking metric chính không giảm đáng kể | AMOTA/MOTA của RBA nằm trong biên non-inferiority đã khóa | `ΔAMOTA=-0.542` điểm; `ΔMOTA=+1.498` điểm so với All-object, nhưng chưa khóa biên AMOTA/MOTA trước test | **CHƯA XÁC ĐỊNH** |
| Q3 | Tiết kiệm bit có ý nghĩa | `Bits_RBA < Bits_All-object` và CI95% xác nhận mức giảm | RBA ít bit hơn ở 9/9 sequence; trung bình `-54,380.44` bit/sequence, CI95% `[-74,769.07, -35,822.22]` | **PASS** |
| Q4 | RBA vẫn tốt hơn Receiver-only | AMOTA/MOTA/Recall cao hơn hoặc RMSE thấp hơn Receiver-only | Recall `+0.005731`; nhưng AMOTA `-0.248` điểm, MOTA `-0.353` điểm và RMSE `+0.0223 m` | **PASS theo điều kiện OR; kết quả hỗn hợp** |

### Số liệu cần điền

| Policy | AMOTA ↑ | MOTA ↑ | Recall ↑ | RMSE_p ↓ | Q ↑ | Total bits ↓ | bit/s ↓ | Send% ↓ | Delivery% ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Receiver-only | 9.982 | 36.467 | 12.621% | 1.227 | 0.064871 | 0 | 0.00 | 0.000% | — |
| All-object | 10.276 | 34.616 | 13.303% | 1.239 | 0.071076 | 524,368 | 2,119.51 | 100.000% | 100.000% |
| Periodic-3 | 10.159 | 35.736 | 13.073% | 1.221 | 0.069691 | 176,592 | 713.79 | 33.677% | 100.000% |
| Random-30 | 10.090 | 35.833 | 13.020% | 1.215 | 0.069468 | 156,208 | 631.40 | 29.790% | 100.000% |
| Uncertainty | 9.697 | 36.113 | 13.232% | 1.274 | 0.068630 | 33,904 | 137.04 | 6.466% | 100.000% |
| Innovation | 9.526 | 35.992 | 13.184% | 1.259 | 0.068878 | 35,984 | 145.45 | 6.862% | 100.000% |
| RBA-Update | 9.734 | 36.113 | 13.195% | 1.249 | 0.069487 | 34,944 | 141.24 | 6.664% | 100.000% |

---

## 4. Điều kiện chứng minh đóng góp Receiver-Belief-Aware

RBA phải có quality–bit trade-off tốt hơn các trigger đơn giản. Tại cùng bitrate, RBA phải có chất lượng cao hơn; hoặc tại cùng chất lượng, RBA phải dùng ít bit hơn.

| Mã | So sánh/ablation | Tiêu chí PASS | Kết quả | PASS/FAIL |
|---|---|---|---:|:---:|
| N1 | RBA so với Uncertainty | RBA có quality–bit trade-off tốt hơn | Match gần nhất: `141.24` so với `137.04 bit/s`; `ΔQ_seq(RBA-Uncertainty)=-0.001015`, CI95% `[-0.004706,+0.001473]` | **CHƯA PASS** — CI cắt 0 |
| N2 | RBA so với Innovation | RBA có quality–bit trade-off tốt hơn | `141.24` so với `145.45 bit/s`; `ΔQ_seq=+0.000862`, CI95% `[+0.000236,+0.001563]` | **PASS** |
| N3 | RBA so với Random | RBA có quality–bit trade-off tốt hơn | `141.24` so với `139.56 bit/s`; `ΔQ_seq=+0.004951`, CI95% `[+0.000878,+0.009972]` | **PASS** |
| N4 | RBA so với Periodic | RBA có quality–bit trade-off tốt hơn | `141.24` so với `146.29 bit/s`; `ΔQ_seq=+0.007630`, CI95% `[+0.001540,+0.016428]` | **PASS** |
| N5 | Bỏ receiver covariance/track age/time-since-update | Full model tốt hơn ablation | `ΔQ_seq(full-ablation)=+0.000056`, CI95% `[-0.001026,+0.001224]`; ablation có AMOTA cao hơn `0.303` điểm | **CHƯA PASS** |
| N6 | Bỏ innovation/NIS | Full model tốt hơn ablation | Validation giảm, nhưng `ΔQ_seq(full-ablation)=-0.002127`, CI95% `[-0.005513,+0.000014]`; AMOTA ablation cao hơn `0.179` điểm | **CHƯA PASS** |
| N7 | Chỉ dùng sender confidence | Full model tốt hơn sender-only | Full dự đoán validation tốt hơn và dùng ít bit hơn, nhưng `ΔQ_seq(full-sender)=-0.001779`, CI95% `[-0.005541,+0.000822]`; tracking hỗn hợp | **CHƯA PASS** |

### Bảng ablation

| Variant | Spearman ↑ | AUROC ↑ | AMOTA ↑ | Q ↑ | bit/s ↓ | Send% ↓ | CI95%/ghi chú |
|---|---:|---:|---:|---:|---:|---:|---|
| Full feature set | 0.550388 | 0.698819 | 9.734 | 0.069487 | 141.24 | 6.664% | `ΔQ` so với Receiver CI95% `[+0.001725, +0.019441]` |
| Without receiver belief | 0.548967 | 0.697762 | 10.037 | 0.069654 | 204.30 | 9.639% | `ΔQ(full-ablation)` CI95% `[-0.001026,+0.001224]` |
| Without innovation/NIS | 0.498841 | 0.653052 | 9.913 | 0.069631 | 143.77 | 6.783% | `ΔQ(full-ablation)` CI95% `[-0.005513,+0.000014]` |
| Sender confidence only | 0.187106 | 0.523886 | 10.424 | 0.069433 | 435.51 | 20.547% | `ΔQ(full-ablation)` CI95% `[-0.005541,+0.000822]` |
| Without channel features | 0.550374 | 0.698829 | 9.709 | 0.069532 | 144.61 | 6.823% | `ΔQ(full-ablation)` CI95% `[-0.000553,+0.000051]` |

---

## 5. Điều kiện cho tuyên bố channel-aware

> Chỉ đánh dấu phần này nếu bài báo muốn tuyên bố **quyết định truyền là channel-aware**. Nếu utility vẫn là `u = l⁻ - l⁺` và không phản ánh delivery/cost, chỉ nên tuyên bố RBA được *đánh giá dưới packet loss và delay*.

| Mã | Điều kiện kiểm tra | Tiêu chí PASS | Kết quả | PASS/FAIL |
|---|---|---|---:|:---:|
| C1 | Packet loss tăng | Tại `p_loss = 0.1` và `0.3`, RBA vẫn có trade-off tốt hơn baseline | Đủ 7 policy/scenario; RBA hơn Innovation nhưng chưa hơn Uncertainty theo CI, nên không đạt yêu cầu với toàn bộ baseline | **CHƯA PASS** |
| C2 | Delay tăng nhưng vẫn trong deadline | Tại các mức `delay ≤ 120 ms`, RBA vẫn có trade-off tốt hơn baseline | Kết quả 0 và 100 ms trùng nhau đúng theo mô hình deadline-gate; quan hệ với baseline giữ nguyên, gồm cả N1 chưa PASS | **CHƯA PASS** |
| C3 | Channel features có đóng góp | Full model tốt hơn `Without channel features` | `ΔQ_seq(full-ablation)=-0.000167`, CI95% `[-0.000553,+0.000051]`; validation gần như không đổi | **FAIL** |
| C4 | Utility phản ánh khả năng giao gói | Nhãn có `P_deliver`, deadline và/hoặc communication cost | Utility hiện là `l⁻ - l⁺`, không chứa `P_deliver` hoặc cost | **FAIL** |
| C5 | SNR có tác động vật lý hoặc xác suất delivery | SNR không chỉ là metadata không liên quan tới nhãn/kênh | SNR đang cố định 10 dB và không điều khiển delivery/utility | **FAIL** |

### Bảng channel sweep

| Delay (ms) | p_loss | Policy | AMOTA ↑ | Q ↑ | bit/s ↓ | Send% ↓ | On-time delivery% ↑ | PASS/FAIL |
|---:|---:|---|---:|---:|---:|---:|---:|:---:|
| 0 | 0.0 | RBA | 9.734 | 0.069487 | 141.24 | 6.664% | 100.000% | Đã đánh giá |
| 0 | 0.1 | RBA | 9.743 | 0.069744 | 149.65 | 7.061% | 90.449% | Đã đánh giá |
| 0 | 0.3 | RBA | 9.673 | 0.069375 | 165.63 | 7.814% | 74.112% | Đã đánh giá |
| 100 | 0.0 | RBA | 9.734 | 0.069487 | 141.24 | 6.664% | 100.000% | Đã đánh giá |
| 100 | 0.1 | RBA | 9.743 | 0.069744 | 149.65 | 7.061% | 90.449% | Đã đánh giá |
| 100 | 0.3 | RBA | 9.673 | 0.069375 | 165.63 | 7.814% | 74.112% | Đã đánh giá |
| 300 | 0.0/0.1/0.3 | RBA | Không chấm | 0.064871 | 339.66 | 16.026% | 0.000% | Quá deadline |
| 500 | 0.0/0.1/0.3 | RBA | Không chấm | 0.064871 | 339.66 | 16.026% | 0.000% | Quá deadline |
| 1000 | 0.0/0.1/0.3 | RBA | Không chấm | 0.064871 | 339.66 | 16.026% | 0.000% | Quá deadline |

**Không dùng delay 300/500/1000 ms để chứng minh RBA còn hữu ích:** với deadline `d_max = 120 ms`, mọi packet ở các mức này đều bị loại và tất cả policy trở về Receiver-only.

Một utility channel-aware hợp lý có thể được định nghĩa:

```text
u_effective = P_deliver × (l⁻ - l⁺) - λB
```

---

## 6. Kiểm tra tính hợp lệ của thí nghiệm

| Mã | Điều kiện | PASS/FAIL |
|---|---|:---:|
| V1 | Train/validation/test được chia theo complete sequence, không chia từng frame | **PASS** |
| V2 | Test không được dùng để train Random Forest hoặc chọn threshold | **PASS** |
| V3 | Tất cả policy dùng chung detector cache | **PASS** |
| V4 | Tất cả policy dùng cùng keyed channel realization | **PASS** |
| V5 | Báo cáo số lượng sequence của từng split | **PASS** — 17/8/9 |
| V6 | Báo cáo checkpoint/signature và cấu hình detector | **PASS** |
| V7 | Confidence interval được bootstrap theo sequence | **PASS** — 2,000 bootstrap |
| V8 | Payload được tính đúng 208 bit cho mỗi packet đã chọn gửi | **PASS** — `34,944/168 = 208` bit |
| V9 | Báo cáo cả send rate và on-time delivery rate | **PASS** |
| V10 | Metric chính sử dụng official V2U4Real tracking evaluator | **FAIL theo câu chữ gốc** — adapter/evaluator chính thức không được công bố; hiện dùng bản tái lập AB3DMOT công khai đã kiểm chứng |

---

## 7. Kết luận PASS/FAIL cuối cùng

### Mức 1 — Pipeline hợp lệ

PASS khi: `G0`, `G1` và `V1–V10` đều PASS.

- [ ] PASS nghiêm ngặt
- [x] FAIL nghiêm ngặt do V10

**PASS có điều kiện theo phạm vi đã chấp nhận:** nếu thay V10 bằng yêu cầu
“bản tái lập metric AB3DMOT công khai đã kiểm chứng”, pipeline hiện tại đạt Mức 1.

### Mức 2 — Ý tưởng RBA cơ bản được chứng minh

PASS khi: `G0–G5`, `Q1–Q4` và `V1–V10` đều PASS.

- [ ] PASS
- [x] CHƯA PASS — Q2 chưa có biên AMOTA/MOTA khóa trước test và V10 FAIL theo câu chữ gốc

### Mức 3 — Đóng góp Receiver-Belief-Aware thuyết phục

PASS khi: Mức 2 PASS và `N1–N7` PASS.

- [ ] PASS
- [x] CHƯA PASS — N1, N5, N6 và N7 không có CI dương hỗ trợ claim; N2–N4 PASS

### Mức 4 — Được phép tuyên bố channel-aware

PASS khi: Mức 3 PASS và `C1–C5` PASS.

- [ ] PASS
- [x] FAIL — C1–C2 chưa đủ với toàn bộ baseline; C3–C5 FAIL

## 8. Câu kết luận chỉ được dùng khi Mức 3 PASS

> RBA-Update lựa chọn một phần object update của UAV dựa trên receiver belief và giữ chất lượng tracking gần All-object trong khi giảm chi phí truyền thông; đồng thời đạt quality–bit trade-off tốt hơn các trigger uncertainty, innovation, random và periodic.

Nếu chỉ Mức 2 PASS, không nên khẳng định lợi ích đến riêng từ receiver belief. Nếu Mức 4 FAIL, không nên sử dụng tuyên bố channel-aware.

## 9. Kết luận của lần đối chiếu 18/08/2026

- **G0–G5: PASS toàn bộ.**
- **Mức 1: PASS có điều kiện** theo ngoại lệ đã chấp nhận về official-test và
  evaluator; **FAIL nghiêm ngặt** nếu giữ nguyên V10.
- **Mức 2: chưa PASS** vì Q2 không có biên non-inferiority AMOTA/MOTA được khóa
  trước khi xem test.
- **Các thí nghiệm còn thiếu của Table 7, codec ablation, matched-budget và
  channel sweep đã chạy đủ.** Việc chưa PASS bên dưới là do kết quả không hỗ trợ
  claim, không phải do thiếu file kết quả.
- **Mức 3: chưa PASS**: N2–N4 PASS, nhưng N1/N5/N6/N7 chưa được CI hỗ trợ.
- **Mức 4: FAIL**; kết quả chỉ cho phép nói “được đánh giá dưới packet loss và
  delay”, không được tuyên bố policy là channel-aware.
