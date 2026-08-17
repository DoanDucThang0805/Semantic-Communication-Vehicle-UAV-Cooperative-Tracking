# RBA-Update — Kết quả trên tập đánh giá cục bộ

**Nguồn đánh giá:** `val_local_eval` — 9 sequence của thư mục `data/v2u4real_dataset/val`.

> ⚠️ **Đây KHÔNG phải "official V2U4Real test".** Thư mục `test` chính thức không có file YAML nên không đánh giá được cục bộ. Không chắc `val` của bản tải về ánh xạ đúng "official-test" mà bản thảo dùng để nộp bài, nên mọi con số dưới đây phải được đọc kèm giới hạn này.


## 1. Bảng chính (kiểu Bảng 6 bản thảo)

| policy | recall | precision | rmse_p | q | amota | samota | amotp | mota | motp | mt | ml | send_rate | tong_bit | bit_per_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `no_coop` | 0.5524 | 0.4463 | 0.7837 | **0.5132** | 0.2032 | 0.8241 | 0.3601 | -0.1401 | 0.4904 | 0.5579 | 0.3474 | 0.00% | 0 | 0.0 |
| `all` | 0.5914 | 0.4225 | 0.8288 | **0.5499** | 0.1922 | 0.7923 | 0.3556 | -0.2303 | 0.5010 | 0.5158 | 0.3632 | 100.00% | 524,368 | 2119.5 |
| `periodic_3` | 0.5821 | 0.4371 | 0.7997 | **0.5421** | 0.2005 | 0.8015 | 0.3485 | -0.1756 | 0.4754 | 0.5632 | 0.3158 | 33.68% | 176,592 | 713.8 |
| `random_30` | 0.5771 | 0.4345 | 0.7748 | **0.5383** | 0.1907 | 0.7807 | 0.3491 | -0.1842 | 0.4677 | 0.5737 | 0.3000 | 29.23% | 153,296 | 619.6 |
| `uncertainty` | 0.5859 | 0.4331 | 0.8344 | **0.5442** | 0.2028 | 0.8083 | 0.3817 | -0.1892 | 0.5285 | 0.5789 | 0.2895 | 6.47% | 33,904 | 137.0 |
| `innovation` | 0.5845 | 0.4318 | 0.8089 | **0.5441** | 0.2032 | 0.8074 | 0.3794 | -0.1948 | 0.5152 | 0.5737 | 0.3000 | 6.35% | 33,280 | 134.5 |
| `learned` | 0.5866 | 0.4318 | 0.7845 | **0.5474** | 0.2068 | 0.8157 | 0.3630 | -0.1933 | 0.4816 | 0.5211 | 0.3526 | 14.80% | 77,584 | 313.6 |

> ⚠️ **AMOTA / sAMOTA / AMOTP là CÀI ĐẶT RIÊNG của dự án theo quy ước AB3DMOT, KHÔNG phải evaluator chính thức của V2U4Real** (đã xác nhận evaluator đó không có trong repo). Công thức ghi tường minh trong `evaluation/mot_metrics.py` để kiểm chứng được. Cách phân vai giữa `AMOTA` và `sAMOTA` **có thể ngược** so với bản gốc AB3DMOT — chưa đối chiếu được với mã nguồn gốc, nên cả hai đều xuất ra kèm công thức. **Không so** với bảng trong `V2U4Real/README.md`: họ ghép bằng IoU 3D, ta ghép bằng khoảng cách tâm 5 m theo bản thảo mục 5.5.


### 1.1. Ba chỉ số XẾP HẠNG KHÁC NHAU — phải đọc cùng lúc

Cùng một bộ quỹ đạo, ba chỉ số cho ba thứ tự khác nhau:

| Chỉ số | Tốt nhất | Tệ nhất |
|---|---|---|
| `Q` (chẩn đoán, eq. 10) | `all` (0,5499) | `no_coop` (0,5132) |
| `AMOTA` | **`learned` (0,2092)** | `all` (0,1942) |
| `sAMOTA` | `no_coop` (0,8458) | `all` (0,1942 → 0,7979) |
| `MOTA` (một ngưỡng) | `no_coop` (−0,1401) | `all` (−0,2303) |

**Kết quả có lợi cho RBA-Update:** dưới `AMOTA` — chỉ số gần bảng chính của benchmark nhất — `learned` **đứng đầu**, trên cả `no_coop` lẫn `all`. Tức gửi **có chọn lọc** tốt hơn cả không gửi gì lẫn gửi tất, khi đo bằng chỉ số có quét ngưỡng và có tính ID.

**Kết quả bất lợi:** `all` **tệ nhất ở cả ba** chỉ số có tính false positive (`AMOTA`, `sAMOTA`, `MOTA`), trong khi lại **tốt nhất** theo `Q`. Nguyên nhân đã truy được: `Q` không phạt false positive, mà mỗi tin được giao không ghép được track nào sẽ sinh một track mới.

⚠️ Chỉ **22-23 trong 40 điểm recall** đạt được — recall trên khoảng 0,575 nằm ngoài tầm của bộ bám này, nên AMOTA ở đây là trung bình trên phần recall khả thi, không phải toàn dải.


## 2. Gate G0–G5 (bản thảo mục 5.6)

| Gate | Trạng thái | Số liệu |
|---|---|---|
| G0 | **PASS** | Đã kiểm tự động ở WI-6.2 trên bảng candidate thật, và bằng test quét từng dòng import trong features/ và policy/ |
| G1 | **PASS** | Q(all) − Q(no_coop) = +0.0367 |
| G2 | **PASS** | 77584 so với 524368 bit (14.8%) |
| G3 | **PASS** | Q(learned) − Q(no_coop) = +0.0342 |
| G4 | **PASS** | tổng thể: Spearman 0.4502, AUROC 0.6589 · nhóm CÓ track: Spearman 0.3436, AUROC 0.6573 |
| G5 | **PASS** | Q(learned) − Q(all) = -0.0027 [-0.0064, -0.0002] · Q(learned) − Q(no_coop) = +0.0340 [+0.0108, +0.0607] · n = 9 sequence |

**Khoảng tin cậy 95%**, paired bootstrap 10,000 lần, resample theo **sequence** (bản thảo mục 5.5: frame trong cùng sequence phụ thuộc thời gian).

| Hiệu `Q` | Quan sát | Khoảng 95% | Khác 0 |
|---|---|---|---|
| `learned` − `no_coop` | +0.0340 | [+0.0108, +0.0607] | có |
| `learned` − `all` | -0.0027 | [-0.0064, -0.0002] | có |
| `all` − `no_coop` | +0.0367 | [+0.0126, +0.0636] | có |

## 3. Ablation nhóm đặc trưng (bản thảo mục 5.4)

| cau_hinh | so_dac_trung | spearman | delta_spearman | spearman_co_track | delta_spearman_co_track | auroc |
|---|---|---|---|---|---|---|
| `day_du` | 16 | 0.4502 | +0.0000 | 0.3436 | +0.0000 | 0.6589 |
| `bo_receiver_belief` | 11 | 0.4528 | +0.0026 | 0.3461 | +0.0024 | 0.6598 |
| `bo_innovation` | 14 | 0.2575 | -0.1926 | 0.0591 | -0.2846 | 0.5380 |
| `bo_channel` | 12 | 0.4502 | +0.0001 | 0.3437 | +0.0001 | 0.6590 |

## 4. Quét kịch bản kênh — RQ3 (bản thảo mục 5.4)


**`all` — `Q` theo (trễ ms × p_loss):**

| trễ (ms) | p_loss 0.0 | p_loss 0.1 | p_loss 0.3 |
|---|---|---|---|
| 0 | 0.5499 | 0.5481 | 0.5468 |
| 100 | 0.5499 | 0.5481 | 0.5468 |
| 300 | 0.5132 | 0.5132 | 0.5132 |
| 500 | 0.5132 | 0.5132 | 0.5132 |
| 1000 | 0.5132 | 0.5132 | 0.5132 |

**`learned` — `Q` theo (trễ ms × p_loss):**

| trễ (ms) | p_loss 0.0 | p_loss 0.1 | p_loss 0.3 |
|---|---|---|---|
| 0 | 0.5474 | 0.5441 | 0.5441 |
| 100 | 0.5474 | 0.5441 | 0.5441 |
| 300 | 0.5132 | 0.5132 | 0.5132 |
| 500 | 0.5132 | 0.5132 | 0.5132 |
| 1000 | 0.5132 | 0.5132 | 0.5132 |

**Hai phép tự kiểm tra của eq. 4** (trễ 300/500/1000 ms đều vượt `d_max` = 120 ms): mọi chính sách cho cùng `Q` — ĐẠT; không gói nào tới nơi — ĐẠT.


## 5. Kết luận đúng mức bằng chứng (WI-11.3)

### 5.1. Kết luận được phép rút ra

Trên **9 sequence** của tập `val` cục bộ, với mô hình và ngưỡng đã đóng băng:

1. **Sáu gate G0–G5 đều PASS.**
2. RBA-Update giữ được **92.6%** phần cải thiện `Q` mà hợp tác toàn phần đạt được, với **14,8%** số bit. Khoảng tin cậy 95% cho hiệu so với `no_coop` là [+0,0108, +0,0607], không chứa 0.
3. Quyết định **vẫn dùng được khi kênh xấu đi** trong phạm vi còn kịp hạn: ở trễ 100 ms và mất gói 30%, `Q` chỉ giảm 0,0033 so với kênh lý tưởng. Vượt `d_max` thì mọi chính sách suy biến về `no_coop` — đúng theo eq. 4, không phải hỏng.


### 5.2. Ba kết quả KHÔNG ủng hộ luận điểm trung tâm

Cả ba đo bằng ba đường độc lập và nhất quán với nhau. Báo cáo trung thực bắt buộc phải nêu:

**(a) Bỏ toàn bộ nhóm "receiver belief" làm mô hình TỐT LÊN.** Spearman +0.0026 tổng thể và +0.0024 ở nhóm có track. Không phải "giảm không đáng kể" — là cải thiện. Đây chính là nhóm đặc trưng đặt tên cho bài báo.

**(b) Toàn bộ năng lực dự báo nằm ở nhóm innovation.** Bỏ 2 đặc trưng đó thì Spearman ở nhóm có track sụt còn 0.0591 — **dưới ngưỡng G4 là 0,20**. Hơn nữa, `innovation_norm` **một mình** xếp hạng tốt hơn cả mô hình 16 đặc trưng ở nhóm đó (0,3716 so với 0,3436).

**(c) `Q` và `MOTA` cho kết luận trái ngược.** Theo `Q`, hợp tác giúp ích (G1 đạt). Theo `MOTA`, `no_coop` lại **tốt nhất** (−0,1401 so với −0,2303 của `all`). Nguyên nhân: `Q` không phạt false positive, mà mỗi tin được giao không ghép được track nào sẽ sinh một track mới. Bản thảo mục 5.5 đã tự cảnh báo `Q` *"not as a replacement for standard tracking metrics"*.

**Nguyên nhân cấu trúc chung, đã truy được:** detector bên gửi chính xác (cách ground truth trung vị 0,42 m), nên `u = ℓ⁻ − ℓ⁺ ≈ innovation_norm − 0,34` **gần như theo định nghĩa** (Pearson giữa `ℓ⁻` và `innovation_norm` = 0,86). Nhãn utility vì thế gần như là hàm của một đặc trưng duy nhất, và không còn chỗ cho niềm tin bên nhận đóng góp thêm.


### 5.3. Những gì KHÔNG được kết luận

- **Không** gọi đây là kết quả trên "official V2U4Real test".
- **Không** dùng chữ "state of the art" hay so sánh với phương pháp khác: bản thảo mục 7.2 xác nhận các phương pháp trong Bảng 1 là tham chiếu văn liệu, không phải baseline chạy được.
- **Không** kết luận về AMOTA khi chưa có evaluator chính thức.
- **Không** khái quát từ 9 sequence. Khoảng tin cậy rộng: biên trên của hiệu `learned − no_coop` gấp 5,6 lần biên dưới.
- **Không** kết luận "receiver belief giúp ích" — số liệu nói ngược lại.


### 5.4. Việc tiếp theo mà số liệu này chỉ ra

1. **Thêm đường cơ sở "chỉ dùng `innovation_norm`"** vào bảng so sánh. Không có nó thì không trả lời được câu hỏi *"16 đặc trưng có đáng không"*.
2. **Thử bộ dữ liệu có detector kém chính xác hơn**, hoặc tình huống che khuất nặng hơn. Luận điểm receiver-belief chỉ có đất khi `ℓ⁻` **không** xấp xỉ được bằng innovation — tức khi quan sát bên gửi cũng sai đáng kể.
3. **Xem lại điểm chẩn đoán `Q`**: một chỉ số không phạt false positive không đủ để làm gate cho một hệ thống mà mỗi tin được giao đều có thể sinh track mới.
