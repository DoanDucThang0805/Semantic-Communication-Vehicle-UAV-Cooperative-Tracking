---
title: "BÁO CÁO KẾT QUẢ CUỐI CÙNG RBA-UPDATE"
subtitle: "Đối chiếu huong_dan_toi_uu_tai_nguyen.pdf và rba_update_manuscript.pdf"
date: "Ngày 18 tháng 08 năm 2026"
lang: vi
---

## Tóm tắt điều hành

Báo cáo này tổng hợp bộ kết quả cuối cùng của RBA-Update sau khi đọc lại hai tài
liệu yêu cầu, rà soát công thức với mã nguồn, sửa các sai lệch triển khai, chạy
lại toàn bộ thí nghiệm trên dữ liệu thật và kiểm tra tính toàn vẹn của artifact.
Nguồn kết quả hợp lệ duy nhất là:

`rba_v2u_resource_v2/work/reviewed_final`

Các kết quả trong `work/remapped_full` và `work/reviewed_full` đã bị thay thế và
không được sử dụng để viết bài. Nguyên nhân chính là cache UAV vốn đã nằm trong
hệ tọa độ `agent1_ego`, nhưng converter cũ còn thực hiện thêm phép biến đổi
`agent2 -> agent1`. Ngoài ra, lượt audit cuối đã sửa thứ tự gate/Hungarian, xử lý
track qua frame detector rỗng và thống nhất class/range giữa utility, diagnostic
và tracking evaluator.

Kết luận tổng quát như sau:

> **Kết quả đạt yêu cầu triển khai cho các gate G0--G5 và chứng minh được
> trade-off Q--bit trên held-out official-validation. RBA-Update giảm 93.46%
> payload bit so với All-object và giữ 86.74% phần cải thiện Q của All-object so
> với Receiver-only. Tuy nhiên, kết quả không chứng minh RBA cải thiện AMOTA,
> không chứng minh riêng receiver belief/innovation/channel feature tạo ra lợi
> ích nhân quả, và không đủ để gọi policy là channel-aware.**

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# PHẦN I — BÁO CÁO KẾT QUẢ CHO TÀI LIỆU HƯỚNG DẪN TỐI ƯU TÀI NGUYÊN

Phần này báo cáo riêng mức độ hoàn thành các yêu cầu trong
`huong_dan_toi_uu_tai_nguyen.pdf`, gồm dữ liệu, giao thức, checkpoint, metric
tracking, accounting tài nguyên và các gate quyết định G0--G5.

## 1. Phạm vi dữ liệu và phân chia

Thí nghiệm sử dụng detector export từ V2U4Real với hai nhánh dùng chung trọng số
PointPillar. `LateFusionDataset` đưa point cloud của cả hai agent về hệ tọa độ
agent-1 ego trước detector preprocessing. Các box được lưu riêng cho từng agent
trước cross-agent fusion, nhờ đó mọi policy sử dụng cùng một detector cache.

Giao thức thực tế:

- official-train được chia thành 17 sequence train và 8 sequence validation;
- toàn bộ official-val được dùng làm 9 sequence held-out test;
- train/validation/test không có sequence giao nhau;
- không chia ngẫu nhiên từng frame;
- official-test annotations và adapter/evaluator chưa được công bố, nên kết quả
  không được gọi là official-test benchmark.

| Hạng mục | Giá trị |
|---|---:|
| Số observations | 40,173 |
| Số ground-truth boxes | 169,802 |
| Train sequences | 17 |
| Validation sequences | 8 |
| Held-out test sequences | 9 |
| Held-out test frames | 2,474 |
| UAV candidates trên held-out test | 2,521 |
| Bootstrap samples | 2,000 |
| Confidence level | 95% |
| Seed | 20260728 |

## 2. Cấu hình khóa

- Tracker: trạng thái `[x, y, vx, vy]`, `dt = 0.1 s`, association gate 5 m,
  xóa track sau 8 missed frames.
- Utility model: Random Forest, 80 trees, độ sâu tối đa 9, minimum leaf size 15,
  2 CPU jobs.
- Learned threshold: phân vị 0.7 của prediction trên validation.
- Deadline: 120 ms.
- Channel sweep: delay `{0, 100, 300, 500, 1000}` ms và packet loss
  `{0, 0.1, 0.3}`.
- Tracking population: `car + truck`, prediction class
  `vehicle + car + truck`, range XY `[-15, -80, 100, 80]` m.
- Tracking match: oriented 3-D IoU tối thiểu 0.25.
- Payload chính: 203 field bits, padding thành 208 bits = 26 bytes.

## 3. Kết quả thực thi yêu cầu của tài liệu hướng dẫn

### 3.1. Trạng thái các checkpoint/yêu cầu chính

| Nhóm yêu cầu | Bằng chứng cuối | Trạng thái |
|---|---|:---:|
| Materialization và detector cache | Real archives và shared PointPillar pre-fusion cache đã hoàn thành | PASS |
| Canonical protocol | 40,173 observations; 169,802 GT; sequence-disjoint split | PASS |
| Utility candidates/model | Validation Spearman/AUROC và threshold đã lưu | PASS |
| Policy replay | 7 policy dùng chung detections và paired channel randomness | PASS |
| Codec/bit accounting | 208 bits/packet; tổng bit và bitrate nhất quán | PASS |
| Channel scenarios | 5 delay x 3 loss x 7 policy = 105 aggregate rows | PASS |
| Sequence statistics | 945 channel-sequence rows; paired bootstrap 9 sequences | PASS |
| Tracking evaluation | 7 policy; public-AB3DMOT-compatible metrics | PASS có điều kiện |
| Unit/protocol tests | 14/14 | PASS |
| Run/input integrity | Config, observations, GT, candidates và model hash khớp | PASS |

### 3.2. Gate G0--G5

| Gate | Điều kiện khóa | Kết quả cuối | Trạng thái |
|---|---|---:|:---:|
| G0 | Không GT leakage trong feature, association, payload online | Không phát hiện leakage; unit test đạt | **PASS** |
| G1 | `Q_All > Q_No` | `0.480967 - 0.449147 = +0.031820` | **PASS** |
| G2 | `Bits_RBA < Bits_All` | `34,320 < 524,368`, giảm 93.455% | **PASS** |
| G3 | `Q_RBA - Q_No >= -0.02` | `+0.027600 >= -0.02` | **PASS** |
| G4 | Spearman `>= 0.20`, AUROC `>= 0.62` | `0.550185`, `0.697985` | **PASS** |
| G5 | CI95% Q dương và RBA ít bit hơn All | `+0.021316`, CI `[0.007901, 0.037832]` | **PASS** |

## 4. Kết luận Phần I

**G0--G5 PASS toàn bộ; pipeline, tracking, metric tracking và accounting tài
nguyên đã có artifact đầy đủ. Các kết quả của tài liệu hướng dẫn được chấp nhận
trong phạm vi held-out official-validation và public-AB3DMOT-compatible
evaluator.**

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# PHẦN II — BÁO CÁO KẾT QUẢ CHO BẢN THẢO RBA-UPDATE

Phần này báo cáo riêng việc đối chiếu công thức, kết quả các bảng/thí nghiệm,
mức độ hỗ trợ các luận điểm nghiên cứu và phạm vi claim được phép sử dụng trong
`rba_update_manuscript.pdf`.

## 1. Đối chiếu triển khai với công thức bản thảo

Lượt audit cuối đã đối chiếu trực tiếp công thức (1)--(10) trong
`rba_update_manuscript.pdf` với mã nguồn đang tạo kết quả. Không còn phát hiện
sai khác công thức--code trong phạm vi triển khai được bản thảo mô tả.

| Công thức/hạng mục | Nội dung triển khai đã kiểm tra | Kết quả |
|---|---|:---:|
| (1) Detector hai agent | Shared weights; singleton pre-fusion cache; chung `agent1_ego` | PASS |
| (2)--(3) CV Kalman | State `[x,y,vx,vy]`; F, Q và measurement R đúng cấu hình | PASS |
| Association 5 m | Loại cạnh ngoài gate trước Hungarian | PASS |
| Track retirement | Frame detector rỗng vẫn tăng missed và xóa track đúng hạn | PASS |
| (4) Packet delivery | `A=1`, `delivery_u > p_loss`, `delay <= 120 ms` | PASS |
| (5) Innovation/NIS | Dùng receiver prediction/covariance và candidate uncertainty; không dùng GT online | PASS |
| (6)--(7) Utility | Sai số vị trí trước trừ sau hypothetical UAV update; miss penalty 10 m | PASS |
| (8) Threshold | Model fit trên train; quantile 0.7 chọn trên validation | PASS |
| (9) Trigger | Gửi khi `f_theta(phi) >= tau` | PASS |
| (10) Diagnostic Q | `Q = Recall - 0.05 * RMSEp` | PASS |
| Codec | 203 field bits, padding 208 bits; encode/decode round trip | PASS |
| Bootstrap | Paired bootstrap theo sequence, không theo frame | PASS |
| Tracking metrics | AB3DMOT public definitions, 41 recall points và 40 điểm non-zero | PASS có điều kiện |

Điều kiện “PASS có điều kiện” của tracking evaluator nghĩa là công thức metric
AB3DMOT công khai đã được tái lập và kiểm thử, nhưng không thể bảo đảm đồng nhất
tuyệt đối với V2U4Real official-test adapter chưa được tác giả công bố.

## 2. Bảng kết quả tracking và communication chính

| Policy | AMOTA | MOTA | RMSEp | Q | bit/s | Send rate |
|---|---:|---:|---:|---:|---:|---:|
| Receiver-only | 10.141 | 37.002 | 0.884 | 0.449147 | 0.00 | 0.00% |
| All-object | 10.774 | 37.514 | 0.876 | 0.480967 | 2,119.51 | 100.00% |
| Periodic-3 | 10.425 | 37.855 | 0.873 | 0.473586 | 713.79 | 33.68% |
| Random-30 | 10.240 | 37.538 | 0.860 | 0.469499 | 631.40 | 29.79% |
| Uncertainty | 9.984 | 36.686 | 0.922 | 0.477822 | 133.68 | 6.31% |
| Innovation | 9.670 | 36.601 | 0.919 | 0.475532 | 146.29 | 6.90% |
| RBA-Update | 9.980 | 37.392 | 0.907 | 0.476747 | 138.72 | 6.55% |

![Hình 1. Các operating point chất lượng tracking và chi phí truyền thông trên 9 sequence held-out. Trục bitrate dùng symlog để giữ điểm Receiver-only 0 bit/s.](figures/fig1_main_quality_resource_tradeoff.png){width=95%}

## 3. Luận điểm All-coop so với No-coop

Trong cấu hình mặc định, All-object cải thiện đồng thời Q, AMOTA, MOTA, Recall
và RMSE so với Receiver-only:

- Q tăng `+0.031820`;
- AMOTA tăng `+0.633751` điểm;
- MOTA tăng `+0.511384` điểm;
- Recall tăng `+0.031414`;
- RMSE giảm `0.008131 m`;
- All-object có Q cao hơn Receiver-only trên 9/9 sequence held-out.

Precision giảm từ `0.469579` xuống `0.455603`; do đó không được nói All-object
tốt hơn trên mọi metric. Khi delay lớn hơn deadline, mọi packet bị loại và
All-object trở về đúng Receiver-only.

Câu kết luận phù hợp là: **trên 9/9 sequence held-out và khi packet có thể đến
đúng deadline, All-object cooperation cải thiện nhất quán Q so với
Receiver-only.**

## 4. RBA so với All-object và Receiver-only

Theo diagnostic Q, RBA đạt mục tiêu chính:

- RBA cao hơn Receiver-only `+0.027600` theo aggregate Q;
- paired-bootstrap sequence cho RBA trừ Receiver-only có mean `+0.021316`,
  CI95% `[0.007901, 0.037832]`;
- RBA chỉ thấp hơn All-object `0.004220` Q;
- RBA giữ 86.74% phần tăng Q mà All-object đạt được so với Receiver-only;
- RBA dùng 34,320 bits thay vì 524,368 bits, tương đương giảm 93.46%;
- send rate giảm từ 100% xuống 6.55%.

Theo standard tracking metric, kết luận không đồng nhất:

- MOTA của RBA `37.392` cao hơn Receiver-only `37.002` và gần All-object
  `37.514`;
- AMOTA của RBA `9.980` thấp hơn Receiver-only `10.141` và All-object `10.774`.

Vì chưa khóa trước một biên non-inferiority AMOTA, không được tuyên bố RBA cải
thiện hoặc giữ nguyên AMOTA. Kết luận đúng là **RBA đạt Q gần All-object và tốt
hơn Receiver-only với chi phí truyền thông thấp hơn mạnh, nhưng không có bằng
chứng cải thiện AMOTA.**

## 5. Matched-budget operating points

Matched-budget chọn baseline bằng khoảng cách tới bitrate RBA mặc định; test
quality không được dùng để chọn operating point.

| Baseline | bit/s | Q | Delta Q: RBA - baseline | CI95% | Kết luận |
|---|---:|---:|---:|---:|---|
| Uncertainty | 133.68 | 0.477822 | -0.002705 | [-0.007080, 0.000150] | Chưa chứng minh |
| Innovation | 146.29 | 0.475532 | +0.000625 | [-0.000139, 0.001853] | Chưa chứng minh |
| Random | 139.56 | 0.456361 | +0.013532 | [0.005360, 0.022266] | **CI dương** |
| Periodic | 146.29 | 0.455634 | +0.015082 | [0.004720, 0.028376] | **CI dương** |

![Hình 2. Operating curves và so sánh nearest-bitrate. Các dấu sao trong panel (b) là baseline được chọn chỉ theo bitrate; hình thoi là operating point RBA đã khóa.](figures/fig2_matched_budget_operating_curves.png){width=95%}

Kết quả chỉ cho phép khẳng định lợi thế Q--bit có CI dương so với Random và
Periodic. Không được viết rằng RBA đã thắng Uncertainty hoặc Innovation với ý
nghĩa thống kê.

## 6. Ablation study

| Variant | Spearman | AUROC | AMOTA | Q | bit/s |
|---|---:|---:|---:|---:|---:|
| Full feature set | 0.550185 | 0.697985 | 9.980 | 0.476747 | 138.72 |
| Without receiver belief | 0.547987 | 0.696508 | 9.807 | 0.476624 | 220.27 |
| Without innovation/NIS | 0.501884 | 0.657124 | 10.111 | 0.479021 | 148.81 |
| Sender confidence only | 0.186112 | 0.523775 | 10.521 | 0.472225 | 435.51 |
| Without channel features | 0.550185 | 0.697983 | 9.983 | 0.476747 | 137.88 |

Bootstrap dùng hướng `full - ablation`:

| Ablation | Delta Q | CI95% | Diễn giải |
|---|---:|---:|---|
| Without receiver belief | -0.000111 | [-0.002005, 0.001937] | Không có bằng chứng full tốt hơn |
| Without innovation/NIS | -0.003478 | [-0.008090, -0.000303] | Ablation tốt hơn full trên Q |
| Sender confidence only | +0.002592 | [-0.001484, 0.006619] | Chưa có bằng chứng full tốt hơn |
| Without channel features | 0.000000 | [0.000000, 0.000000] | Không có đóng góp Q quan sát được |

![Hình 3. Paired-bootstrap 95% confidence intervals cho matched-bitrate baseline và feature ablation. Khoảng cắt 0 được xem là chưa đủ bằng chứng.](figures/fig4_paired_bootstrap_confidence_intervals.png){width=92%}

Kết quả ablation không chứng minh rằng riêng receiver belief, innovation/NIS
hoặc channel feature là nguyên nhân tạo ra lợi ích. Đặc biệt, bỏ innovation/NIS
cho Q cao hơn full model với CI không cắt 0. Đây là kết quả âm quan trọng và phải
được giữ trong Results/Discussion thay vì chỉ báo cáo các số thuận lợi.

## 7. Codec ablation

| Codec | Payload | AMOTA | Q | bit/s |
|---|---:|---:|---:|---:|
| Quantized fixed-length | 208 bits | 9.980 | 0.476747 | 138.72 |
| Float32 byte-aligned | 448 bits | 10.008 | 0.476740 | 298.79 |

Float32 không cải thiện Q có ý nghĩa: delta `float - quantized = -0.000009`,
CI95% `[-0.000045, 0.000016]`, nhưng bitrate tăng hơn hai lần. Vì vậy packet
208-bit là lựa chọn phù hợp cho kết quả chính. Con số 448 bit chỉ thuộc codec
ablation, không phải payload mặc định.

## 8. Channel sweep

| Delay | Loss | RBA Q | RBA bit/s | Send rate | Delivery rate | AMOTA |
|---:|---:|---:|---:|---:|---:|---:|
| 0 ms | 0.0 | 0.476747 | 138.72 | 6.55% | 100.00% | 9.980 |
| 0 ms | 0.1 | 0.476049 | 147.13 | 6.94% | 88.57% | 9.908 |
| 0 ms | 0.3 | 0.475181 | 163.95 | 7.74% | 73.85% | 9.846 |
| 100 ms | 0.0 | 0.476747 | 138.72 | 6.55% | 100.00% | 9.980 |
| 100 ms | 0.1 | 0.476049 | 147.13 | 6.94% | 88.57% | 9.908 |
| 100 ms | 0.3 | 0.475181 | 163.95 | 7.74% | 73.85% | 9.846 |
| 300/500/1000 ms | 0.0/0.1/0.3 | 0.449147 | 337.14 | 15.91% | 0.00% | Không chấm |

![Hình 4. RBA dưới packet loss và delay. Đường đứt phân tách các mức delay vượt deadline 120 ms.](figures/fig3_channel_robustness.png){width=95%}

Delay 0 và 100 ms cho kết quả giống nhau vì cả hai đều nằm trong deadline và mô
hình không mô phỏng degradation liên tục theo delay. Từ 300 ms trở lên, mọi
packet trễ deadline, delivery bằng 0 và Q trở về Receiver-only. `Not evaluated`
cho AMOTA ở các mức này là chủ ý vì trajectory giống Receiver-only, không phải
thiếu artifact.

Utility hiện là `loss_before - loss_after`, không chứa delivery probability hoặc
communication cost. SNR chỉ là metadata feature và không điều khiển packet
delivery. Do đó chỉ được nói phương pháp **được đánh giá dưới packet loss và
delay**, không được kết luận utility/policy đã được chứng minh channel-aware.

## 9. Đánh giá các luận điểm nghiên cứu

| Luận điểm | Bằng chứng | Kết luận |
|---|---|:---:|
| Quan sát UAV có ích cho receiver | All Q và AMOTA cao hơn No; Q cao hơn trên 9/9 sequence | **Đạt** |
| Utility có khả năng dự đoán | Spearman 0.550; AUROC 0.698 trên validation | **Đạt** |
| RBA giảm mạnh bit và giữ gần All về Q | Giảm 93.46% bit; giữ 86.74% All Q-gain | **Đạt** |
| RBA tốt hơn No về Q | CI95% RBA-No hoàn toàn dương | **Đạt** |
| RBA tốt hơn mọi rule trigger cùng bitrate | Chỉ thắng Random/Periodic; không thắng Uncertainty/Innovation bằng CI | **Chỉ đạt một phần** |
| RBA cải thiện/giữ AMOTA | AMOTA RBA thấp hơn No và All | **Không đạt** |
| Receiver belief tạo lợi ích riêng | Ablation CI cắt 0 | **Chưa chứng minh** |
| Innovation/NIS tạo lợi ích riêng | Without innovation/NIS tốt hơn full trên Q | **Không được hỗ trợ** |
| Channel feature tạo lợi ích riêng | Full và without-channel gần như giống nhau | **Không được hỗ trợ** |
| Policy là channel-aware | Utility không chứa delivery/cost; SNR không drive channel | **Không đạt** |

Như vậy, ý tưởng đã được chứng minh ở mức: **học counterfactual utility để chọn
một phần nhỏ object update có thể tạo operating point Q--bit tốt hơn
Receiver-only và gần All-object.** Kết quả chưa chứng minh rằng toàn bộ lợi ích
đến riêng từ receiver belief, innovation/NIS hay channel feature.

## 10. Các claim được phép và không được phép sử dụng

### 10.1. Claim được phép

1. Trên 9 sequence held-out official-validation, All-object cải thiện nhất quán
   Q so với Receiver-only khi packet có thể đến đúng deadline.
2. RBA-Update gửi 6.55% candidate, giảm 93.46% payload bit so với All-object và
   giữ 86.74% phần cải thiện Q của All-object.
3. RBA-Update tốt hơn Receiver-only về Q với paired-bootstrap CI95% dương.
4. RBA-Update có positive-CI Q advantage so với Random và Periodic tại
   nearest-bitrate operating points.
5. Utility prediction đạt các ngưỡng validation đã khóa về Spearman và AUROC.
6. Hệ thống đã được đánh giá dưới packet loss và deadline violation.

### 10.2. Claim không được phép

1. Không gọi kết quả là V2U4Real official-test benchmark.
2. Không tuyên bố RBA cải thiện hoặc giữ nguyên AMOTA.
3. Không tuyên bố RBA đã thắng Uncertainty và Innovation bằng CI dương.
4. Không tuyên bố ablation đã xác nhận riêng receiver belief hoặc innovation/NIS
   là nguyên nhân tạo ra cải thiện.
5. Không tuyên bố policy đã được chứng minh channel-aware.
6. Không sử dụng số liệu hoặc hình từ `work/remapped_full` và
   `work/reviewed_full`.

## 11. Tính toàn vẹn và khả năng tái lập

| Artifact | SHA-256 |
|---|---|
| Config | `257ec3b1a5a92d1da81eb4017b064ba90044cc3f0a213586081c3b150bbfea5d` |
| Observations | `cdd5909d170a00cdb0fdd8999c3b31d2d73d1370a1d6643d6716cf9216658c77` |
| Ground truth | `37c8ab0ac85290c69fab373b768e13037b003b0b124df76b6ee0e33a7aaefa7f` |
| Candidates | `e96f4fbf891d12a7b03bf28dfc36d901097efa439c9dac567ef7d4815368dee7` |
| Utility model | `6c007a8f04d3f69ea3162e3e8510dd562ca9a0420e52569911623d97caa8e905` |
| Run signature | `02e5b90757cf6b8fd1f052aa4358d4f66baba82c317ac7fa2e0603f665450cd3` |

Các bảng manuscript có 7 policy chính, 5 ablation variants, 105 dòng channel
aggregate, 945 dòng channel-sequence, 51 matched-budget operating points và
không có khóa trùng. Toàn bộ 14 unit/protocol tests đạt.

Các file tra cứu chính:

- `work/reviewed_final/FINAL_AUDIT.md`;
- `work/reviewed_final/CP4_CP7/CP7_gates.json`;
- `work/reviewed_final/CP7_tracking/CP7_tracking_metrics.csv`;
- `work/reviewed_final/manuscript/MANUSCRIPT_RESULTS.md`;
- `work/reviewed_final/manuscript/MANUSCRIPT_EXPERIMENTS.json`;
- `paper_assets/figures/FIGURE_MANIFEST.json`.

## 12. Kết luận Phần II và kết luận chung

**Đối với `huong_dan_toi_uu_tai_nguyen.pdf`: các gate G0--G5, pipeline artifact,
tracking metrics, accounting bit và kiểm tra protocol đã đạt yêu cầu.**

**Đối với `rba_update_manuscript.pdf`: kết quả đủ để hoàn thiện phần Results,
Discussion, Limitations và Conclusion nếu paper giới hạn claim đúng theo báo cáo
này. Ý tưởng selective semantic object transmission đạt trade-off Q--bit đã
được hỗ trợ; claim mạnh về AMOTA improvement, receiver-belief causality và
channel-aware utility chưa được hỗ trợ.**

Vì vậy, báo cáo kết luận bộ kết quả **được chấp nhận để hoàn thiện paper trong
phạm vi claim đã khóa**, nhưng không được gửi nguyên trạng một bản thảo còn chứa
các claim rộng hơn bằng chứng thực nghiệm.
