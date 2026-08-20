---
title: "BÁO CÁO KẾT QUẢ CHẠY THẬT LẦN 1"
subtitle: "Task-Utility-Guided Semantic Object Updates trên V2U4Real — đối chiếu với bản thảo và hướng dẫn chạy"
date: "21/08/2026"
lang: vi
---

# 1. Mục đích và phạm vi báo cáo

Báo cáo này tổng hợp **lượt chạy thật hợp lệ đầu tiên** của nhánh Task-Utility, lưu tại:

`work/real_run/task_utility_v2_reviewed_cp3/`

Hai tài liệu được dùng làm chuẩn đối chiếu là:

1. `guide/main.pdf` — bản thảo *Task-Utility-Guided Semantic Object Updates for Bandwidth-Constrained Vehicle–UAV Cooperative Tracking*.
2. `guide/huong_dan_chay_Task_Utility_V2U.pdf` — hướng dẫn kỹ thuật phiên bản 1.1 ngày 19/08/2026.

Mục tiêu của báo cáo không phải chứng minh phương pháp đề xuất thành công bằng mọi giá, mà xác định:

- lượt chạy có dùng đúng dữ liệu, split, hệ tọa độ, tracker, codec, scheduler và evaluator đã khóa hay không;
- các artifact CP1–CP8 có đầy đủ và truy vết được hay không;
- các kết quả RQ1–RQ4 thực tế trả lời thế nào;
- gate nào PASS/FAIL và kết luận nào được phép viết theo đúng hai tài liệu.

> **Kết luận điều hành:** lượt chạy **PASS về tính đúng protocol và tính toàn vẹn artifact**. Tuy nhiên, phương pháp TU-Update **không đạt claim khoa học trung tâm**, vì G3, G5 và G6 thất bại. Kết quả phải được diễn giải là một characterization/kết quả âm, không được viết rằng TU-Update là scheduler vượt trội.

# 2. Danh tính lượt chạy và tính toàn vẹn đầu vào

## 2.1. Cache CP3 được sử dụng

Hai tài liệu yêu cầu bắt đầu từ CP3 canonical đã audit, không chạy lại PointPillar nếu cache cũ hợp lệ. Lượt chạy này dùng đúng:

- `../rba_v2u_resource_v2/work/reviewed_final/CP3_protocol/observations.parquet`
- `../rba_v2u_resource_v2/work/reviewed_final/CP3_protocol/ground_truth.parquet`

| Thành phần | Giá trị đã khóa | Kết quả kiểm tra |
|---|---:|:---:|
| Observation | 40.173 dòng | PASS |
| Ground truth | 169.802 dòng | PASS |
| Observation thuộc held-out test | 7.029 dòng | PASS |
| Observation agent 1 | 23.458 dòng | PASS |
| Observation agent 2 | 16.715 dòng | PASS |
| Split | 17 train / 8 validation / 9 held-out | PASS |
| Sequence overlap | 0 | PASS |
| Observation SHA-256 | `cdd5909d170a00cdb0fdd8999c3b31d2d73d1370a1d6643d6716cf9216658c77` | PASS |
| Ground-truth SHA-256 | `37c8ab0ac85290c69fab373b768e13037b003b0b124df76b6ee0e33a7aaefa7f` | PASS |

Cache PointPillar tạo mới có 40.182 observation đã bị khóa đầu vào từ chối trước khi tạo output. Vì vậy các số liệu trong báo cáo này **không lấy từ cache mới sai khác**, mà lấy từ đúng CP3 40.173 dòng được bản thảo mô tả.

## 2.2. Hệ tọa độ UAV

Bản thảo và hướng dẫn yêu cầu per-agent pre-fusion detections nằm trong hệ receiver/agent 1. Audit của pipeline tiền nhiệm xác nhận official exporter đã xuất prediction trong `agent1_ego`. Converter chỉ thực hiện phép biến đổi khi metadata là `agent2` hoặc `agent2_local`; do đó lượt chạy này không áp dụng một phép biến đổi UAV → agent 1 lần thứ hai.

## 2.3. Chữ ký và khả năng resume

| Kiểm tra | Giá trị/kết quả |
|---|---|
| Source signature | `74cb17d63266a1afc482d93d1322ecf614ca856ed911e667d93bffbf7650c648` |
| Run signature | `fbdb4ea0f4011187f90b6a8e9fbb57d1a1bb8c0493df25df73f442b310c6d498` |
| CP1, CP2–CP7 và `RUN_COMPLETE.json` dùng cùng chuỗi chữ ký | PASS |
| Checkpoint policy/scenario được audit | 286; không có checkpoint sai |
| File `.tmp` còn lại | 0 |
| Resume cuối | 13 giây; SHA-256 của các output chính giữ nguyên |

# 3. Ma trận đối chiếu với hai tài liệu

| Yêu cầu trong bản thảo/hướng dẫn | Cách triển khai trong lượt chạy | Minh chứng | Trạng thái |
|---|---|---|:---:|
| Tái sử dụng PointPillar cache đã audit | Dùng `reviewed_final/CP3_protocol`, không chạy lại detector | CP1 input hash | PASS |
| Prediction của hai agent trong hệ agent 1 | Dùng cache `agent1_ego`, không transform lần hai | Predecessor `FINAL_AUDIT.md`, converter metadata | PASS |
| Split sequence-disjoint 17/8/9 | Manifest có 34 sequence và không overlap | `CP1_split_manifest.csv` | PASS |
| Ground truth chỉ dùng offline | Online feature set không chứa GT/object identity thật | Unit test leakage; model report | PASS |
| Packet cố định 208 bit | Codec tạo 26 byte/object | CP1, codec test, CP5 summaries | PASS |
| λ_FN = λ_FP = λ_loc = 1 | Giữ nguyên config | CP3 weight table | PASS |
| λ_ID chỉ chọn trên validation | Sweep 5 giá trị, khóa λ_ID = 0 | `CP3_locked_weights.json` | PASS |
| Top-K predicted utility dương | Token bucket, packet bằng nhau, bỏ utility không dương | Replay decisions | PASS |
| Reference budget 140 bit/s | Không thay sau khi mở held-out | CP3/CP5/CP8 | PASS |
| Reporting budgets 100/300/900 bit/s | Có đủ ba điểm | `Table_RQ3_selected_operating_points.csv` | PASS |
| Rate sweep đăng ký trước | 14 mức từ 80 đến 2.200 bit/s | Config và 128 cấu hình CP5/CP6 | PASS |
| Đủ receiver/all-object và 9 rank policies | 11 policy/extreme, 128 cấu hình | CP5/CP6 | PASS |
| KLD/ECD cùng common receiver frame | Dùng cùng receiver Gaussian state/uncertainty proxy | Code, test KLD/ECD | PASS |
| AB3DMOT-compatible metrics | AMOTA, AMOTP, sAMOTA, MOTA, MOTP, MT, ML, IDS, FRAG | CP6 tracking tables | PASS |
| 2.000 paired bootstrap theo sequence | CP6 và CP7 đều ghi `bootstrap_samples = 2000` | Bootstrap CSV | PASS |
| Deadline 120 ms | 0/100 ms đúng hạn; 300/500/1000 ms trễ | CP7 | PASS |
| Channel sweep 5×3, scheduler không đổi | 15 scenario, 30 bootstrap AMOTA/MOTA | CP7/G7 | PASS |
| Có CP1–CP8 và completion marker | Đủ artifact và `complete: true` | `RUN_COMPLETE.json` | PASS |
| Nếu G6 fail thì hạ claim | G6 được ghi FAIL, không đổi rate/weight theo test | CP8 gates, báo cáo này | PASS |

Như vậy, **không phát hiện sai lệch đã biết nào ở các thành phần protocol bắt buộc**. Hai hạn chế đầu ra được giữ công khai: không có identity-risk-correction candidate đủ điều kiện và frontier-AUC chỉ có 7/9 sequence có common achieved-bitrate support.

# 4. Diễn biến CP1–CP8

| Checkpoint | Nội dung | Quy mô đầu ra | Kết quả |
|---|---|---:|:---:|
| CP1 | Audit input, split, packet, signature | 34 sequence | PASS |
| CP2 | Tạo counterfactual candidate components | 14.194 candidate | PASS |
| CP3 | Sweep và khóa λ_ID trên validation | 5 cấu hình λ_ID | PASS |
| CP4 | Huấn luyện TU và legacy predictors | 7 value functions, 10 calibration bins | Hoàn tất; G3 FAIL |
| CP5 | Budget replay | 128 policy–rate configurations | PASS |
| CP6 | Tracking, alignment và bootstrap | 128 aggregate; 1.152 sequence rows | Hoàn tất; G5/G6 FAIL |
| CP7 | Loss/deadline robustness | 15 aggregate; 135 sequence; 30 bootstrap | PASS |
| CP8 | Paper tables và gates | 14 CSV | PASS |
| Figures | Hình cho RQ1–RQ4 | 6 PDF + 6 PNG | PASS |

Unittest đạt 24/24 và pytest đạt 24/24. Synthetic fixture CP1–CP8, full channel grid, resume và figure generation đều PASS.

# 5. CP3 — lựa chọn λ_ID trên validation

Loss task được triển khai đúng dạng yêu cầu:

`L_task = (FN + FP + λ_ID × IDS + Σ(1 − IoU3D)) / max(1, N_GT)`

| λ_ID | Validation Spearman | Validation AUROC | Validation AMOTA | Validation MOTA | Bitrate (bit/s) |
|---:|---:|---:|---:|---:|---:|
| **0,00** | 0,094898 | 0,512723 | **14,269164** | **40,190559** | 98,304576 |
| 0,25 | 0,094880 | 0,512709 | 14,269164 | 40,190559 | 98,304576 |
| 0,50 | 0,094819 | 0,512680 | 14,269164 | 40,190559 | 98,304576 |
| 1,00 | 0,095070 | 0,512732 | 14,262668 | 40,173235 | 98,304576 |
| 2,00 | 0,094696 | 0,512460 | 13,767432 | 39,939368 | 97,524381 |

λ_ID = 0 được khóa vì đạt validation AMOTA cao nhất; khi đồng hạng với 0,25 và 0,50, quy tắc phá hòa chọn giá trị nhỏ nhất. IDS vẫn được evaluator AMOTA/MOTA tính bình thường; λ_ID = 0 chỉ có nghĩa nhãn utility không cộng thêm hình phạt IDS trực tiếp.

# 6. RQ1 — Utility validity

## 6.1. Spearman và AUROC trên validation

| Value function | Spearman với task utility | AUROC beneficial | Số candidate |
|---|---:|---:|---:|
| TU predictor | **0,094853** | **0,512703** | 4.561 |
| Legacy-position predictor | 0,074008 | 0,477042 | 4.561 |
| Uncertainty | 0,127184 | 0,493620 | 4.561 |
| Innovation | 0,040477 | 0,480294 | 4.561 |
| Sender confidence | −0,038581 | 0,545779 | 4.561 |
| KLD | −0,118629 | 0,472292 | 4.561 |
| ECD | −0,170971 | 0,476850 | 4.561 |

Ngưỡng G3 trong config là Spearman ≥ 0,20 và AUROC ≥ 0,62. TU predictor chỉ đạt 0,094853 và 0,512703, do đó **G3 FAIL**. AUROC gần 0,5 cho thấy khả năng phân biệt beneficial update yếu; đây không phải chỉ là thiếu significance ở downstream mà là vấn đề ngay tại utility predictor.

Calibration 10 bin cũng không cho thấy predicted score tăng đơn điệu với observed utility. Ví dụ bin dự đoán cao nhất có mean prediction 0,011055 nhưng mean observed utility chỉ 0,007369 và beneficial fraction 0,357456.

![Validation utility validity.](figures/fig_utility_validity.png)

## 6.2. Counterfactual event coverage

| Loại sự kiện | Candidate đủ điều kiện | Có ví dụ đại diện |
|---|---:|:---:|
| Track recovery | 55 | Có |
| Occlusion exit | 40 | Có |
| Identity-risk correction | 0 | Không |
| Localization correction | 1.095 | Có |
| Harmful update | 1.174 | Có |
| Redundant update | 224 | Có |

Yêu cầu ví dụ sequence trong bản thảo được đáp ứng cho 5/6 nhóm. Không có candidate identity-risk-correction đủ điều kiện trong held-out; báo cáo không tạo ví dụ giả.

## 6.3. Trả lời RQ1

RQ1 được **trả lời đầy đủ về artifact nhưng kết quả khoa học là âm/partial fail**. TU target có thể được tính và báo cáo, nhưng predictor chưa đạt khả năng dự đoán theo gate; task utility chưa chứng minh alignment tốt hơn rõ rệt với downstream tracking.

# 7. RQ2 — Matched-budget tracking–bandwidth frontier

## 7.1. Điểm chính 140 bit/s

| Policy | Bitrate đạt được | AMOTA | MOTA | IDS | FRAG | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| receiver-only | 0,000 | 10,140631 | 37,002313 | 0 | 20 | 93 | 5.081 |
| all-object | 2.119,515 | 10,774382 | 37,513698 | 1 | 27 | 279 | 4.852 |
| TU-Update | **86,597** | **10,145805** | **37,087544** | 0 | 20 | 75 | 5.092 |
| uncertainty | 123,589 | 10,199988 | 36,941434 | 1 | 21 | 56 | 5.122 |
| innovation | 123,589 | 10,251735 | 37,002313 | 1 | 27 | 247 | 4.926 |
| KLD | 123,589 | 10,140631 | 37,075368 | 1 | 24 | 247 | 4.920 |
| ECD | 123,589 | 10,122063 | 37,111896 | 1 | 23 | 63 | 5.101 |
| legacy-position | 123,589 | 10,247474 | 37,172775 | 1 | 28 | 249 | 4.910 |
| confidence | 123,589 | 10,156459 | 37,233654 | 0 | 23 | 228 | 4.927 |
| random | 123,589 | 10,146110 | 37,136247 | 1 | 28 | 253 | 4.909 |
| periodic | 123,589 | 10,156459 | 37,233654 | 0 | 23 | 228 | 4.927 |

140 bit/s là budget trần. TU-Update chỉ dùng 86,597 bit/s vì quy tắc trong tài liệu chỉ truyền predicted utility dương; việc không dùng hết token không phải lỗi codec nhưng cho thấy predictor đã loại nhiều candidate.

So với receiver-only, TU-Update tại 140 bit/s giảm FP từ 93 xuống 75 nhưng tăng FN từ 5.081 lên 5.092; IDS và FRAG không cải thiện. AMOTA chỉ tăng 0,005174 điểm. Trong khi đó all-object xác nhận cooperation headroom bằng AMOTA 10,774382 > 10,140631, nên G4 PASS.

## 7.2. Paired CI tại 140 bit/s

Đây là `TU-Update − baseline`, bootstrap 2.000 lần trên đủ 9 held-out sequence:

| Baseline bắt buộc | Mean ΔAMOTA | CI 95% thấp | CI 95% cao | Kết luận |
|---|---:|---:|---:|---|
| uncertainty | −0,026343 | −0,393382 | 0,368869 | Không dương |
| innovation | −0,041144 | −0,393382 | 0,336653 | Không dương |
| KLD | −0,015523 | −0,379407 | 0,382269 | Không dương |
| ECD | 0,113474 | −0,110690 | 0,438941 | Không dương |

Cả bốn CI đều chứa 0; **G5 FAIL**.

## 7.3. Frontier-AUC bootstrap

| Baseline bắt buộc | Mean Δ normalized AMOTA frontier | CI 95% thấp | CI 95% cao |
|---|---:|---:|---:|
| uncertainty | −0,462510 | −1,150947 | 0,001645 |
| innovation | −0,350383 | −0,944746 | 0,025697 |
| KLD | −0,166867 | −0,511026 | 0,028938 |
| ECD | −0,143191 | −0,494018 | 0,050825 |

Không baseline bắt buộc nào có CI thấp > 0; **G6 FAIL**. Frontier statistic sử dụng 7/9 sequence có common achieved-bitrate support; hai sequence còn lại không có đoạn bitrate đạt được chung do positive-only TU scheduling. Per-rate bootstrap ở mục trên vẫn dùng đủ 9/9 sequence.

![Full AMOTA/MOTA frontier.](figures/fig_task_utility_tracking_frontier.png)

## 7.4. Trả lời RQ2

TU-Update **không tạo frontier vượt trội** so với uncertainty, innovation, KLD hoặc ECD. Theo đúng bản thảo và hướng dẫn, kết luận phải chuyển từ “superior scheduler” sang “empirical task-utility characterization”. Không được đổi rate, λ hoặc operating point dựa trên held-out để cứu G6.

# 8. RQ3 — Standard 3-D tracking metrics

Các điểm low/medium/high đã khóa của TU-Update:

| Target rate | Bitrate đạt được | AMOTA | MOTA | AMOTP | sAMOTA | MOTP | MT | ML | IDS | FRAG |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 63,897 | 10,038354 | 37,051017 | 31,449637 | 43,238719 | 66,528071 | 7,317073 | 88,292683 | 0 | 21 |
| 300 | 168,989 | 10,241386 | 37,075368 | 31,613420 | 43,220888 | 66,941932 | 6,829268 | 88,292683 | 0 | 19 |
| 900 | 432,983 | 10,334835 | 37,099720 | 31,875009 | 43,131365 | 67,461546 | 6,829268 | 88,292683 | 0 | 19 |

AMOTA của TU-Update tăng theo ba reporting budgets nhưng vẫn thấp hơn all-object 10,774382. Tại điểm chính 140 bit/s, các paired CI AMOTA/MOTA với baseline đều chứa 0. Vì vậy RQ3 có đủ standard metrics và decomposition, nhưng câu hỏi “utility optimization có cải thiện tracking hay không” nhận câu trả lời **chưa được chứng minh/không đạt giả thuyết tích cực**.

# 9. RQ4 — Packet-loss/deadline robustness

| Delay (ms) | p_loss | Delivery rate | AMOTA | MOTA | Diễn giải |
|---:|---:|---:|---:|---:|---|
| 0 | 0,0 | 1,000000 | 10,145805 | 37,087544 | Trong deadline |
| 0 | 0,1 | 0,838095 | 10,162243 | 37,111896 | Trong deadline |
| 0 | 0,3 | 0,679245 | 10,206685 | 37,355412 | Trong deadline |
| 100 | 0,0 | 1,000000 | 10,145805 | 37,087544 | Trong deadline |
| 100 | 0,1 | 0,838095 | 10,162243 | 37,111896 | Trong deadline |
| 100 | 0,3 | 0,679245 | 10,206685 | 37,355412 | Trong deadline |
| 300/500/1000 | mọi p_loss | 0,000000 | 10,140631 | 37,002313 | Quá 120 ms; trở về receiver-only |

0 ms và 100 ms cho cùng kết quả vì đều dưới deadline 120 ms. Từ 300 ms trở lên, không packet nào tới đúng hạn và tracking đúng bằng receiver-only. Việc AMOTA tăng nhẹ khi p_loss tăng ở 0/100 ms không được hiểu là loss có lợi nói chung; nó cho thấy một số update được scheduler chọn có thể gây hại, phù hợp với G3/G5/G6 thất bại.

![Channel robustness.](figures/fig_channel_robustness.png)

RQ4 **PASS về độ đầy đủ robustness test**. Tuy nhiên, đúng như tài liệu yêu cầu, kết quả chỉ chứng minh phản ứng của update set trước loss/deadline; scheduler không dùng channel feature nên không được gọi là channel-adaptive.

# 10. Tổng hợp gates

| Gate | Trạng thái | Bằng chứng và hành động theo hướng dẫn |
|---|:---:|---|
| G0 — không sequence leakage | PASS | Split 17/8/9, không overlap |
| G1 — packet đúng 208 bit | PASS | Codec và CP1 audit |
| G2 — khóa trọng số chỉ trên validation | PASS | λ_ID = 0; `selection_split = val` |
| G3 — utility dự đoán được | **FAIL** | Spearman 0,094853; AUROC 0,512703. Kiểm tra target/feature; không tự động tăng model complexity |
| G4 — all-object cải thiện receiver-only AMOTA | PASS | 10,774382 > 10,140631 |
| G5 — CI dương tại 140 bit/s | **FAIL** | CI với uncertainty/innovation/KLD/ECD đều không dương; bằng chứng phụ không đạt |
| G6 — frontier CI dương | **FAIL** | Cả bốn competitor bắt buộc đều false; hạ claim sang characterization |
| G7 — channel results generated | PASS | 15 scenario và 30 bootstrap; không claim channel-adaptive |

Chỉ G0–G2 fail mới làm lượt chạy vô hiệu và bắt buộc dừng. Trong lượt này G0–G2 đều PASS, nên kết quả là hợp lệ để báo cáo. G3/G5/G6 fail không biến số liệu thành sai; chúng làm **giả thuyết/phương pháp đề xuất không đạt claim**.

# 11. Đánh giá RQ1–RQ4

| RQ | Độ đầy đủ artifact | Kết quả khoa học |
|---|:---:|---|
| RQ1 — Utility validity | PASS | FAIL/PARTIAL: predictor yếu; thiếu identity-risk case |
| RQ2 — Resource efficiency/frontier | PASS | FAIL: G5/G6 không đạt |
| RQ3 — Standard tracking consequence | PASS | FAIL về giả thuyết cải thiện |
| RQ4 — Robustness boundary | PASS | PASS trong phạm vi stress test, không channel adaptation |

Do đó không thể nói “pass hết RQ”. Cách diễn đạt chính xác là: **đã trả lời đầy đủ RQ1–RQ4 bằng kết quả thật; chỉ RQ4 đạt phạm vi yêu cầu, còn claim tích cực của RQ1–RQ3 không được dữ liệu ủng hộ**.

# 12. Phân tích tổng hợp kết quả

## 12.1. Pipeline có cooperation headroom nhưng selector chưa khai thác được

All-object tăng AMOTA từ 10,140631 lên 10,774382, tương đương +0,633751 điểm, đồng thời giảm FN 229 trường hợp. Điều này chứng minh UAV branch có thông tin bổ sung và G4 PASS; thất bại của TU-Update không thể giải thích đơn giản là “UAV không có giá trị”. Vấn đề nằm ở việc nhận biết đúng candidate nào cần truyền dưới budget thấp.

Tại 140 bit/s, TU-Update chỉ đạt AMOTA 10,145805, tức chỉ cao hơn receiver-only khoảng 0,005174 điểm và giữ chưa tới 1% khoảng tăng AMOTA receiver-only → all-object. Vì vậy kết quả chính không phải thiếu cooperation headroom, mà là utility predictor/scheduler chưa thu hồi được headroom đó.

## 12.2. G3 là mắt xích giải thích trực tiếp G5 và G6

TU predictor có Spearman 0,094853 và AUROC 0,512703. Khi score gần mức phân biệt ngẫu nhiên đối với beneficial update, thứ tự top-K khó ổn định. Hệ quả quan sát được là:

- TU-Update loại nhiều candidate đến mức chỉ dùng 86,597 bit/s trên budget 140 bit/s;
- 1.174 candidate counterfactual được xác định là harmful, cho thấy chỉ “có update” không đồng nghĩa có lợi;
- TU-Update không tạo CI dương tại điểm chính và cũng không tạo frontier CI dương.

Do đó chuỗi G3 FAIL → G5/G6 FAIL là nhất quán về cơ chế, không phải ba lỗi độc lập ngẫu nhiên.

## 12.3. λ_ID = 0 phản ánh dữ liệu validation, không phải lỗi evaluator

λ_ID = 0 thắng theo validation AMOTA và quy tắc phá hòa. Đồng thời held-out không có identity-risk-correction candidate đủ điều kiện, còn aggregate IDS rất thấp (0–1 ở nhiều operating point). Tín hiệu identity trong tập này quá thưa để tạo ảnh hưởng lớn lên utility target. Tuy nhiên evaluator vẫn tính IDS; vì vậy không được diễn giải λ_ID = 0 là code bỏ qua identity switch.

## 12.4. Phân rã tại 140 bit/s cho thấy trade-off không thuận lợi

So với receiver-only, TU-Update giảm FP 18 trường hợp nhưng tăng FN 11 trường hợp; IDS và FRAG giữ nguyên. MOTA tăng nhẹ 0,085231 điểm nhưng AMOTA gần như không đổi. Điều này cho thấy một cải thiện tại một confidence/association regime không chuyển thành cải thiện ổn định trên 41 recall points của AMOTA.

Innovation và legacy-position có AMOTA point estimate cao hơn TU tại 140 bit/s, trong khi uncertainty có MOTA thấp hơn nhưng AMOTA cao hơn. Sự không thống nhất giữa metric/component nhấn mạnh lý do bản thảo yêu cầu standard tracking metrics và paired CI thay vì chỉ dùng diagnostic Q hoặc một point estimate.

## 12.5. Robustness bộc lộ update gây hại

Ở delay 0/100 ms, p_loss tăng từ 0 lên 0,3 làm delivery rate giảm từ 1,0 xuống 0,679245 nhưng AMOTA lại tăng từ 10,145805 lên 10,206685. Đây không phải bằng chứng packet loss có lợi. Cách giải thích phù hợp với counterfactual coverage là một phần update được chọn gây hại; loss ngẫu nhiên vô tình chặn một số update đó. Hiện tượng này củng cố kết luận utility score chưa alignment, đồng thời cho thấy tại sao RQ4 chỉ được diễn giải như stress test.

## 12.6. Độ mạnh thống kê và biên claim

Paired bootstrap tại từng rate dùng đủ 9 sequence nhưng mọi CI chính đều chứa 0. Tăng số bootstrap trên cùng 9 sequence không tạo thêm statistical power; cần hiệu ứng lớn hơn hoặc thêm test sequence độc lập. Frontier-AUC chỉ có 7 sequence phân tích được, làm độ bất định lớn hơn và phải được nêu kèm kết quả.

Tổng hợp lại, kết quả âm là nhất quán trên ba tầng: predictor validity, operating point 140 bit/s và toàn frontier. Vì vậy hạ claim không chỉ là tuân thủ hình thức gate mà còn phù hợp với toàn bộ bằng chứng định lượng.

# 13. Artifact bàn giao

## 13.1. Bảng cho paper

Thư mục `CP8_paper_csv/` có 14 CSV, gồm:

- utility validity, calibration, aggregation alignment và tracking-outcome alignment;
- counterfactual examples và event coverage;
- primary budget và frontier bootstrap;
- toàn bộ tracking metrics và các điểm 100/300/900;
- channel robustness;
- paired bootstrap CI và λ_ID sensitivity;
- gate summary.

Các bảng copy qua pandas khớp nguồn checkpoint về số học ở tolerance `1e-14`.

## 13.2. Hình

Đã tạo đủ 6 hình ở cả PDF và PNG:

1. `fig_task_utility_tracking_frontier` — AMOTA và MOTA.
2. `fig_utility_validity`.
3. `fig_utility_calibration`.
4. `fig_primary_paired_ci`.
5. `fig_frontier_paired_ci`.
6. `fig_channel_robustness`.

## 13.3. Completion marker

`RUN_COMPLETE.json` ghi `complete: true`, packet 208 bit, λ_ID = 0, primary rate 140 bit/s và cùng run/source signature với CP1.

# 14. Hạn chế và biên kết luận

1. Held-out là 9 official-validation sequences vì official-test annotations/evaluator interface không có; đây không phải leaderboard official-test.
2. Detector và uncertainty proxy được tái sử dụng; phương pháp không thể phục hồi ngữ cảnh mà cả hai single-agent detector đều bỏ sót.
3. Receiver dùng constant-velocity Kalman tracker và geometric association; utility được định nghĩa tương đối với tracker này.
4. Không có identity-risk-correction candidate đủ điều kiện trong held-out.
5. Frontier-AUC CI chỉ có 7/9 sequence có common achieved-bitrate support; phải báo `n_sequences = 7` khi trích bảng này.
6. Channel replay không mô phỏng PHY/MAC, HARQ, interference hoặc adaptive rate.
7. Lượt chạy này đã mở held-out. Mọi cải tiến tiếp theo phải phát triển trên train/validation và cần test chưa từng mở nếu muốn claim xác nhận mới.

# 15. Kết luận cuối

Lượt chạy thật lần 1 được công nhận ở đây **bám sát hai tài liệu về dữ liệu, hệ tọa độ, split, codec, loss, validation-only locking, scheduler, baseline, metric, bootstrap, channel grid, checkpoint và cách diễn giải gates**. Các cực receiver-only/all-object tái hiện chính xác số liệu predecessor ở độ chính xác đầy đủ, tạo kiểm tra end-to-end mạnh cho cache, tracker và evaluator.

Kết quả không chứng minh TU-Update vượt trội:

- G3 FAIL: utility predictor chưa dự đoán tốt task utility.
- G5 FAIL: tại 140 bit/s không có CI dương với bốn competitor bắt buộc.
- G6 FAIL: normalized AMOTA frontier không vượt các competitor bắt buộc.

Theo đúng câu chữ trong `main.pdf` và file hướng dẫn, kết luận được phép là:

> Task-consequence supervision cung cấp một phép characterization minh bạch về giá trị update, nhưng lượt chạy này **không thiết lập một communication policy tốt hơn** uncertainty, innovation, KLD hoặc ECD. Không thay đổi rate/trọng số theo held-out; nếu tiếp tục nghiên cứu phải tạo protocol mới.

Đây là kết quả thật, đầy đủ và có thể tái lập. Việc các gate khoa học thất bại được giữ nguyên là một phần của tính chính xác của báo cáo.
