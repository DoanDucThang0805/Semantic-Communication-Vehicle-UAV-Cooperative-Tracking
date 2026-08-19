# RBA-Update — đối chiếu PASS/FAIL cuối cùng

Ngày đối chiếu: 18/08/2026.

Nguồn kết quả hợp lệ duy nhất:
`rba_v2u_resource_v2/work/reviewed_final`.

Các thư mục `work/remapped_full` và `work/reviewed_full` đã bị thay thế vì cache
UAV vốn ở `agent1_ego` nhưng converter cũ còn biến đổi thêm lần nữa. Không sử
dụng số liệu trong hai thư mục đó để viết bài.

Giao thức hiện có là official-train -> train/validation và toàn bộ official-val
-> held-out test. Đây không phải kết quả trên official-test benchmark, vì bản dữ
liệu hiện có không cung cấp annotation/adapter official-test cần thiết.

## 1. Các gate G0-G5

Quy tắc khóa: không thay đổi ngưỡng sau khi xem test; bootstrap dùng sequence
làm đơn vị thống kê.

| Gate | Điều kiện khóa | Kết quả đúng | Trạng thái |
|---|---|---:|:---:|
| G0 | Không dùng GT ID/state/oracle utility trong feature, association hoặc payload online | Không phát hiện leakage; 14/14 test đạt | **PASS** |
| G1 | `Q_All > Q_No` | `0.480967 - 0.449147 = +0.031820` | **PASS** |
| G2 | `Bits_RBA < Bits_All` | `34,320 < 524,368`; giảm `93.455%` | **PASS** |
| G3 | `Q_RBA - Q_No >= -0.02` | `+0.027600 >= -0.02` | **PASS** |
| G4 | Validation `Spearman >= 0.20`, `AUROC >= 0.62` | `0.550185`, `0.697985` | **PASS** |
| G5 | CI95% sequence cho `Q_RBA-Q_No` dương và RBA ít bit hơn All | `+0.021316`, CI `[0.007901, 0.037832]`, 9 sequence, 2.000 bootstrap | **PASS** |

**Kết luận gate: G0-G5 PASS toàn bộ.**

## 2. Bảng kết quả chính

`Q = Recall - 0.05 * RMSE_p`.

| Policy | AMOTA | MOTA | RMSEp | Q | bit/s | Send% |
|---|---:|---:|---:|---:|---:|---:|
| Receiver-only | 10.141 | 37.002 | 0.884 | 0.449147 | 0.00 | 0.00% |
| All-object | 10.774 | 37.514 | 0.876 | 0.480967 | 2,119.51 | 100.00% |
| Periodic-3 | 10.425 | 37.855 | 0.873 | 0.473586 | 713.79 | 33.68% |
| Random-30 | 10.240 | 37.538 | 0.860 | 0.469499 | 631.40 | 29.79% |
| Uncertainty | 9.984 | 36.686 | 0.922 | 0.477822 | 133.68 | 6.31% |
| Innovation | 9.670 | 36.601 | 0.919 | 0.475532 | 146.29 | 6.90% |
| RBA-Update | 9.980 | 37.392 | 0.907 | 0.476747 | 138.72 | 6.55% |

RBA giữ `86.74%` phần cải thiện Q của All-object so với Receiver-only trong khi
giảm `93.46%` payload bit. Tuy nhiên AMOTA của RBA thấp hơn Receiver-only
`0.160` điểm và thấp hơn All-object `0.794` điểm. Vì chưa có biên
non-inferiority AMOTA được khóa trước test, không được tuyên bố RBA giữ nguyên
AMOTA hoặc cải thiện AMOTA.

## 3. So sánh matched-bitrate

Bootstrap dùng hướng `RBA - baseline`.

| Baseline | Delta Q | CI95% | Kết luận |
|---|---:|---:|:---:|
| Uncertainty | -0.002705 | [-0.007080, 0.000150] | Chưa chứng minh |
| Innovation | +0.000625 | [-0.000139, 0.001853] | Chưa chứng minh |
| Random | +0.013532 | [0.005360, 0.022266] | **PASS** |
| Periodic | +0.015082 | [0.004720, 0.028376] | **PASS** |

Chỉ được khẳng định lợi thế Q-bit có CI dương so với Random và Periodic. Không
được khẳng định đã thắng Uncertainty hoặc Innovation.

## 4. Ablation và phạm vi claim

Bootstrap dùng hướng `full - ablation`.

| Ablation | Delta Q | CI95% | Kết luận |
|---|---:|---:|---|
| Without receiver belief | -0.000111 | [-0.002005, 0.001937] | Không có bằng chứng full tốt hơn |
| Without innovation/NIS | -0.003478 | [-0.008090, -0.000303] | Ablation tốt hơn full trên Q |
| Sender confidence only | +0.002592 | [-0.001484, 0.006619] | Chưa có bằng chứng full tốt hơn |
| Without channel features | 0.000000 | [0.000000, 0.000000] | Không có đóng góp Q quan sát được |

Do đó kết quả chưa chứng minh riêng từng nhóm receiver-belief, innovation/NIS
hoặc channel feature là nguyên nhân tạo ra lợi ích. Đặc biệt không được viết
claim rằng innovation/NIS ablation xác nhận full model tốt hơn.

## 5. Codec và channel

- Codec chính là packet cố định 208 bit: 203 field bit, padding thành 26 byte.
- Float32 ablation là 448 bit vì có header/ID/class byte-aligned và 12 trường
  float32; đây không phải packet chính.
- Float32 không cải thiện Q có ý nghĩa: delta `float-quantized = -0.000009`,
  CI95% `[-0.000045, 0.000016]`, nhưng bitrate tăng từ `138.72` lên `298.79`
  bit/s.
- Delay 0/100 ms nằm trong deadline 120 ms và đã được chấm tracking.
- Delay 300/500/1000 ms vượt deadline, delivery bằng 0; `not evaluated` cho
  AMOTA là chủ ý, không phải thiếu dữ liệu.
- Utility hiện là `l_minus - l_plus`, không chứa xác suất delivery hay cost;
  SNR không điều khiển delivery. Chỉ được nói hệ thống được đánh giá dưới packet
  loss/delay, không được tuyên bố policy đã chứng minh là channel-aware.

## 6. Kiểm tra tính hợp lệ

| Hạng mục | Trạng thái |
|---|:---:|
| 17/8/9 sequence train/val/test; không giao nhau | **PASS** |
| Test không dùng train model/chọn threshold | **PASS** |
| Chung detector cache và channel realization giữa policy | **PASS** |
| Payload 208 bit và bit/s tính từ tổng bit/thời lượng | **PASS** |
| Gate khoảng cách được áp dụng trước Hungarian | **PASS** |
| Track được xóa đúng sau frame detector rỗng | **PASS** |
| GT class/range của utility và diagnostic khớp evaluator | **PASS** |
| AB3DMOT: 3D IoU, 41 recall points, AMOTA/sAMOTA/MOTA, IDS/FRAG | **PASS theo bản công khai** |
| Official V2U4Real test adapter/evaluator | **KHÔNG CÓ** |
| Unit/protocol tests | **14/14 PASS** |
| Hash config/observations/GT/candidates/model | **Tất cả khớp** |

## 7. Kết luận được phép sử dụng

**KẾT QUẢ ĐƯỢC CHẤP NHẬN CHO CÁC CLAIM G0-G5 VÀ TRADE-OFF Q-BIT TRÊN HELD-OUT OFFICIAL-VAL.**

Kết quả chưa đủ để tuyên bố:

1. số liệu là official-test benchmark;
2. RBA cải thiện hoặc giữ nguyên AMOTA;
3. riêng receiver belief/innovation/channel feature tạo ra cải thiện nhân quả;
4. policy đã được chứng minh channel-aware;
5. RBA thắng Uncertainty và Innovation với CI dương.

Việc giới hạn đúng các claim trên là điều kiện để kết quả được xem là chấp nhận
được và không bị reviewer bắt lỗi overclaim.
