# Task Utility V2U — Result Requirements and Status

## 1. Mục đích

Tài liệu này chốt các kết quả phải có theo đúng hai tài liệu nguồn:

- `guide/main.pdf`
- `guide/huong_dan_chay_Task_Utility_V2U.pdf`

Không điền hoặc suy diễn số liệu TU-Update trước khi pipeline tạo kết quả thật. Các kết quả của pipeline RBA tiền nhiệm chỉ là bằng chứng tái sử dụng, không được xem là kết quả TU-Update.

**Ngày kiểm tra trạng thái:** 2026-08-20  
**Trạng thái triển khai:** `CP1_CP8_COMPLETE / AUDIT_PASS` — đúng cache CP3 đã audit của pipeline tiền nhiệm, canonical protocol và toàn bộ pipeline thật đã hoàn tất tại `work/real_run/task_utility_v2_reviewed_cp3/`.  
**Trạng thái smoke:** `PASS` — unit test, synthetic fixture, resume, channel sweep và xuất hình đã hoàn thành.  
**Trạng thái thực nghiệm thật:** `COMPLETE_WITH_FAILED_SCIENTIFIC_GATES` — có đủ CP1–CP8, `RUN_COMPLETE.json`, 14 bảng CSV trong CP8 và 6 cặp hình; G3/G5/G6 không đạt nên không được claim TU-Update vượt trội.

### Smoke test đã thực hiện

| Kiểm tra | Kết quả | Minh chứng |
|---|---|---|
| Toàn bộ unit test | `PASS` — unittest 24/24 và pytest 24/24 | `PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py' -v`; `PYTHONPATH=src pytest -q` |
| Synthetic fixture CP1–CP8 | `PASS` | `outputs/task_utility_fixture_protocol_v7/run/` |
| Resume checkpoint | `PASS` | CP2, CP3, model CP4 và hai bảng CP6 giữ nguyên SHA-256 trước/sau `--resume` |
| Packet/split/weight/predictor/cooperation gates | `PASS` cho các gate protocol trên fixture | `outputs/task_utility_fixture_protocol_v7/run/CP8_paper_csv/CP8_gate_summary.csv` |
| Channel sweep | `PASS` — G7 `True`, đủ 15 tổ hợp delay/loss và 30 dòng bootstrap | `outputs/task_utility_fixture_protocol_v7/run/CP7_channel_robustness/`; `CP8_paper_csv/Table_RQ4_channel_robustness.csv` |
| Xuất bảng paper | `PASS` — đủ 14 CSV trong CP8, gồm các bảng alignment/case RQ1 | `outputs/task_utility_fixture_protocol_v7/run/CP8_paper_csv/` |
| Xuất hình paper | `PASS` — tạo đủ 6 cặp PDF/PNG, frontier có cả AMOTA và MOTA | `outputs/task_utility_fixture_protocol_v7/run/figures/` |
| Completion marker | `PASS` | `outputs/task_utility_fixture_protocol_v7/run/RUN_COMPLETE.json` |

Fixture cố ý dùng dữ liệu tổng hợp nhỏ, 100 bootstrap resamples và rate sweep `100/140/300`; vì vậy không dùng các giá trị metric, G5 hoặc G6 của fixture làm kết quả khoa học. Full config vẫn khóa 2.000 bootstrap resamples và có đầy đủ reporting point `900 bit/s`.

### Preflight dữ liệu V2U4Real thật

| Kiểm tra | Kết quả | Minh chứng |
|---|---|---|
| Raw official train | `PASS` — 25 sequence, 8.723 paired frame, pair rate 1.0 | `work/real_preflight/raw_audit/train/` |
| Raw official val | `PASS` — 9 sequence, 2.474 paired frame, pair rate 1.0 | `work/real_preflight/raw_audit/val/` |
| Protocol canonical | `PASS` — `train-val-as-test`, seed `20260728`, đúng 17/8/9 | `work/real_preflight/protocol_plan/` |
| Sequence leakage/materialization | `PASS` — không overlap; đủ 34/34 sequence | `protocol_manifest.csv`; `protocol_view/` |
| Frame index và GT nguồn | `PASS` — schema hợp lệ, không trùng key/thiếu YAML | `work/real_preflight/annotation_source/{train,val}/` |
| GPU/CUDA dependencies | `PASS` — RTX A4000; PyTorch CUDA, Open3D, SpConv và CUDA extension khả dụng | Kiểm tra runtime 2026-08-20 |
| Repo/checkpoint detector | `PASS` — V2U4Real commit `e099a3a`; PointPillar late-fusion epoch 40 | `V2U4Real/`; `models/point_pillar_late_fusion/` |
| Detector + canonical smoke | `PASS` — một frame, cache hai agent, 3 observation canonical hữu hạn | `work/real_preflight/detector_smoke/` |
| Cache CP3 authoritative được tái sử dụng | `PASS` — 40.173 observations, 169.802 GT; hash được khóa trong config | `../rba_v2u_resource_v2/work/reviewed_final/CP3_protocol/` |
| Khóa chống dùng nhầm cache mới | `PASS` — cache 40.182 observations bị từ chối trước khi tạo output | `configs/task_utility_final.yaml`; kiểm tra `audit_locked_inputs` |
| Hệ tọa độ UAV | `PASS` — cache official đã ở `agent1_ego`; converter chỉ transform nếu metadata là `agent2/agent2_local` | `../rba_v2u_resource_v2/tools/convert_opencood_npy.py`; `../rba_v2u_resource_v2/work/reviewed_final/FINAL_AUDIT.md` |

Official `test` không nằm trong protocol vì không có YAML nhãn; held-out test là toàn bộ 9 sequence official `val`. Các `annotation_source/*/observations.csv` không được dùng làm detector output. Lượt chạy được chốt ở đây **không dùng cache PointPillar mới 40.182 dòng**; nó tái sử dụng đúng CP3 40.173 dòng mà hai tài liệu yêu cầu.

## 2. Quy ước trạng thái

| Trạng thái | Ý nghĩa |
|---|---|
| `LOCKED` | Yêu cầu hoặc tham số đã được hai tài liệu khóa, không được thay sau khi mở held-out. |
| `TEMPLATE_READY` | Đã có CSV mẫu trong `outputs_template/`, nhưng chưa phải kết quả thực nghiệm. |
| `PENDING_RUN` | Chưa có kết quả thực nghiệm thật. |
| `IN_PROGRESS` | Pipeline đang chạy hoặc checkpoint mới hoàn thành một phần. |
| `PASS` | Đã có artifact thật, kiểm tra hợp lệ và đạt điều kiện tương ứng. |
| `FAIL` | Đã có artifact thật nhưng không đạt điều kiện; phải xử lý đúng gate, không sửa protocol theo held-out. |
| `REUSABLE` | Kết quả tiền nhiệm được `main.pdf` cho phép tái sử dụng, không phải kết quả TU-Update. |

## 3. Tham số và protocol đã khóa

| Hạng mục | Yêu cầu đã khóa | Trạng thái |
|---|---|---|
| Packet | 208 bit/object | `LOCKED` |
| Ground truth | Chỉ dùng tạo nhãn offline và đánh giá; không có trong online features | `LOCKED` |
| Loss weights | `lambda_FN = lambda_FP = lambda_loc = 1`; `lambda_ID` chỉ chọn trên validation | `LOCKED` |
| Split | Sequence-disjoint train/validation/held-out | `LOCKED` |
| Detector | Dùng cùng cached shared-weight PointPillar outputs | `LOCKED` |
| Tracker/evaluator | Giữ nguyên receiver tracker, IoU gate và AB3DMOT-compatible evaluator | `LOCKED` |
| Scheduler | Top-K predicted utility dương dưới cùng token bucket | `LOCKED` |
| Counterfactual history | Nhãn one-step cùng trạng thái trước quyết định; lịch sử giữa frame dùng rollout `all_object` cố định | `LOCKED` |
| Reference budget | 140 bit/s | `LOCKED` |
| Reporting budgets | 100/300/900 bit/s | `LOCKED` |
| Statistics | 2,000 paired bootstrap resamples theo held-out sequence | `LOCKED` |
| Deadline | 120 ms | `LOCKED` |
| Các mục khác | Rate grid, token-bucket capacity, lambda grid, feature set, random seed | `LOCKED` |

Nếu buộc phải thay một tham số đã khóa, phải dùng config mới, output mới và công bố là protocol mới.

## 4. RQ1 — Utility validity

### 4.1. Kết quả bắt buộc

| ID | Kết quả phải có | Artifact/minh chứng | Trạng thái |
|---|---|---|---|
| RQ1.1 | Spearman và AUROC trên validation cho `u_TU`, `u_pos`, KLD, ECD, uncertainty và confidence | `CP4_utility_validity.csv`; `Table_RQ1_utility_validity.csv` | `PASS` — đã báo cáo; `u_TU` không qua gate dự đoán |
| RQ1.2 | Calibration/reliability theo bin của predicted task utility | `CP4_utility_calibration.csv`; `Table_RQ1_utility_calibration.csv` | `PASS` |
| RQ1.3 | Sensitivity analysis của `lambda_ID` trên validation | `CP3_weight_sensitivity.csv`; `Table_weight_sensitivity.csv` | `PASS` |
| RQ1.4 | Giá trị `lambda_ID` được khóa chỉ từ validation | `CP3_locked_weights.json` | `PASS` — khóa `lambda_ID = 0.0`, `selection_split = val` |
| RQ1.5 | Kiểm tra `u_TU` có liên hệ với thay đổi tracking 3-D cục bộ tốt hơn position-only target hay không | `Table_RQ1_utility_validity.csv` và phần thảo luận RQ1 | `PASS` — đã kiểm tra; kết quả không ủng hộ ưu thế `u_TU` |
| RQ1.6 | Tương quan giữa utility tổng hợp theo frame/sequence và standard tracking outcomes | `Table_RQ1_utility_aggregation_alignment.csv`; `Table_RQ1_tracking_outcome_alignment.csv` | `PASS` |
| RQ1.7 | Ví dụ sequence: track recovery, occlusion exit, identity-risk correction, localization correction và update thấp giá trị/dư thừa | `Table_RQ1_counterfactual_examples.csv`; `Table_RQ1_counterfactual_event_coverage.csv` | `PARTIAL/FAIL` — có 55 recovery, 40 occlusion-exit, 1.095 localization, 1.174 harmful và 224 redundant candidates; không có identity-risk correction đủ điều kiện trong held-out |

### 4.2. Điều kiện diễn giải

- Một target phức tạp hơn chỉ có giá trị nếu cải thiện downstream alignment.
- Không dùng held-out sequence để fit model, chọn hyperparameter, chọn trọng số hoặc chọn operating point.

## 5. RQ2 — Matched-budget tracking–bandwidth frontier

### 5.1. Baseline bắt buộc

`receiver_only`, `all_object`, `periodic`, `random`, `uncertainty`, `innovation`, `confidence`, `kld`, `ecd`, `legacy_position`, `tu_update`.

Mọi rank-based method phải dùng cùng packet 208 bit, token bucket, semantic-rate grid, detector cache, tracker và evaluator. KLD/ECD phải dùng common receiver frame và uncertainty proxy hiện có; đây là adaptation cho V2U4Real, không phải reproduction của môi trường VNC gốc.

### 5.2. Kết quả bắt buộc

| ID | Kết quả phải có | Artifact/minh chứng | Trạng thái |
|---|---|---|---|
| RQ2.1 | Toàn bộ quality–bandwidth frontier | `CP5_budget_sweep_summary.csv`; `CP6_frontier.csv` | `PASS` — đủ 128 cấu hình |
| RQ2.2 | Pareto figure với semantic rate trên trục X và AMOTA/MOTA trên trục Y | Hình sinh bởi `tools/plot_task_utility_results.py` | `PASS` — đủ PDF/PNG |
| RQ2.3 | Kết quả tại reference budget 140 bit/s | `Table_RQ2_primary_budget.csv` | `PASS` |
| RQ2.4 | CI 95% của diện tích frontier chuẩn hóa theo sequence | `Table_RQ2_frontier_bootstrap.csv` | `PASS_WITH_LIMITATION` — 2.000 bootstrap; 7/9 sequence có common achieved-bitrate support, claim frontier không đạt |
| RQ2.5 | CI 95% của TU-Update trừ baseline theo sequence | `CP6_paired_bootstrap.csv`; `Table_bootstrap_CI.csv` | `PASS` — claim 140 bit/s không đạt |
| RQ2.6 | Communication metrics: total payload bits, bit/s, send rate, on-time delivery rate | CP5/CP6 summaries và paper tables | `PASS` |

### 5.3. Tiêu chí claim

TU-Update phải cải thiện matched-budget tracking frontier so với KLD/ECD và các heuristic mạnh uncertainty/innovation trên held-out sequences với paired confidence intervals. Nếu chỉ ngang bằng, phải chuyển claim sang empirical task-utility characterization.

## 6. RQ3 — Standard tracking metrics

### 6.1. Kết quả bắt buộc

| ID | Kết quả phải có | Artifact/minh chứng | Trạng thái |
|---|---|---|---|
| RQ3.1 | AMOTA, AMOTP, sAMOTA, MOTA, MOTP, MT, ML, IDS và FRAG | `Table_RQ3_tracking_metrics.csv` | `PASS` |
| RQ3.2 | Các operating point low/medium/high đã khóa tại 100/300/900 bit/s | `Table_RQ3_selected_operating_points.csv` | `PASS` |
| RQ3.3 | Paired CI theo sequence cho TU-Update trừ baseline | `Table_bootstrap_CI.csv` | `PASS` |
| RQ3.4 | Phân rã gain theo reduced FN, reduced localization error, reduced IDS/FRAG và increased MT | Bảng/phần thảo luận RQ3 | `PASS` — có FN/FP/IDS/FRAG/MT và counterfactual gain components; không cho thấy gain tổng thể của TU |

### 6.2. Điều kiện diễn giải

- Không dùng diagnostic `Q` làm outcome chính.
- Nếu AMOTA không cải thiện dù surrogate predictability tốt hơn, phải nói rõ counterfactual surrogate vẫn misaligned với sequence-level tracking.

## 7. RQ4 — Packet-loss/deadline robustness

| ID | Kết quả phải có | Artifact/minh chứng | Trạng thái |
|---|---|---|---|
| RQ4.1 | Loss/deadline sweep cho selected TU-Update operating point | `CP7_channel_robustness.csv`; `Table_RQ4_channel_robustness.csv` | `PASS` — đủ 15 tổ hợp |
| RQ4.2 | Replay dùng cùng paired loss/deadline realizations và deadline 120 ms | CP7 metadata/config | `PASS` |
| RQ4.3 | Ảnh hưởng của packet availability đến delivery và tracking quality | Bảng/hình RQ4 | `PASS` |
| RQ4.4 | Xác nhận scheduler không đổi và không dùng kết quả để claim channel adaptation | `CP8_gate_summary.csv` và phần thảo luận RQ4 | `PASS` |

RQ4 chỉ là robustness stress test. Không được tuyên bố scheduler chính là channel-aware hoặc channel-adaptive.

## 8. Checkpoint và audit bắt buộc

| CP | Chức năng | Artifact bắt buộc | Điều kiện kiểm tra | Trạng thái |
|---|---|---|---|---|
| CP1 | Audit input và split | `CP1_split_manifest.csv`, `CP1_run_signature.json` | Không giao sequence; packet 208 bit; hash code/input/config | `PASS` |
| CP2 | Tạo counterfactual components | `CP2_task_candidate_components.csv.gz` | Có gain FN/FP/IDS/IoU; không GT trong feature | `PASS` |
| CP3 | Khóa `lambda_ID` | `CP3_weight_sensitivity.csv`, `CP3_locked_weights.json` | Chỉ dùng validation | `PASS` |
| CP4 | Huấn luyện predictor | `CP4_utility_validity.csv`, `CP4_utility_calibration.csv`, `CP4_utility_aggregation_alignment.csv`, hai file joblib | Spearman/AUROC, reliability và alignment tổng hợp trên validation | `PASS` — artifact hợp lệ; G3 thất bại |
| CP5 | Replay ngân sách | `CP5_budget_sweep_summary.csv` | Cùng rate grid và packet 208 bit | `PASS` |
| CP6 | Tracking và bootstrap | `CP6_frontier.csv`, `CP6_paired_bootstrap.csv`, outcome-alignment records/table, counterfactual examples | AMOTA/MOTA và utility–outcome alignment theo sequence | `PASS` — artifact hợp lệ; G5/G6 thất bại |
| CP7 | Loss/deadline robustness | `CP7_channel_robustness.csv` | Scheduler không đổi | `PASS` |
| CP8 | Bảng paper và gates | `CP8_paper_csv/*`, `CP8_gate_summary.csv` | Dùng trực tiếp cho bảng/hình và kết luận | `PASS` |
| Complete | Hoàn tất toàn pipeline | `RUN_COMPLETE.json` | Chỉ thay các `FACT` sau khi đối chiếu RQ1–RQ4 | `PASS` — `complete: true` |

## 9. Gates và trạng thái

| Gate | Điều kiện | Hành động nếu FAIL | Trạng thái |
|---|---|---|---|
| G0–G2 | Không leakage; codec và split hợp lệ | Dừng; sửa leakage/codec/split; không chạy held-out | `PASS` |
| G3 | Utility dự đoán được | Kiểm tra target/feature; không tự động tăng độ phức tạp model | `FAIL` — Spearman `0.094853`, AUROC `0.512703` |
| G4 | All-object cải thiện receiver-only theo AMOTA | Kiểm tra detector, frame, association và evaluator | `PASS` — AMOTA `10.774382 > 10.140631` |
| G5 | Điểm 140 bit/s hơn baseline với CI dương | Ghi nhận là bằng chứng phụ không đạt | `FAIL` — CI không dương với uncertainty/innovation/KLD/ECD |
| G6 | Frontier AMOTA chuẩn hóa hơn uncertainty/innovation/KLD/ECD với CI dương theo sequence | Không đổi rate/trọng số theo held-out; chuyển claim sang characterization | `FAIL` — cả bốn frontier CI đều không dương |
| G7 | Channel sweep đã chạy | Chỉ xác nhận robustness; không claim channel adaptation | `PASS` — đủ 15 tổ hợp |

**G6 là gate chính cho claim frontier.** Nếu G6 không qua, không được viết TU-Update là scheduler vượt trội.

## 10. Kết quả tiền nhiệm được phép tái sử dụng

Các kết quả dưới đây đã được `main.pdf` đánh dấu là completed/reusable. Chúng chỉ tạo động lực và kiểm chứng phần pipeline giữ nguyên:

| Kết quả | Trạng thái |
|---|---|
| Receiver-only, all-object, periodic-3, random-30, uncertainty, innovation và legacy learned trong Table III | `REUSABLE` |
| Payload legacy learned giảm 93.46% so với all-object và giữ 86.74% diagnostic-quality gain | `REUSABLE` |
| Codec ablation 208-bit so với float32 448-bit trong Table IV | `REUSABLE` |
| Receiver-belief/innovation/channel feature ablations của pipeline tiền nhiệm | `REUSABLE` |

Không dùng các kết quả này để tuyên bố TU-Update đã thành công.

## 11. Điều kiện hoàn thành cuối cùng

Chỉ chuyển trạng thái tổng thể sang `PASS` khi:

1. Có đầy đủ CP1–CP8 và `RUN_COMPLETE.json`.
2. Các CSV trong `CP8_paper_csv/` được đối chiếu với checkpoint nguồn.
3. RQ1 utility validity, RQ2 matched-budget frontier, RQ3 standard tracking metrics/paired CI và RQ4 robustness đều đã được báo cáo.
4. `CP8_gate_summary.csv` ghi rõ PASS/FAIL cho G0–G7.
5. Claim trong paper tuân theo kết quả G6, không tự điền hoặc nâng mức kết luận.
