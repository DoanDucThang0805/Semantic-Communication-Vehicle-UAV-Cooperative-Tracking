# Chia đầu công việc chi tiết — RBA-Update main_code

Tài liệu này chia toàn bộ việc xây 16 feature + 1 nhãn + hạ tầng thành các đầu công việc nhỏ, mỗi đầu việc có cách làm/pipeline chi tiết. **Công thức và định nghĩa gốc lấy từ `feature_plan.md`** (đã bám bản thảo) — tài liệu này chỉ mô tả *cách triển khai từng phần*, không lặp lại lý luận đã có.

Mã đầu việc: `WI-<nhóm>.<số>`. Thứ tự nhóm = thứ tự phụ thuộc khuyến nghị.

## Bảng theo dõi tiến độ

> **Quy ước bắt buộc:** làm **tuần tự** theo thứ tự đánh số. Mỗi khi hoàn thành một mục,
> phải cập nhật ngay ký hiệu trạng thái ở tiêu đề mục đó **và** dòng tương ứng trong bảng này.
> Ký hiệu: ✅ đã xong (code + test pass) · 🔄 đang làm · ⬜ chưa làm.

| Nhóm | Tiến độ | Các mục |
|---|---|---|
| Nhóm 0 — Hạ tầng | 3/3 | ✅0.1 ✅0.2 ✅0.3 |
| Nhóm 1 — Detector export & GT extractor | **4/4 ✅** (+1.1a, 1.1b) | ✅1.0 ✅1.1 (✅1.1a ✅1.1b) ✅1.2 ✅1.3 |
| Nhóm 2 — Receiver tracker | **6/6 ✅** | ✅2.1 ✅2.2 ✅2.3 ✅2.4 ✅2.5 ✅2.6 |
| Nhóm 3 — 16 feature (mỗi feature 1 đầu việc) | **17/17 ✅** | ✅3.1 ✅3.2 ✅3.3 ✅3.4 ✅3.5 ✅3.6 ✅3.7 ✅3.8 ✅3.9 ✅3.10 ✅3.11 ✅3.12 ✅3.13 ✅3.14 ✅3.15 ✅3.16 ✅3.17 |
| Nhóm 4 — Nhãn utility (counterfactual) | **6/6 ✅** | ✅4.1 ✅4.2 ✅4.3 ✅4.4 ✅4.5 ✅4.6 |
| Nhóm 5 — Channel scenario | **1/1 ✅** | ✅5.1 (làm sớm vì WI-3.13..3.16 phụ thuộc) |
| Nhóm 6 — Candidate dataset (orchestration) | **3/3 ✅** | ✅6.0 ✅6.1 ✅6.2 |
| Nhóm 7 — Random Forest | **4/4 ✅** | ✅7.1 ✅7.2 ✅7.3 ✅7.4 |
| Nhóm 8 — Policy & baseline replay (sau khi model đã đóng băng) | **3/3 ✅** | ✅8.1 ✅8.2 ✅8.3 |
| Nhóm 9 — Đánh giá tracking (cần ground truth) | **4/4 ✅** | ✅9.1 ✅9.2 ✅9.3 ✅9.4 |
| Nhóm 10 — Thống kê & gates quyết định | **3/3 ✅** | ✅10.1 ✅10.2 ✅10.3 |
| Nhóm 11 — Báo cáo kết quả cuối | **3/3 ✅** (+11.4) | ✅11.1 ✅11.2 ✅11.3 ✅11.4 |
| **TỔNG** | **57/57 ✅** (+ việc con 1.1a, 1.1b, 1.4, 11.4) | |

**Đang ở:** **HOÀN THÀNH 57/57.** Toàn bộ pipeline đã chạy từ đầu tới cuối trên dữ liệu thật, kể cả AMOTA/sAMOTA/AMOTP (WI-9.3 — cài đặt riêng theo quy ước AB3DMOT, **không phải** evaluator chính thức; công thức ghi tường minh để kiểm chứng).

**Bằng chứng cho phản biện:** `experiment_results/` — 10 bảng CSV (mở bằng Excel), 4 hình PNG, báo cáo và README chỉ đường. Kèm `tables/10_anh_xa_checkpoint_huong_dan.csv` ánh xạ mốc CP0–CP7 của `guide/huong_dan_toi_uu_tai_nguyen.pdf` sang artefact thực tế, vì dự án cố ý tự viết pipeline theo bản thảo thay vì chạy `tools/*.py`. Tái lập bằng `venv/bin/python -m main_code.reporting.experiment_results`.

**Kết quả có lợi phát hiện ở phút cuối:** dưới `AMOTA`, `learned` **đứng đầu** (0,2092) trên cả `no_coop` (0,2064) lẫn `all` (0,1942) — gửi có chọn lọc tốt hơn cả không gửi lẫn gửi tất. `all` **tệ nhất ở cả ba** chỉ số có phạt false positive.

Báo cáo cuối: **`work/final_report.md`**. Toàn bộ `tests/main_code`: **471 test pass**, ruff/black sạch.

**Sáu gate G0-G5 đều PASS.** Nhưng **ba kết quả không ủng hộ luận điểm trung tâm** của bản thảo, đo bằng ba đường độc lập và nhất quán — chi tiết ở mục 5.2 của báo cáo cuối và ở đầu Nhóm 7, 9, 11.

**Bổ sung ngoài kế hoạch ở nhóm này:** `WI-1.4` — `data/agent_state.py`, đọc `ego_speed` và `lidar_pose` từ YAML. Kế hoạch gốc giả định mọi thứ Nhóm 3 cần đều nằm trong detector cache, nhưng feature 6 và 12 lấy từ YAML annotation. Đây là thiếu sót của kế hoạch chứ không phải yêu cầu mới.


**BA phát hiện phải mang theo tới Nhóm 7 và 10-11 khi diễn giải kết quả:**
1. Feature 9 và 10 **trùng nhau 100%** → chỉ có 15 đặc trưng độc lập (chi tiết ở đầu mục Nhóm 3).
2. Chỉ **11/16 cột có phương sai** trong bảng huấn luyện (4 cột kênh là hằng số theo đúng bản thảo).
3. **Phân bố nhãn lưỡng cực**: 15,5% candidate không có track receiver mang `u` trung vị 9,59 m và 100% dương, so với 0,03 m ở 84,5% còn lại → **bắt buộc báo cáo tách hai nhóm con**, con số gộp sẽ gây hiểu nhầm (chi tiết ở đầu mục Nhóm 4).

---
## Chuẩn code khi triển khai (áp dụng cho MỌI work item bên dưới)

Mục này quy định cách viết code khi hiện thực từng `WI-*`, áp dụng đồng loạt cho toàn bộ `src/main_code/`. Không lặp lại ở từng WI riêng lẻ.

### 1. Docstring — bắt buộc, viết tiếng Việt, đầy đủ theo khuôn cố định

Mọi module, class, hàm public (không bắt đầu bằng `_`) phải có docstring theo đúng khuôn sau (dạng Google-style dịch sang tiếng Việt):

```python
def compute_position_std(receiver_covariance: np.ndarray) -> float:
    """Tính độ lệch chuẩn vị trí (feature 2 — position_std, nhóm Receiver belief).

    Công thức: sqrt((P_xx + P_yy) / 2). Đây là LỰA CHỌN KỸ THUẬT, không phải
    trích dẫn bản thảo — bản thảo chỉ nêu "position standard deviation" mà
    không khóa cách gộp σx, σy thành 1 scalar (xem feature_plan.md mục 5,
    Nhóm A, feature 2, và mục 8 điểm 2 — bảng tham số cần khóa).

    Tham số:
        receiver_covariance: Ma trận hiệp phương sai 4x4 (P) của track
            receiver đã associate, thứ tự trạng thái [x, y, vx, vy].
            Đơn vị: m^2 cho khối vị trí, (m/s)^2 cho khối vận tốc.

    Trả về:
        Độ lệch chuẩn vị trí ước lượng, đơn vị mét. Luôn không âm.

    Ngoại lệ:
        ValueError: nếu `receiver_covariance` không phải ma trận 4x4.

    Ràng buộc:
        Không nhận ground truth hoặc dữ liệu có nguồn gốc GT làm đầu vào
        (ràng buộc G0 — feature_plan.md mục 0).
    """
```

Bắt buộc có đủ các mục sau khi áp dụng được (bỏ mục nào không liên quan, ví dụ hàm không raise gì thì bỏ "Ngoại lệ"):
- **Dòng đầu:** tóm tắt 1 câu, nêu rõ đây là feature/bước nào (đối chiếu số thứ tự trong `feature_plan.md`/`work_breakdown.md` nếu có).
- **Đoạn công thức:** công thức cụ thể + trích dẫn nguồn — nếu là công thức khóa từ bản thảo thì ghi rõ "theo bản thảo, eq. X, mục Y"; nếu là lựa chọn kỹ thuật (⚠️ trong `feature_plan.md`) thì **bắt buộc ghi rõ chữ "LỰA CHỌN KỸ THUẬT"**, không được để người đọc tưởng nhầm là trích dẫn bản thảo.
- **Tham số:** từng tham số — tên, ý nghĩa, đơn vị, ràng buộc giá trị (nếu có).
- **Trả về:** kiểu dữ liệu, ý nghĩa, đơn vị, khoảng giá trị hợp lệ.
- **Ngoại lệ:** liệt kê lỗi có thể raise và điều kiện gây ra.
- **Ràng buộc:** ghi lại các ràng buộc bắt buộc liên quan (G0 — không leakage GT; không sửa tracker thật; chỉ chạy trên split nào — nếu áp dụng).

Module (đầu file `*.py`) cũng phải có docstring module-level (tiếng Việt), theo khuôn cố định sau — đặt ngay dòng đầu file, trước mọi `import`:

```python
"""utility_label.py — Tính nhãn utility ngoại tuyến (counterfactual) cho RF.

Thuộc: Nhóm 4, WI-4.1 -> WI-4.6 (work_breakdown.md).
Định nghĩa/công thức gốc: feature_plan.md mục 6 (Định nghĩa nhãn utility).

Vai trò:
    Với mỗi UAV candidate đã có track receiver liên kết (hoặc None), khớp
    candidate với ground truth ngoại tuyến, tính loss trước/sau một Kalman
    update giả định (trên bản sao tracker), trả về utility u = ℓ⁻ - ℓ⁺.

Phụ thuộc module nội bộ:
    - receiver_tracker.py (dùng lại kalman_update, không viết hàm update thứ 2)
    - gt_extractor.py (bảng ground truth)

Không được phụ thuộc ngược:
    - feature_builder.py KHÔNG được import module này (feature online không
      được biết gì về nhãn/GT — ràng buộc G0, feature_plan.md mục 0).
    - policy_replay.py (Nhóm 8) KHÔNG được import module này (suy luận online
      không dùng GT).

Ràng buộc dữ liệu:
    Chỉ được gọi trong candidate_dataset.py khi split thuộc
    {"utility_train", "utility_calibration"} (feature_plan.md mục 2.3).
    Không bao giờ nhận sequence thuộc "val"/"test" làm đầu vào ground truth
    cho mục đích fit/hiệu chỉnh model.

Tác dụng phụ:
    Không có — mọi hàm trong module này là hàm thuần (xem mục 6 "Hàm thuần"
    ở đầu work_breakdown.md); counterfactual update chỉ chạy trên bản sao
    tracker, không sửa tracker thật truyền vào.
"""
```

Các trường bắt buộc trong docstring file: **Vai trò** (module làm gì, 1 đoạn ngắn), **Phụ thuộc module nội bộ** (import gì trong `main_code`), **Không được phụ thuộc ngược** (chặn import sai chiều — đặc biệt quan trọng để giữ ranh giới online/offline và tránh GT rò rỉ ngược vào feature), **Ràng buộc dữ liệu** (split nào được/không được dùng, nếu áp dụng), **Tác dụng phụ** (có sửa state truyền vào không — bắt buộc ghi "Không có" nếu là hàm/module thuần).

### 2. Type hint — bắt buộc 100% cho hàm public

Mọi tham số và giá trị trả về của hàm/method public phải có type hint (`typing`, `numpy.typing` nếu cần mảng có shape/dtype cụ thể trong docstring vì Python type hint không diễn tả được shape). Dùng `@dataclass` cho các cấu trúc dữ liệu (Track, ChannelScenario, CandidateRow...) thay vì `dict` rời rạc.

### 3. Comment inline (khác với docstring) — chỉ khi có lý do không hiển nhiên

Comment 1 dòng bằng tiếng Việt, chỉ đặt tại chỗ có quyết định không hiển nhiên từ code (ví dụ: vì sao dùng `10.0` làm miss penalty, vì sao gate là `5.0` mét) — luôn kèm tham chiếu `feature_plan.md`. Không viết comment mô tả lại điều code đã tự nói rõ qua tên biến/hàm.

### 4. Đặt tên hằng số — không dùng số ma thuật (magic number)

Mọi con số xuất hiện trong bảng "tham số cần khóa" (`feature_plan.md` mục 8) phải là hằng số có tên rõ ràng, khai báo tập trung tại `core/constants.py` (**đã code xong**), kèm docstring/comment trích nguồn:

```python
# feature_plan.md mục 8, điểm 4 — LỰA CHỌN KỸ THUẬT, bản thảo không cho số.
INITIAL_TRACK_UNCERTAINTY_P0: Final[np.ndarray] = np.diag([...])

# Bản thảo mục 3.2 — khóa cứng, không phải lựa chọn.
UAV_ASSOCIATION_GATE_METERS: Final[float] = 5.0
TRACK_MAX_MISSED_FRAMES: Final[int] = 8
```

### 5. Xử lý lỗi — chỉ validate ở biên hệ thống

Theo đúng nguyên tắc chung: không validate phòng hờ những trường hợp nội bộ không thể xảy ra (dữ liệu đã qua `core/schema.py`/`WI-6.2` đảm bảo đúng cột). Chỉ validate tường minh (raise lỗi rõ ràng, không âm thầm bỏ qua) tại **biên** — đầu vào từ file/cache/YAML đọc từ đĩa, tham số người dùng truyền vào script CLI.

### 6. Hàm thuần (pure function) cho mọi phép tính có thể thuần

Đặc biệt bắt buộc cho `kalman_update` (WI-2.6), `predict` (WI-2.1), toàn bộ `features/feature_builder.py` (Nhóm 3) — không sửa đối tượng đầu vào, luôn trả về bản mới. Đây là điều kiện bắt buộc để đảm bảo counterfactual update (WI-4.3) không vô tình sửa tracker thật.

### 7. Test — 1 file test tương ứng 1 module, đặt tên theo `WI-*`

Cấu trúc thư mục thật (đã dựng — xem `src/main_code/*/__init__.py` để biết vai trò từng thư mục con):
```
src/main_code/
    core/schema.py, core/constants.py                 # Nhóm 0 — đã code
    data/detector_export.py, data/data_loader.py,
    data/gt_extractor.py                                # Nhóm 1
    tracking/receiver_tracker.py                        # Nhóm 2
    features/feature_builder.py                         # Nhóm 3
    labels/utility_label.py                              # Nhóm 4
    channel/channel_scenario.py                          # Nhóm 5
    dataset/candidate_dataset.py                          # Nhóm 6
    model/train_utility_model.py                          # Nhóm 7
    policy/policy_replay.py                                # Nhóm 8
    evaluation/diagnostics.py, evaluation/tracking_evaluator.py  # Nhóm 9
    reporting/bootstrap.py, reporting/gates.py, reporting/report.py  # Nhóm 10-11
tests/main_code/
    core/test_schema.py, core/test_constants.py         # đã code, mirror src/main_code/core/
    tracking/test_receiver_tracker.py                    # tương ứng Nhóm 2 (WI-2.1 .. WI-2.6)
    features/test_feature_builder.py                     # tương ứng Nhóm 3
    labels/test_utility_label.py                          # tương ứng Nhóm 4
    ...
```
Mỗi thư mục con dưới `tests/main_code/` mirror đúng tên thư mục con dưới `src/main_code/`. **Không đặt `__init__.py` ở bất kỳ đâu trong cây `tests/`** — đã xác nhận thực tế đặt `__init__.py` trùng tên `main_code` gây collision khi pytest resolve import (main_code trong tests bị nhầm với main_code trong src); giữ tests/ dạng "rootless" như quy ước sẵn có của dự án (`tests/test_core.py`).

Tên hàm test tiếng Việt hoặc tiếng Anh đều được, nhưng docstring của test (nếu có) phải nêu rõ đang kiểm tra WI nào, kịch bản nào (bình thường / edge case (a)(b)(c) ở mục 6.1 `feature_plan.md`).

### 8. Logging — không dùng `print()` trong code chạy thật

Dùng module `logging` chuẩn, log tiếng Việt cho thông điệp vận hành (ví dụ "Bỏ qua sequence X: pair rate thấp"), log ở mức phù hợp (`INFO` cho tiến độ, `WARNING` cho edge case bất thường, `ERROR` cho lỗi dừng chương trình).

### 9. Định dạng & kiểm tra tĩnh

Dùng `black` (format) và `ruff` (lint) trước khi coi 1 WI là hoàn thành — giữ style nhất quán toàn bộ `main_code`. Cài bằng `pip install -r requirements-dev.txt`.

### 10. Làm tuần tự và cập nhật trạng thái ngay — BẮT BUỘC

- **Làm đúng thứ tự đánh số.** Không nhảy cóc sang nhóm sau khi nhóm trước chưa xong, trừ khi bị chặn bởi lý do khách quan (thiếu thư viện, thiếu dữ liệu) và **đã ghi rõ lý do** vào mục tương ứng.
- **Mỗi lần chỉ làm ĐÚNG MỘT mục WI.** Làm xong thì dừng lại, báo kết quả và **hỏi ý kiến trước khi sang mục kế tiếp** — không tự động làm liền mấy mục.
- **Mỗi khi hoàn thành một mục, cập nhật ngay 3 chỗ** trước khi chuyển sang mục kế tiếp:
  1. Ký hiệu trạng thái ở tiêu đề mục (`### ⬜ WI-x.y` → `### ✅ WI-x.y`);
  2. Dòng tương ứng trong **Bảng theo dõi tiến độ** ở đầu tài liệu (kể cả ô "TỔNG" và dòng "Đang ở / Kế tiếp");
  3. Nội dung mục đó: ghi **kết quả thật** (số test pass, số liệu chạy được trên dữ liệu thật) và **mọi điểm lệch so với kế hoạch ban đầu kèm lý do**.
- **Việc phát sinh ngoài kế hoạch** (module không được liệt kê trước) phải được bổ sung thành một mục WI mới với ghi chú "việc phát sinh", thay vì code âm thầm rồi để sổ sách lệch code.
- **Phát hiện mới trong lúc làm** (dữ liệu có sẵn trường hữu ích, thư viện không cài được, công thức mâu thuẫn…) phải cập nhật ngược lại `feature_plan.md`/`work_breakdown.md` ở đúng mục liên quan, để lần sau không phải điều tra lại.

### 11. Phân vân chỗ nào thì PHẢI tra bản tham chiếu `src/rba_v2u` — BẮT BUỘC

Mỗi khi gặp một quyết định không rõ ràng — bản thảo im lặng, có nhiều cách làm, hoặc không chắc mình hiểu đúng — **phải mở `src/rba_v2u` xem bên đó giải thế nào TRƯỚC KHI tự quyết**. Đó là bản đã chạy được trọn pipeline nên nhiều chỗ đã va phải vấn đề thực tế mà ta chưa lường tới.

**Bản đồ tra cứu nhanh:**

| Đang làm | Xem file |
|---|---|
| Nhóm 2 (bộ bám, association, Kalman update) | `rba_v2u/tracker.py` |
| Nhóm 3 (16 feature) | `rba_v2u/tracker.py` — hàm `feature_for` |
| Nhóm 4 (nhãn utility) | `rba_v2u/experiment.py` |
| Nhóm 5 (kênh) + Nhóm 8 (chính sách) | `rba_v2u/experiment.py` |
| Gói tin 208-bit | `rba_v2u/codec.py` |
| Nhóm 10 (bootstrap, gates) | `rba_v2u/statistics.py`, `experiment.py` |
| Hình học, chuyển hệ toạ độ | `rba_v2u/geometry.py`, `v2u4real.py` |

**Nhưng tra để ĐỐI CHIẾU, không phải để chép.** Hai bài học từ lần rà soát WI-2.2:

1. **Bên đó có chỗ làm tốt hơn ta** — `frames_since_external_update` khởi tạo bằng mốc "chưa bao giờ", và `P0 = max(P0, R)`. Đã học và áp dụng.
2. **Bên đó cũng có chỗ ta làm tốt hơn** — sai phân trung tâm của họ dùng vị trí ở frame **tương lai** (không nhân quả); lùi 3 frame vừa nhân quả vừa chính xác hơn. **Phải đo mới biết**, không mặc định bên nào đúng.

Và một cảnh báo về chính mình: khi rà soát, tôi từng **suýt kết luận sai** rằng bên đó tính vận tốc bằng ID ground truth (rò rỉ G0). Kiểm lại thì đường detector thật có ghi rõ *"never GT ID"* — chỉ đường `annotation_proxy` (chế độ kiểm thử phần mềm) mới dùng GT ID. **Phải đọc hết ngữ cảnh trước khi kết luận bên nào sai.**

Khi có khác biệt, ghi vào mục WI tương ứng: đã học được gì, giữ cách nào, và **vì sao** (kèm số đo nếu quyết định dựa trên đo đạc).

## Bảng tổng hợp phụ thuộc giữa các nhóm

```
Nhóm 0 (hạ tầng)
   │
   ├──> Nhóm 1 (detector export + GT extractor)
   │        │
   │        v
   ├──> Nhóm 2 (receiver tracker)
   │        │
   │        v
   ├──> Nhóm 3 (16 feature — cần tracker + Nhóm 1)
   │        │
   ├──> Nhóm 5 (channel scenario — độc lập, có thể làm song song Nhóm 2-3)
   │        │
   │        v
   ├──> Nhóm 4 (nhãn utility — cần tracker + GT extractor + feature edge case)
   │        │
   │        v
   ├──> Nhóm 6 (candidate_dataset orchestration — cần 1,2,3,4,5)
   │        │
   │        v
   ├──> Nhóm 7 (Random Forest — cần Nhóm 6 xong, có bảng CP4)
   │        │
   │        v
   ├──> Nhóm 8 (policy/baseline/channel replay — cần f_θ + τ đã khóa)
   │        │
   │        v
   ├──> Nhóm 9 (đánh giá tracking — cần Nhóm 8 + GT trên tập đánh giá)
   │        │
   │        v
   ├──> Nhóm 10 (thống kê, gates G0-G5, channel sweep)
   │        │
   │        v
   └──> Nhóm 11 (báo cáo kết quả cuối)
```

---

## Nhóm 0 — Hạ tầng ✅ ĐÃ HOÀN THÀNH (35 test pass, ruff/black sạch)

### ✅ WI-0.1: Nạp checkpoint PointPillar chính thức

- **Mục tiêu:** dựng được model PointPillar từ checkpoint late-fusion chính thức và nạp đúng trọng số đã huấn luyện — nền cho WI-1.1.
- **Đã hiện thực:** `core/paths.py`, `data/opencood_bootstrap.py`, `data/checkpoint_loader.py` (+ `tests/main_code/core/test_paths.py`, `tests/main_code/data/test_checkpoint_loader.py`).
- **2 điểm LỆCH so với kế hoạch ban đầu (có lý do, không phải bỏ sót):**
  1. **Không copy file thành `config.yaml`** như kế hoạch ban đầu. Lý do: đã kiểm chứng `yaml_utils.load_yaml(duong_dan, None)` nhận đường dẫn tường minh, nên chỉ cần hàm `resolve_model_config_path()` (ưu tiên `config.yaml`, fallback file `.yaml` duy nhất). Tránh nhân bản file cấu hình — hai bản dễ lệch nhau về sau mà không ai phát hiện.
  2. **Không sửa file trong `V2U4Real/`** để vá lỗi matplotlib. Lý do: repo đó là code chính thức clone về (có `.git` riêng, đã gitignore), giữ nguyên vẹn mới đối chiếu/cập nhật thượng nguồn được. Thay bằng monkeypatch runtime trong `data/opencood_bootstrap.py`, chỉ khôi phục đúng hành vi cũ của `cm.get_cmap` bằng API mới `matplotlib.colormaps[...]`, không đổi bất kỳ tính toán nào.
- **Kết quả kiểm chứng thực tế:** `load_saved_model` nạp thành công **epoch 40**; test so sánh trọng số đã nạp với model dựng mới để chứng minh đúng là trọng số thật chứ không phải khởi tạo ngẫu nhiên. `hypes` xác nhận `core_method=point_pillar`, `fusion=LateFusionDataset`, `lidar_type=ouster`.
- **Phát hiện quan trọng:** **spconv KHÔNG cần cho WI-0.1** — PointPillar dựng và load được bình thường. spconv chỉ vướng ở `sp_voxel_preprocessor` trong chuỗi import của `LateFusionDataset`, tức chỉ chặn **WI-1.1**, không chặn WI-0.1/WI-1.3.

> ⚠️ **Ghi nhận sai sót thứ tự khi thực hiện:** WI-0.2 đã được làm **trước** WI-0.1 (xem mtime các file). Hai việc này độc lập (`Phụ thuộc: không`) nên không gây lỗi kỹ thuật, nhưng vi phạm nguyên tắc làm tuần tự. Từ Nhóm 1 trở đi bám đúng thứ tự đánh số.

### ✅ WI-0.2: `core/schema.py` + `core/constants.py`

- **Mục tiêu:** một nguồn sự thật duy nhất cho tên cột/dtype của bảng candidate và cho mọi tham số số học.
- **Đã hiện thực:**
  1. `core/schema.py`: 16 tên cột feature đúng thứ tự 4 nhóm A/B/C/D, cột metadata/nhãn, `VALID_SPLITS`/`UTILITY_TRAINING_SPLITS`, `FORBIDDEN_FEATURE_COLUMNS`, 2 hàm kiểm tra G0, 2 dataclass `PolicyFeatures`/`CandidateRow`.
  2. `core/constants.py`: 3 khối — (A) tham số đã khóa từ bản thảo, (B) lựa chọn kỹ thuật đã chốt, (C) **4 tham số chưa khóa** dùng `__getattr__` (PEP 562) để **raise `NotImplementedError` ngay khi bị truy cập**, không cho phép dùng số đoán mò.
  3. `core/paths.py`: bố cục thư mục dự án + các hàm resolve có validate tại biên.
- **Chi tiết thiết kế đáng lưu ý:** các field nhãn của `CandidateRow` để `None` (không phải `0.0`) khi suy luận online — vì `utility = 0.0` là giá trị **hợp lệ thật** trong tình huống (c) mục 6.1 `feature_plan.md` (candidate không khớp GT), nếu mặc định `0.0` sẽ không phân biệt được "không tính" với "tính ra bằng 0".
- **Phụ thuộc:** không.

### ✅ WI-0.3: `core/paths.py` — bố cục thư mục dự án

> **Việc PHÁT SINH, không có trong kế hoạch gốc.** Được tạo giữa chừng khi làm WI-0.1 vì cần định vị checkpoint/dataset mà không hard-code đường dẫn rải rác. Ghi bổ sung vào đây để sổ sách khớp code thực tế.

- **Mục tiêu:** nguồn duy nhất định nghĩa vị trí mọi thứ trên đĩa (gốc dự án, dataset + 3 split, repo V2U4Real, checkpoint, thư mục output), thay cho việc ghép chuỗi đường dẫn ở từng module.
- **Đã hiện thực:** hằng số bố cục + `sequence_lidar_dir()` / `sequence_yaml_dir()` (Ouster-only) + 3 hàm resolve có validate tại biên (`resolve_detector_checkpoint_dir`, `resolve_model_config_path`, `split_dir_for_role`).
- **Nguyên tắc:** hằng số **không** kiểm tra tồn tại lúc import (để test chạy được trên máy chưa có dữ liệu); việc kiểm tra tồn tại dồn vào các hàm `resolve_*` — đúng chuẩn "chỉ validate ở biên".
- **Phụ thuộc:** `core/constants.py` (LIDAR_TYPE).

---

## Nhóm 1 — Detector export & GT extractor ✅ ĐÃ HOÀN THÀNH (4/4)

### ✅ WI-1.0: Chọn & audit sequence list ĐÃ HOÀN THÀNH (12 test pass, đã chạy trên dữ liệu thật)

- **Đã hiện thực:** `data/sequence_manifest.py` (+ `tests/main_code/data/test_sequence_manifest.py`), có CLI: `PYTHONPATH=src python3 -m main_code.data.sequence_manifest`.
- **Kết quả chạy thật (11 giây, validate toàn bộ 44.788 file YAML):**

| Vai trò | Số sequence | Số frame dùng được |
|---|---|---|
| `utility_train` | 17 | 5.981 |
| `utility_calibration` | 8 | 2.742 |
| `val_eval` | 9 | 2.474 |
| **Tổng** | **34** | **11.197** |

- **Chất lượng dữ liệu: sạch tuyệt đối** — `pair_rate = 1.0000` ở cả 34 sequence, **0** file YAML lỗi, **0** object ID trùng. Không sequence nào bị loại.
- **Định nghĩa `pair_rate` (LỰA CHỌN KỸ THUẬT):** tỉ lệ timestamp có **đủ 4 thành phần** (point cloud + YAML của cả 2 agent) trên tổng timestamp xuất hiện ở bất kỳ nguồn nào. Chọn "đủ 4" thay vì chỉ xét point cloud vì một hàng dữ liệu huấn luyện cần đồng thời detector (point cloud) và ground truth (YAML) trên cùng frame.
- **Ngưỡng `MINIMUM_PAIR_RATE = 0.95`:** theo tiền lệ công cụ audit cũ của dự án (`tools/audit_v2u4real.py`, mặc định `--minimum-pair-rate 0.95`).
- **Chia 17/8 bằng công thức, không ghi cứng:** `so_hieu_chinh = round(n/3)` — với đúng 25 sequence cho ra 8/17, khớp hai hằng số đã khóa (có `assert` kiểm tra). Dùng công thức để vẫn giữ đúng tỉ lệ ~2:1 nếu về sau có sequence bị loại.
- **Manifest giữ cả sequence bị loại** (cột `role` rỗng) để truy vết được vì sao một sequence không có mặt trong thí nghiệm.

<details>
<summary>Đặc tả gốc (giữ để đối chiếu)</summary>

- **Mục tiêu:** trước khi chạy bất cứ gì tốn tài nguyên (detector, GT), xác định chính xác danh sách sequence của từng nhóm và xác nhận dữ liệu hợp lệ — tương đương CP0 (chọn sequence) + CP1 (audit) trong hướng dẫn, nhưng áp dụng cho **cả `train` lẫn `val`**, không chỉ `val` như đã sót ở lượt trước.
- **Cách làm:**
  1. Liệt kê toàn bộ sequence trong `data/v2u4real_dataset/train` (25) và `data/v2u4real_dataset/val` (9).
  2. Với mỗi sequence, mỗi agent: xác nhận có cả 2 thư mục `ouster/` và `yaml/ouster/`; tính "pair rate" = tỷ lệ timestamp có đủ dữ liệu ở cả 2 agent.
  3. Với mỗi YAML: xác nhận có đủ khóa `lidar_pose` và `vehicles`; đếm object ID trùng trong cùng 1 frame (nếu có → cảnh báo).
  4. Nếu pair rate quá thấp ở sequence nào → loại sequence đó khỏi danh sách, ghi log rõ lý do (không hạ ngưỡng để ép qua, đúng tinh thần mục 6 hướng dẫn tối ưu tài nguyên).
  5. Chia 25 sequence `train` hợp lệ thành `utility_train` (17) / `utility_calibration` (8) theo seed `20260728` (mục 8-điểm-9 `feature_plan.md`); `val` (9 sequence hợp lệ) giữ nguyên làm 1 khối.
  6. Ghi kết quả ra 1 bảng cố định (ví dụ `sequence_manifest.csv`: `sequence_id, role ∈ {utility_train, utility_calibration, val_eval}, pair_rate, n_valid_frames`) — **mọi WI khác từ đây trở đi đọc theo bảng này**, không tự dò lại danh sách sequence.
- **Output:** `sequence_manifest.csv` cố định, dùng xuyên suốt Nhóm 1, 4, 6, 9.
- **Phụ thuộc:** `core/paths.py` (WI-0.3) và `core/constants.py` (WI-0.2) — **đã sửa lại**: bản kế hoạch đầu ghi nhầm "không phụ thuộc, làm đầu tiên trong toàn bộ pipeline", thực tế cần bố cục đường dẫn và `LIDAR_TYPE` từ Nhóm 0. Đây là việc đầu tiên **chạm vào dữ liệu thật**, còn Nhóm 0 là hạ tầng thuần.

</details>

#### ✅ WI-1.1b (việc con phát sinh của WI-1.1): tự viết bản tương đương `LateFusionDataset` — ĐÃ HOÀN THÀNH

> **Việc PHÁT SINH do quyết định thiết kế của người dùng:** thay vì dùng `LateFusionDataset` (đòi module giả `cumm`/`spconv` để qua lệnh import eager trong `pre_processor/__init__.py`), tự viết bản tương đương phần tiền xử lý. **Lợi ích đã kiểm chứng: KHÔNG cần module giả nào cả** — `pcd_utils`, `box_utils`, `x1_to_x2`, `VoxelPostprocessor` đều import sạch khi không có spconv; chỉ package `pre_processor` và `LateFusionDataset` mới vướng.

**Chuỗi tiền xử lý phải tái hiện chính xác** (rút từ `get_item_single_car`, đường suy luận):

```
lidar_np = pcd_to_np(file)                                   # (N, 4) x,y,z,intensity
lidar_np = shuffle_points(lidar_np)                          # ⚠️ NGẪU NHIÊN — xem dưới
T = x1_to_x2(cav_lidar_pose, ego_lidar_pose)                 # ma trận 4x4
lidar_np[:, :3] = project_points_by_matrix_torch(..., T)     # chuyển sang hệ agent 1
lidar_np = mask_points_by_range(lidar_np, cav_lidar_range)   # lọc theo miền
voxel = PillarVoxelizer(lidar_np)                            # WI-1.1a
psm, rm = model({'processed_lidar': {...}})
boxes, scores = post_process(singleton_dict, output)         # ⚠️ ma trận ĐƠN VỊ — xem dưới
```

**Bốn phát hiện khi đọc mã nguồn official (mỗi cái đều có thể làm sai âm thầm):**

1. **`transformation_matrix` ở bước hậu xử lý phải là MA TRẬN ĐƠN VỊ, không phải `T`.** `post_process` có gọi `project_box3d(boxes, transformation_matrix)`, nhìn qua tưởng bị biến đổi hai lần (vì point cloud đã chuyển hệ rồi). Nhưng `collate_batch_test` **ghi đè** nó: `transformation_matrix_torch = torch.from_numpy(np.identity(4)).float()`. Cái `transformation_matrix` lưu ở `get_item_test` là **code chết** trên đường suy luận. Dùng nhầm `T` ở đây sẽ đẩy toàn bộ box của UAV đi sai chỗ.

2. **`shuffle_points` dùng `np.random.permutation` với RNG toàn cục** → suy luận official vốn **không tái lập được**. Việc này ảnh hưởng thật: nó quyết định giữ 32 điểm nào ở các pillar bão hoà (**13,2%** pillar). **Quyết định (LỰA CHỌN KỸ THUẬT):** vẫn xáo trộn nhưng bằng seed xác định theo `(sequence_id, timestamp, agent_id)`. Không bỏ hẳn bước xáo trộn, vì không xáo thì "32 điểm đầu" là 32 điểm liền nhau theo thứ tự quét LiDAR (lệch về một tia/một góc), khác hẳn phân bố ngẫu nhiên mà model đã thấy lúc huấn luyện.

3. **`mask_points_by_range` dùng bất đẳng thức NGHIÊM NGẶT cả hai đầu** (`> min` và `< max`), khác quy ước `>= min` của `PillarVoxelizer`. Vì bước lọc chạy TRƯỚC voxel hoá nên khác biệt này bị vô hiệu — nhưng phải giữ đúng bước lọc, không được bỏ và ỷ vào voxelizer.

4. **`augment()` là no-op khi suy luận** (`DataAugmentor.forward` có `if self.train:`), nên bỏ qua an toàn. `mask_ego_points` cũng **đã bị comment** trong code official → điểm trúng xe ego **không** bị loại.

**Kết quả thực hiện:**

- **Đã hiện thực:** `data/frame_preprocessor.py` — `FramePreprocessor` + `DetectedObjects` (+ `tests/main_code/data/test_frame_preprocessor.py`, **10 test pass**).
- **Không cần module giả `cumm`/`spconv`** — đúng như kỳ vọng của phương án (b).
- **Phát hiện thêm khi chạy (không có trong tài liệu nào):** `GT_RANGE` **không nằm trong file YAML của checkpoint**; `opencood/data_utils/datasets/__init__.py` bơm vào lúc `build_dataset` và chọn theo `mode`:
  - `train/val` -> `[-100.8, -80, -4, 100.8, 80, 4]`
  - `test/predict/inference` -> `[-15, -80, -4, 100, 80, 4]` (**x chỉ từ -15 m**)

  Thiếu khoá này thì `post_process` ném `KeyError: 'GT_RANGE'`. Đã đưa cả hai vào `core/constants.py`, **mặc định dùng bản TEST** vì ta luôn ở chế độ suy luận — cũng khớp đúng `evaluation_range_xy` trong `configs/resource_optimized.yaml` của dự án. Có thể đổi qua tham số `gt_range`.
- **Kiểm chứng quyết định trên frame thật** (`val/2025-07-17-16-12_7`, 6 xe trong ground truth):

| Agent | Hộp phát hiện (x, y) | Điểm | GT gần nhất | Sai lệch |
|---|---|---|---|---|
| Xe | (28.6, 2.1) | 0.478 | id=4 (28.6, 2.0) | **0,1 m** |
| Xe | (0.8, 0.1) | 0.386 | id=1 (1.1, 0.1) | 0,3 m |
| **UAV** | (1.4, -0.2) | 0.611 | id=1 (1.1, 0.1) | **0,4 m** |
| **UAV** | (29.2, 2.2) | 0.513 | id=4 (28.6, 2.0) | **0,6 m** |

  Hộp của UAV rơi đúng vị trí ground truth **trong hệ toạ độ agent 1** — bằng chứng trực tiếp rằng phép chuyển hệ, voxel hoá (WI-1.1a) và hậu xử lý đều đúng. UAV sinh 21.911 pillar sau khi chuyển hệ (trước đó là **0**).
- **Ghi chú về test:** khẳng định "mọi hộp phải cách GT dưới 5 m" ban đầu **báo đỏ** ở một hộp điểm 0,257 lệch 7,7 m. Đã sửa test thành **chỉ kiểm hộp có điểm >= 0.3** — không phải nới lỏng cho qua, mà vì hộp sát ngưỡng vốn định vị kém là hành vi bình thường của detector; ngược lại nếu sai hệ toạ độ thì hộp điểm cao cũng phải lệch hàng chục mét, nên đây mới là phép kiểm đúng trọng tâm.

- **Phụ thuộc:** WI-0.1, WI-1.1a.

### ✅ WI-1.1: `data/detector_export.py` — chạy detector thật, tạo cache — ĐÃ HOÀN THÀNH

- **Mục tiêu:** sinh box/score/class cho từng frame, từng agent, đã ở hệ tọa độ agent 1, lưu cache dùng lại được (không chạy detector lần 2).
- **Input:** checkpoint đã chuẩn hóa (WI-0.1), danh sách sequence từ `sequence_manifest.csv` (WI-1.0) — chạy cho **cả `train` (25 sequence, phục vụ utility_train/calibration) lẫn `val` (9 sequence, phục vụ đánh giá cuối)**, không chỉ 1 trong 2.
- **Cách làm (pipeline chi tiết):**
  1. Load `hypes` + model qua `data/checkpoint_loader.py` (WI-0.1).
  2. Với mỗi (sequence, frame): đọc point cloud 2 agent, chạy chuỗi tiền xử lý của **WI-1.1b** (chuyển sang hệ agent 1 + voxel hoá).
  3. Chạy model riêng cho từng agent (shared-weights, singleton post-processing — **không** fusion 2 nhánh), lấy box (x,y,z,l,w,h,yaw), score, class.
  4. Ghi cache theo `(sequence_id, timestamp, agent_id)` — định dạng tự chọn (khuyến nghị Parquet, fallback CSV nén), ghi nguyên tử (write tmp rồi rename) để chống hỏng file khi ngắt giữa chừng.
  5. Cho phép resume: nếu frame đã có đủ cache (2 agent) thì bỏ qua.
- **Output:** bảng/cache detection có cột tối thiểu: `sequence_id, frame_id, timestamp, agent_id, x, y, z, length, width, height, yaw, confidence`.

**Kết quả thực hiện:**

- **Đã hiện thực:** `data/detector_export.py` (+ `tests/main_code/data/test_detector_export.py`, **5 test pass**), có CLI với `--resume`, `--max-sequences`, `--max-frames`.
- **Thiết kế cache:** một file Parquet mỗi sequence, ghi **nguyên tử** (ra `.tmp` rồi đổi tên) nên ngắt giữa chừng không để lại cache hỏng. Resume ở mức sequence: mất điện chỉ mất công của sequence đang dở.
- **Không đọc ground truth:** chỉ lấy khoá `lidar_pose` từ YAML (thông tin hình học cảm biến), **không đụng** khoá `vehicles` — không có đường nào để ground truth rò vào cache detector.
- **Đã tách hàm `liet_ke_frame_dung_duoc()`** ra `sequence_manifest.py` dùng chung cho cả audit (WI-1.0) lẫn export, để hai bên không bao giờ lệch tập frame. Có test chốt điều này.
- **Kiểm chứng nội dung cache:** kích thước hộp **dài 4,4–5,2 m · rộng 1,8–2,1 m · cao 1,6–2,3 m** — đúng kích thước ô tô. Đây cũng là phép kiểm ánh xạ cột: `corner_to_center(order='hwl')` trả `[x,y,z,h,w,l,yaw]`, ánh xạ nhầm thì sẽ thấy "dài 2 m" hoặc "cao 5 m". Có test riêng chốt việc này bằng hộp dựng sẵn.
- **Hiệu năng — quyết định CỐ Ý không tối ưu:** đo được nghẽn nằm ở `post_process` của official (57,7% thời gian), do nó giải mã **toàn bộ 100.800 anchor** mỗi frame rồi mới lọc theo điểm. Có thể tăng tốc bằng cách lọc trước rồi mới giải mã, nhưng như vậy là **viết lại hậu xử lý official** — đánh đổi tính đúng đắn vừa kiểm chứng công phu để lấy tốc độ cho một việc **chỉ chạy một lần**. Đã tối ưu phần an toàn (đệm tensor anchor theo thiết bị, tránh copy 2,8 MB lên GPU mỗi lần gọi). Tốc độ cuối: **0,67 s/frame**, tổng ~2 giờ cho 11.197 frame.

**Kết quả chạy thật — 34/34 sequence, 122 phút, không lỗi:**

| Vai trò | Hộp của xe (agent 1) | Hộp của UAV (agent 2) | Tổng |
|---|---|---|---|
| `utility_train` | 13.068 | **9.234** | 22.302 |
| `utility_calibration` | 5.891 | **4.957** | 10.848 |
| `val_eval` | 4.505 | **2.521** | 7.026 |
| **Tổng** | 23.464 | **16.712** | **40.176** |

Cột agent 2 chính là **số mẫu huấn luyện RF tiềm năng**: 9.234 candidate cho fit và 4.957 cho chọn ngưỡng τ — dư sức cho một Random Forest 80 cây.

**Kiểm tra bất biến sau khi chạy (đều đạt):** đủ 34 sequence khớp manifest · đủ 11.197 frame khớp manifest · mọi sequence đều có phát hiện ở **cả hai** agent · điểm tin cậy thấp nhất đúng bằng ngưỡng official 0,200 · kích thước hộp trung vị **4,7 × 2,0 × 1,7 m** (đúng cỡ ô tô) · không có giá trị NaN · cache chỉ **2,7 MB**.

- **Phụ thuộc:** WI-0.1, WI-1.0, WI-1.1a, WI-1.1b.

#### ✅ WI-1.1a (việc con bắt buộc của WI-1.1): tự voxel hoá bằng NumPy — ĐÃ HOÀN THÀNH

Đã kiểm chứng thực tế (không phải phỏng đoán):

- Máy chạy thí nghiệm là **aarch64** (NVIDIA GB10); `pip download spconv` → *"No matching distribution found"* — **spconv không có wheel cho ARM**, đúng như ghi chú sẵn có trong `requirements.txt`. Khuyến nghị "cài spconv/cumm" ở các lượt rà soát trước là **SAI**, đã bãi bỏ.
- Cấu hình checkpoint dùng `preprocess.core_method = SpVoxelPreprocessor`, mà module này import `cumm.tensorview` → chuỗi import `LateFusionDataset` vỡ.
- `voxel_preprocessor.py` (thuần NumPy, có sẵn trong opencood) **KHÔNG thay thế được**: nó chỉ trả `voxel_features` + `voxel_coords`, thiếu `voxel_num_points`, trong khi `PillarVFE.forward` ([pillar_vfe.py:107-112](../../V2U4Real/opencood/models/sub_modules/pillar_vfe.py#L107-L112)) bắt buộc phải có `voxel_num_points` để tính trung bình điểm trong mỗi pillar.

**Vì sao viết lại bằng NumPy là thay thế tương đương, không phải xấp xỉ:** spconv ở đây không tham gia tính toán mạng — model chỉ gồm `PillarVFE` + `PointPillarScatter` + `BaseBEVBackbone`, toàn bộ là tích chập 2D thường của PyTorch. spconv chỉ làm đúng một việc: **gom điểm vào lưới ô**, một phép biến đổi tất định chạy trên CPU (`Point2VoxelCPU3d`).

**Có sẵn tham chiếu:** code cũ `src/thangcode/detector/voxelize.py` (đã xoá khỏi cây làm việc nhưng **còn trong git history**, xem `git show HEAD:src/thangcode/detector/voxelize.py`) đã giải đúng bài này, kèm docstring ghi rõ các quy ước **bắt buộc khớp chính xác nếu không detector cho kết quả rác**:
- toạ độ ô trả về theo thứ tự **`[z, y, x]`** (đảo so với xyz);
- điểm ngoài `coors_range` bị loại;
- mỗi ô giữ tối đa `max_points_per_voxel` điểm, theo thứ tự điểm xuất hiện trong file;
- tổng số ô chặn ở `max_num_voxels`, ưu tiên ô được chạm tới trước.

**Kết quả thực hiện:**

- **Đã hiện thực:** `data/voxelizer.py` — `PillarVoxelizer` + `VoxelizedFrame` (+ `tests/main_code/data/test_voxelizer.py`, **16 test pass**). Đã tham khảo quy ước từ code cũ trong git history rồi **viết lại độc lập**, đúng nguyên tắc chung của dự án.
- **Cải tiến so với bản tham chiếu:** cài **vectorised hoàn toàn** bằng NumPy (bản cũ dùng vòng lặp Python trên từng điểm). Cần thiết vì hàm này chạy trên ~22.400 point cloud ở WI-1.1.
- **Không tự đặt hằng số:** mọi tham số lấy từ config checkpoint qua `PillarVoxelizer.from_hypes()` — xác nhận đọc đúng `voxel_size=[0.4,0.4,8]`, `cav_lidar_range=[-100.8,-80,-4,100.8,80,4]`, `max_points_per_voxel=32`, `max_voxel_test=70000`, `grid_size=[504,400,1]`.
- **Test phủ đủ 4 quy ước** cộng các nhánh biên: point cloud rỗng, toàn bộ ngoài miền, cắt cột dư, tính thuần (không sửa mảng đầu vào), và trường hợp dễ cài sai nhất — *sau khi chạm trần số ô, ô đã nhận vẫn phải tiếp tục nhận thêm điểm* (spconv chỉ bỏ ô mới, không bỏ điểm của ô đã có).
- **Kiểm chứng trên point cloud THẬT** (`val/.../1/ouster/1752740310.8.pcd`, 181.310 điểm):

| Chỉ số | Giá trị |
|---|---|
| Số pillar sinh ra | 10.907 |
| Điểm giữ lại | 105.677 / 181.310 (phần bỏ nằm ngoài miền ±100,8 m, dữ liệu trải tới ±217 m) |
| Thời gian | 39,7 ms/frame → ước tính ~15 phút cho toàn bộ WI-1.1 |
| Bất biến | z luôn = 0 (lưới có 1 lớp) · y ∈ [0,400) · x ∈ [0,504) · 0 ô trùng lặp · `num_points` ∈ [1,32] |

**Kiểm chứng tính đúng đắn — phân tích rủi ro (19 test):**

Rủi ro được tách làm hai loại riêng biệt:

*(a) Bản vectorised có khớp thuật toán đã rút ra không?* — **ĐÃ CHỨNG MINH.** Viết thêm một bản **ngây thơ** (duyệt từng điểm, bám sát từng bước `Point2VoxelCPU3d`, mắt thường kiểm được là đúng) rồi so khớp: **trùng khớp byte-for-byte** cả `voxel_coords`, `voxel_num_points` lẫn `voxel_features` trên dữ liệu ngẫu nhiên mật độ cao (ép bão hoà 32 điểm), nhánh vượt `max_num_voxels`, và point cloud LiDAR **thật**. Đã đưa vào test thường trực để chống hồi quy.

*(b) Thuật toán rút ra có đúng ngữ nghĩa spconv không?* — **rủi ro đã bị thu hẹp mạnh**, nhờ một phát hiện khi đọc mã nguồn: `PFNLayer.forward` gộp điểm trong pillar bằng `torch.max(x, dim=1)` (**max-pooling**), còn `PointPillarScatter` phân bố pillar theo `coords`. Hệ quả:

| Quy ước | Có ảnh hưởng kết quả model không? |
|---|---|
| 1. Thứ tự `[z,y,x]` của coords | **CÓ** — sai là scatter sai vị trí. Đã xác nhận trực tiếp trong `PillarVFE.forward` + comment "zyx order" ở `PointPillarScatter`. |
| 2. Lọc điểm ngoài `coors_range` | **CÓ** — quyết định pillar nào tồn tại. |
| 3. Thứ tự điểm *trong* một pillar | **KHÔNG** — max-pool bất biến với thứ tự. Chỉ ảnh hưởng khi phải cắt bớt (xem dưới). |
| 4. Thứ tự đánh số pillar | **KHÔNG** — scatter theo coords, không theo thứ tự. Chỉ ảnh hưởng khi vượt `max_num_voxels`. |

**✅ RỦI RO CUỐI CÙNG ĐÃ ĐƯỢC ĐO VÀ ĐÓNG LẠI.** Điểm chưa chứng minh được bằng đối chiếu trực tiếp là "pillar bão hoà thì giữ 32 điểm nào". Thay vì phỏng đoán, đã **đo độ nhạy**: chạy lại cùng frame với thứ tự điểm hoàn toàn khác (đổi seed xáo trộn → đổi tập 32 điểm được giữ ở MỌI pillar bão hoà), so kết quả trên 24 lượt chạy agent-frame:

| Chỉ số | Mức thay đổi |
|---|---|
| Số hộp phát hiện | **0** khác biệt |
| Vị trí tâm hộp | trung bình **1 mm**, lớn nhất **1,4 cm** |
| Điểm tin cậy | trung bình 0,0004, lớn nhất 0,0074 |

Nghĩa là: **kể cả nếu quy tắc chọn điểm của ta khác spconv, kết quả cũng chỉ lệch cỡ centimét** — nhỏ hơn hai bậc so với sai số định vị của chính detector (0,3–0,4 m) và nhỏ hơn ba bậc so với gate khớp 5 m. Rủi ro này không còn ý nghĩa thực tế.

**✅ KIỂM CHỨNG CHẤT LƯỢNG TRÊN NHIỀU FRAME** (20 frame, 4 sequence, ngưỡng điểm ≥ 0.3, gate 5 m):

| Agent | GT trong miền | Khớp đúng | Lệch ngoài gate | Sai số định vị |
|---|---|---|---|---|
| Xe (agent 1 — **không** chuyển hệ) | 42 | 22 | 0 (**100%** hộp khớp) | TB 0,33 m · max 0,60 m |
| UAV (agent 2 — **có** chuyển hệ) | 42 | 21 | 1 (95,5% hộp khớp) | TB 0,43 m · max 1,04 m |

**Đây là phép so sánh có đối chứng:** agent 1 dùng ma trận đơn vị (không có rủi ro chuyển hệ), agent 2 dùng phép chuyển hệ đầy đủ. Hai bên cho chất lượng **gần như bằng nhau** — nếu phép chuyển hệ sai thì agent 2 phải tệ hơn hẳn. Đây là bằng chứng trực tiếp rằng phép chuyển hệ đúng.

Ghi chú cũ (đã được đo đạc thay thế): rủi ro từng thu về đúng một điểm — **pillar nào có hơn 32 điểm thì giữ 32 điểm nào**. Đo trên 20 frame thật: **13,2%** pillar bị bão hoà (29.038/219.805) nên điểm này có ảnh hưởng thật. Quy tắc đang dùng (giữ 32 điểm đầu theo thứ tự trong mảng) khớp với vòng lặp tuần tự của spconv — nhưng đây là kết luận từ **đọc thuật toán**, không phải từ chạy đối chiếu, vì spconv không cài được trên ARM. Việc chặn `max_num_voxels` thực tế **không bao giờ kích hoạt** (10.907 pillar ≪ 70.000).

**✅ PHÉP KIỂM CHỨNG DỨT ĐIỂM — ĐÃ CHẠY, ĐẠT.** Không cần đợi tới WI-1.1: đã chạy thẳng checkpoint pretrain (epoch 40) qua `PointPillar.forward` với đầu vào do `PillarVoxelizer` sinh ra, **`spconv` không hề có trong `sys.modules`**. Kết quả trên frame `val/.../1/ouster/1752740310.8.pcd`:

| Hạng mục | Kết quả |
|---|---|
| Đầu ra mạng | `psm (1,2,200,252)`, `rm (1,14,200,252)` — đúng khuôn BEV 2 anchor |
| Điểm tin cậy cao nhất | 0,398 (ngưỡng official `score_threshold = 0.2`) |
| Số ô có điểm > 0,3 | **4** |
| Ground truth frame đó | 5 xe, trong đó **4 xe** nằm trong miền detector |
| Điểm trung bình | 0,0059 — phần lớn lưới là nền, đúng như kỳ vọng |

Số ô tin cậy cao **khớp đúng số xe trong miền**. Nếu voxel hoá sai, đầu ra sẽ là rác (không detection nào, hoặc detection rải khắp lưới) — nên đây là bằng chứng mạnh cho tính đúng của WI-1.1a, không chỉ là bất biến hình thức.

**⚠️ Phát hiện quan trọng cho WI-1.1 (suýt thành bẫy):** point cloud **thô** của agent 2 (UAV) cho ra **0 pillar**, vì UAV bay cao ~38 m nên trong hệ toạ độ riêng của nó mặt đất nằm ở z ≈ −38, ngoài hoàn toàn miền hợp lệ z ∈ [−4, 4]. Đây **không phải lỗi voxelizer** mà đúng là lý do bản thảo mục 3.1 nhấn mạnh `LateFusionDataset` **chuyển point cloud sang hệ agent 1 TRƯỚC** khi tiền xử lý. WI-1.1 bắt buộc phải áp phép biến đổi pose trước khi voxel hoá; nếu quên, nhánh UAV sẽ im lặng cho ra 0 detection mà không báo lỗi gì.

### ✅ WI-1.2: `data/data_loader.py` — đọc cache thành bảng quan sát — ĐÃ HOÀN THÀNH

- **Mục tiêu:** cung cấp API đơn giản `load_observations(sequence_id) -> DataFrame` cho các module sau dùng, không phải parse cache thô mỗi lần.
- **Cách làm:**
  1. Đọc cache từ WI-1.1, join theo `(sequence_id, timestamp)` để ghép agent 1 (vehicle) và agent 2 (UAV) cùng frame.
  2. Sắp xếp theo `frame_id` tăng dần trong mỗi sequence (bắt buộc cho tracker chạy tuần tự).
  3. Validate: không có frame nào thiếu hẳn 1 trong 2 agent (nếu thiếu → log rõ, không âm thầm bỏ qua).
- **Output:** DataFrame quan sát, tách được theo `agent_id == 1` (vehicle) / `agent_id == 2` (UAV candidate).
- **Phụ thuộc:** WI-1.1.

**Kết quả thực hiện:**

- **Đã hiện thực:** `data/data_loader.py` — `DetectionCache` + `FrameObservations` + `load_observations()` (+ `tests/main_code/data/test_data_loader.py`, **12 test pass**).
- **⚠️ Bẫy quan trọng đã phát hiện và xử lý — frame rỗng.** Cache chỉ chứa các dòng hộp, nên frame mà detector không phát hiện được gì sẽ **không có dòng nào**. Đo trên dữ liệu thật: **2.066 frame (18,5%) không có hộp nào của UAV**. Nếu duyệt theo dữ liệu trong cache thì những frame này bị bỏ qua, khiến đồng hồ của bộ bám chạy sai (`track_age` và `time_since_external_update` không tăng đủ, tracker không được dự đoán tiến lên) — sai lệch âm thầm, không có dấu hiệu gì để phát hiện ở bước sau.

  **Cách xử lý:** `iter_frames` duyệt theo **danh sách frame đầy đủ** lấy từ `liet_ke_frame_dung_duoc` — đúng hàm mà WI-1.1 đã dùng khi export, nên `frame_id` khớp tuyệt đối. Có test riêng khẳng định phải **tồn tại** frame UAV rỗng và nó vẫn được trả về.
- **Kiểm chứng trên toàn bộ dữ liệu thật:** duyệt hết 34 sequence cho ra đúng **11.197 frame** và **16.712 UAV candidate** — khớp chính xác con số của WI-1.1. Kiểm tra toàn vẹn: **34/34 sequence nguyên vẹn**.
- **Không phụ thuộc opencood/GPU:** module chỉ đọc Parquet, nên toàn bộ Nhóm 2-8 chạy được trên máy không có môi trường detector.

**Truy nguyên nguyên nhân 18,5% frame UAV rỗng (đã điều tra, KHÔNG phải lỗi pipeline):**

Phân bố rất lệch giữa các sequence — 9/34 sequence không có frame rỗng nào, 5/34 lại rỗng trên 50%. Điều tra sequence rỗng nhiều nhất (`2025-07-17-17-42_2`, 75%):

| | Frame UAV rỗng | Frame UAV có hộp |
|---|---|---|
| Điểm UAV sau lọc miền | ~60.000 (65% giữ lại) | ~55.000 (60% giữ lại) |
| Khoảng cách UAV–xe | **68 m** | **57 m** |
| Số xe trong ground truth | 1 | 1 |
| **Điểm tin cậy cao nhất** | **0,09–0,17** | **0,20–0,26** |

**Kết luận:** phép chuyển hệ hoàn toàn bình thường (điểm giữ lại như nhau ở cả hai nhóm), model vẫn cho tín hiệu (0,09–0,17 chứ không phải 0). Vấn đề chỉ là **điểm tin cậy nằm sát dưới ngưỡng official 0,20** — UAV bay xa hơn (68 m thay vì 57 m) nên xe hiện ra thưa điểm hơn, điểm tụt xuống dưới ngưỡng. Đây là giới hạn thật của detector ở cự ly xa, không phải lỗi cài đặt.

**Ý nghĩa cho bài toán:** 18,5% frame đơn giản là **không có gì để gửi** — không phát sinh quyết định truyền tin nào. Con số này cần nêu khi báo cáo, vì nó là mẫu số thực tế của bài toán (chỉ 81,5% frame có candidate để cân nhắc).

### ✅ WI-1.3: `data/gt_extractor.py` — trích ground truth từ YAML — ĐÃ HOÀN THÀNH

- **Mục tiêu:** bảng GT theo `(sequence_id, frame_id, object_id) -> (x, y, z, l, w, h, yaw)`, dùng chung cho mọi sequence có YAML — cả `train` (utility_train/calibration, phục vụ WI-4.1) lẫn `val` (phục vụ WI-9.1 đánh giá cuối). `test` không có YAML nên không gọi hàm này.
- **Cách làm:**
  1. Với mỗi sequence trong `sequence_manifest.csv` (WI-1.0), mỗi timestamp: đọc YAML agent 1 và agent 2 (`opencood.hypes_yaml.yaml_utils.load_yaml`).
  2. Gọi `generate_object_center`/logic tương đương từ `opencood.data_utils.post_processor.base_postprocessor` để lấy object đã lọc class + chiếu vào hệ tọa độ tham chiếu (agent 1).
  3. Gộp object của 2 agent theo `object_id` (nếu trùng ID giữa 2 agent, ưu tiên agent 1 — theo logic `_merge_ground_truth` đã tham khảo ở lượt trước, nhưng viết lại độc lập).
  4. Không tính vận tốc GT nếu bản thảo không yêu cầu (chỉ cần vị trí `p^{gt}` cho nhãn — xem mục 6 `feature_plan.md`).
- **Output:** bảng GT dùng cho WI-4.1 (offline matching, trên train) và WI-9.1 (đánh giá, trên val).
- **Phụ thuộc:** WI-0.1 (dùng chung cách load yaml/opencood), WI-1.0.

**Kết quả thực hiện:**

- **Đã hiện thực:** `data/gt_extractor.py` (+ `tests/main_code/data/test_gt_extractor.py`, **8 test pass**), có CLI. Chạy 34 sequence hết **39 giây**.
- **Kết quả:** **40.033 hộp ground truth**, 141 object khác nhau, kích thước trung vị **4,7 × 2,0 × 1,7 m** (trùng khớp kích thước trung vị của detection — dấu hiệu tốt).

| Vai trò | Hộp ground truth | Xe phát hiện | UAV phát hiện |
|---|---|---|---|
| `utility_train` | 22.862 | 13.068 | 9.234 |
| `utility_calibration` | 10.042 | 5.891 | 4.957 |
| `val_eval` | 7.129 | 4.505 | 2.521 |

**Ba điểm phải làm đúng (đã kiểm chứng trên dữ liệu thật):**

1. **Toạ độ nằm ở hệ riêng của từng agent.** Cùng xe `id=1`: (1,1 · 0,1) trong YAML của xe nhưng (-18,1 · -5,2) trong YAML của UAV — lệch ~20 m. Phải gọi `generate_object_center` **riêng từng agent với ma trận của chính agent đó**; gọi một lần cho cả hai sẽ chiếu nhầm hệ. Test khẳng định xe của agent 1 lệch **< 0,01 m** so với YAML gốc.
2. **Phải gộp chú thích hai agent.** Xe thấy `{1,2,4,16,19,20}`, UAV thấy `{1,4,20,49}` — chiếc `49` **chỉ UAV chú thích**. Gộp theo `object_id` (là ID toàn cục), ưu tiên bản của agent 1 khi trùng vì nó không qua phép chuyển hệ nào.
3. **Lọc theo miền xét cả 8 góc, không chỉ tâm.** Xe `id=16` tâm ở x=98,8 (trong giới hạn 100) nhưng góc xa nhất tới x=104,5 nên bị loại — đúng hành vi official.

**🔴 SỬA MỘT KẾT LUẬN SAI TRƯỚC ĐÓ (quan trọng):** ở WI-1.1b tôi từng ghi nhận một detection của UAV "lệch 7,7 m so với ground truth" và đã **nới lỏng test** (chỉ kiểm hộp có điểm ≥ 0,3) vì cho rằng hộp điểm thấp định vị kém. **Kết luận đó SAI.** Detection ấy nằm ở (17,2 · 52,7), và xe `id=49` — chiếc mà chỉ UAV chú thích — ở (17,5 · 52,6): **chỉ cách 0,3 m**. Detection đúng ngay từ đầu; **ground truth của tôi khi đó mới là cái thiếu**, vì chỉ lấy từ YAML của agent 1.

Đã sửa lại test của WI-1.1b: dùng ground truth đã gộp và **khôi phục khẳng định chặt** — *mọi* hộp phát hiện (không riêng hộp điểm cao) đều phải nằm trong 5 m của một xe thật. Test này **pass**. Bài học: khi một phép kiểm báo đỏ, phải nghi ngờ cả **thước đo** chứ không chỉ đối tượng bị đo.

---

## Nhóm 2 — Receiver tracker

### ✅ WI-2.1: Cấu trúc trạng thái track + predict constant-velocity — ĐÃ HOÀN THÀNH

- **Mục tiêu:** class/hàm biểu diễn 1 track: `x̂` (4,), `P` (4×4), `id`, `age`, `frames_since_external_update`.
- **Cách làm:**
  1. Định nghĩa `F` (ma trận CV, `Δt=0.1s`) theo eq. 3 bản thảo.
  2. Định nghĩa `Q` (nhiễu quá trình) — dùng giá trị đã "khóa" ở bước riêng (xem mục 8, điểm 1 `feature_plan.md`; phải chọn số cụ thể trước khi code, ghi rõ là giả định kỹ thuật).
  3. Viết hàm `predict(track) -> track` cập nhật `x̂⁻ = F x̂`, `P⁻ = F P Fᵀ + Q`.
- **Output:** hàm predict thuần (không side-effect ngoài ý muốn), có unit test với input/output số cụ thể.
- **Phụ thuộc:** WI-0.2.

**Kết quả thực hiện:**

- **Đã hiện thực:** `tracking/receiver_tracker.py` — dataclass `Track` (bất biến) + `ma_tran_chuyen_trang_thai` (F) + `ma_tran_nhieu_qua_trinh` (Q) + `hiep_phuong_sai_khoi_tao` (P0) + `du_doan`/`du_doan_tat_ca` (+ `tests/main_code/tracking/test_receiver_tracker.py`, **16 test pass**).

**🔑 Đã KHÓA 3 tham số bằng cách ĐO TỪ CHÍNH DỮ LIỆU, không phỏng đoán:**

Bản thảo nêu mô hình white-acceleration (eq. 3) nhưng không cho số. Thay vì chọn theo cảm tính, đo trên 40.033 hộp ground truth (141 object) vừa trích ở WI-1.3:

| Đại lượng | Trung vị | 68% (≈1σ) | 90% | 99,9% |
|---|---|---|---|---|
| Tốc độ | 4,2 m/s (15 km/h) | — | 11,2 m/s | **33 m/s (119 km/h)** |
| Gia tốc (sau làm trơn) | 0,93 m/s² | **1,50 m/s²** | 3,64 m/s² | — |

⚠️ **Bước làm trơn là bắt buộc:** sai phân trực tiếp trên vị trí có nhiễu cho gia tốc trung vị **12,9 m/s²** — vô lý với xe thật (1–3 m/s²), tức gần như toàn nhiễu. Lấy sai phân hai lần khuếch đại nhiễu vị trí lên ~100 lần ở `dt = 0,1 s`. Sau khi làm trơn bằng cửa sổ 5 frame (0,5 s), con số về đúng dải hợp lý. Tốc độ tối đa đo thô cũng cho 2410 km/h (lỗi chú thích), sau làm trơn còn 119 km/h.

Kết quả khóa: `PROCESS_NOISE_ACCEL_STD = 1.5` (phân vị 68% của gia tốc), `INITIAL_POSITION_STD = 2.0` (giữa dải bất định detector 0,25–2,5 m mà bản thảo khai báo), `INITIAL_VELOCITY_STD = 15.0` (±2σ phủ trọn dải tốc độ quan sát được).

**Chi tiết thiết kế:**
- **Q giữ số hạng chéo** `dt³/2` (tương quan vị trí–vận tốc). Dùng Q chéo cho tiện sẽ khiến bộ lọc đánh giá sai độ bất định; có test riêng khẳng định `Q[0,2] > 0`.
- **P0 vận tốc lớn hơn vị trí 56 lần** (15² vs 2²) — cố ý: lúc sinh track từ một lần phát hiện duy nhất, ta biết vị trí khá rõ nhưng **chưa biết gì về vận tốc**.
- **`frames_since_external_update` KHÔNG reset khi xe tự cập nhật** — chỉ reset khi nhận tin từ UAV. Đây là điểm mấu chốt của feature 5 (đo độ "cũ" của thông tin hợp tác), rất dễ cài nhầm.
- **Mọi hàm là hàm thuần**, trả về `Track` mới. Có test khẳng định `du_doan` không sửa track đầu vào — điều kiện để cập nhật giả định ở WI-4.3 không làm hỏng tracker thật.
- Còn 2 tham số chưa khóa (`INNOVATION_NORM_BOUND`, `NIS_BOUND`) sẽ chốt ở Nhóm 3; `NIS_BOUND` dự kiến **suy ra** từ hai hằng số khác thay vì thành tham số tự do.

### ✅ WI-2.2: Đo lường & hiệp phương sai đo (R) — ĐÃ HOÀN THÀNH

> ### 🔴 CẢNH BÁO CHO NHÓM 3 — phát hiện khi rà soát đóng Nhóm 2
>
> `Measurement` có **hai** đại lượng độ lệch chuẩn vận tốc, và chúng **khác nhau ở 9,44% số dòng**. Lấy nhầm sẽ hỏng dữ liệu huấn luyện mà không có test nào ở tầng trên phát hiện được.
>
> | Thuộc tính | Giá trị khi `velocity_known` | Giá trị khi **CHƯA** biết vận tốc | Dùng ở đâu |
> |---|---|---|---|
> | `sigma_vel` | `max{0,5; σ_p}` | **15,0 m/s** (đã nới rộng) | **CHỈ** cho `R` của bộ lọc Kalman |
> | `sigma_vel_ban_thao` | `max{0,5; σ_p}` | `max{0,5; σ_p}` | **Feature 10** và trường 8 bit của gói tin (Bảng 3) |
>
> **Vì sao có hai giá trị:** việc nới `σ_v` lên 15 m/s là **đúng cho bộ lọc** — lần đầu thấy một vật thể, ta chưa lấy được sai phân nên vận tốc trong `z` chỉ là số 0 tạm; khai báo sai số 0,5 m/s quanh số 0 đó sẽ khiến bộ lọc **tin chắc rằng xe đang đứng yên**. Nhưng nó **sai cho đặc trưng**, vì bản thảo mục 3.2 khoá cứng `σ_v = max{0,5; σ_p}` và đó chính là đại lượng bên gửi đóng gói rồi truyền đi — bên nhận không hề quan sát được con số 15 kia.
>
> **Quy mô đã đo trên toàn bộ dữ liệu thật:** 1.578/16.712 UAV candidate (**9,44%**) chưa biết vận tốc. Nếu dùng nhầm `sigma_vel`, feature 10 sẽ mang giá trị **15,0** thay vì trung vị 1,35 — trung bình cột nhảy từ 1,40 lên 2,64, chặn trên từ 2,0 lên 15,0. Random Forest chia theo ngưỡng nên sẽ lập tức học được một **biến ẩn** ("vật thể vừa mới xuất hiện") mà bản thảo không đưa vào bộ 16 đặc trưng. Đó là rò rỉ thông tin ngoài đặc tả, không phải rò rỉ ground truth (G0 vẫn nguyên vẹn), nhưng vẫn làm kết quả không còn tái lập được từ bản thảo.
>
> Đã chốt bằng 3 test trong `test_measurement.py` (`test_sigma_vel_ban_thao_*`, `test_sigma_pos_luon_dung_cong_thuc_ban_thao`). Cả docstring của `sigma_vel` cũng đã ghi cảnh báo tại chỗ.
>
> `sigma_pos` **không** có vấn đề này: nhánh chưa biết vận tốc không đụng tới thành phần vị trí, nên feature 9 dùng thẳng `sigma_pos` là an toàn.

- **Mục tiêu:** từ 1 candidate detection (x, y, vx, vy, confidence) tạo `z` và `R`.
- **Cách làm:**
  1. `σ_p = max(0.25, 2.5*(1-c))`, `σ_v = max(0.5, σ_p)` (đúng công thức đã khóa, mục 5 nhóm C `feature_plan.md`).
  2. `R = diag([σ_p², σ_p², σ_v², σ_v²])`.
  3. Vận tốc candidate: nếu detector không xuất `vx, vy` trực tiếp, cần quyết định cách suy ra (finite difference giữa 2 frame liên tiếp cùng track sender, theo cách rba_v2u đã làm — chỉ tham khảo logic, không copy) — ghi rõ đây là lựa chọn kỹ thuật.
- **Output:** hàm `build_measurement(candidate) -> (z, R)`.
- **Phụ thuộc:** WI-1.2.

**Kết quả thực hiện:**

- **Đã hiện thực:** `tracking/measurement.py` — `do_bat_dinh_sender` (công thức khóa của bản thảo) + dataclass `Measurement` + `tao_do_luong` + `GeometricVelocityTracker` (+ **17 test pass**).

**Vấn đề cốt lõi: detector KHÔNG xuất vận tốc**, nhưng bộ bám cần `z = [x, y, vx, vy]`. Bản thảo mục 8 chỉ đường: *"sender velocities are finite differences of sender-local geometric tracks"* — nên phải tự theo vết hình học cục bộ rồi lấy sai phân.

**Ngưỡng ghép nối 3,0 m — đo từ dữ liệu, và có căng thẳng thật sự:**

| | Giá trị |
|---|---|
| Xe dịch chuyển mỗi frame | 99%: **2,82 m** · 99,9%: 4,36 m |
| Khoảng cách giữa 2 xe khác nhau | 1%: **2,29 m** |

Hai dải **chồng lấn** nên không có ngưỡng hoàn hảo. Chọn 3,0 m, thiên về *thà bỏ sót còn hơn ghép nhầm*: bỏ sót chỉ làm vận tốc ở trạng thái "chưa biết" (có nhánh xử lý riêng), còn ghép nhầm tạo vận tốc rác **mà lại gán độ tin cậy cao**. Cùng lý do đó, dùng **láng giềng gần nhất TƯƠNG HỖ** (hai hộp phải là gần nhất của nhau) thay vì ghép tham lam.

**Điểm bản thảo bỏ ngỏ, đã lấp:** công thức `sigma_v = max{0,5; sigma_p}` ngầm giả định vận tốc LUÔN có. Nhưng lần đầu một xe xuất hiện thì chưa có gì để lấy sai phân. Khi đó đặt `v = 0` nhưng **nới `sigma_v` lên 15 m/s** — khai báo trung thực "chưa biết", thay vì tuyên bố sai số 0,5 m/s quanh một số bịa. Nếu không làm vậy, bộ lọc sẽ tin chắc rằng xe đang **đứng yên**.

**🔴 Kiểm chứng trên detection thật — phát hiện công thức bản thảo LẠC QUAN khoảng 2 lần:**

| Agent | Ước lượng được vận tốc | Sai số vs GT (trung vị) | 90% |
|---|---|---|---|
| Xe | 84,2% | **1,87 m/s** | 4,09 m/s |
| UAV | 91,2% | **1,74 m/s** | 4,61 m/s |

Công thức bản thảo khai báo `sigma_v` chỉ **0,5–2,5 m/s**, trong khi sai số thật là **1,7–1,9 m/s (trung vị)** và tới **4,1–4,6 m/s** ở phân vị 90%. Nguyên nhân dễ hiểu: sai phân một frame trên vị trí có sai số ~0,4 m ở `dt = 0,1 s` tất yếu khuếch đại thành vài m/s.

**Vẫn giữ nguyên công thức `sigma_v` của bản thảo** (nó được khóa tường minh, và chính bản thảo mục 8 đã tự nhận "these uncertainty values are not calibrated"). Ghi lại số đo để khi phân tích kết quả còn biết `R` đang lạc quan cỡ nào.

---

**🔄 RÀ SOÁT ĐỐI CHIẾU VỚI BẢN THAM CHIẾU `src/rba_v2u` — nâng cấp 3 điểm**

Sau khi hoàn thành, đã đọc `src/rba_v2u/tracker.py` để đối chiếu. **Xác nhận công thức `Q` giống hệt nhau** (bên đó viết `σ_a²·(g gᵀ)` với `g = [dt²/2, dt]`, nhân ra đúng bằng dạng tường minh của ta) — một xác nhận độc lập rằng cả hai dùng đúng mô hình chuẩn. Ba điểm đã sửa:

**1. Học từ bản tham chiếu — `frames_since_external_update` khởi tạo bằng mốc "chưa bao giờ".** Trước đó ta khởi tạo bằng 0, khiến track 200 frame **chưa từng** nhận tin UAV cho **cùng giá trị** với track nhận tin cách đây 200 frame — feature 5 mất trắng thông tin. Nay khởi tạo bằng `NEVER_RECEIVED_EXTERNAL_UPDATE = 10_000`, và `khoi_tao_track` có tham số `tu_external` để phân biệt track sinh từ quan sát xe hay từ tin UAV.

**2. Học từ bản tham chiếu — `P0 = max(P0, R)` theo đường chéo.** Detection điểm tin cậy thấp có `σ_p = 2,5 m` lớn hơn `P0` mặc định 2,0 m; khi đó phải theo detection, không được tự tin hơn chính nguồn dữ liệu sinh ra track.

**3. Tốt hơn CẢ HAI bản — sai phân lùi 3 frame.** Đo sai số vận tốc so với ground truth trên detection thật:

| Cách tính | Sai số trung vị | 90% | Nhân quả? |
|---|---|---|---|
| Lùi 1 frame (bản đầu của ta) | 1,60 m/s | 4,27 | ✅ |
| **Lùi 3 frame (đang dùng)** | **0,66 m/s** | 1,79 | ✅ |
| Lùi 5 frame | 0,51 m/s | 1,34 | ✅ |
| Trung tâm (`np.gradient`, bản tham chiếu) | 0,91 m/s | 2,47 | ❌ dùng frame tương lai |

Sai phân **trung tâm** của bản tham chiếu mượt hơn lùi-1-frame, nhưng phải đọc vị trí ở frame **tương lai** — một UAV đang bay không thể biết trước, nên dùng nó là lạc quan hoá kết quả. **Lùi 3 frame vừa nhân quả vừa chính xác hơn cả trung tâm**, nên là phương án tốt nhất trong ba cách. Lùi 5 frame chính xác hơn chút nhưng độ trễ 0,5 s và mất 22% mẫu ghép được.

Thiết kế dùng **tối đa lịch sử sẵn có**: vật thể mới thấy 1 lần vẫn có vận tốc (khoảng ngắn, nhiễu hơn), sống lâu thì khoảng tự nới tới 3 frame — nhờ vậy không mất độ phủ.

**Kết quả sau nâng cấp, đo lại trên dữ liệu thật:**

| Agent | Ước lượng được | Sai số trung vị | 90% |
|---|---|---|---|
| Xe | 84,2% | **0,72 m/s** (trước 1,87) | 2,02 |
| UAV | 91,2% | **0,78 m/s** (trước 1,74) | 2,45 |

Sai số giảm **~2,4 lần** mà độ phủ giữ nguyên. Đáng chú ý: sai số 0,72–0,78 m/s giờ đã **nằm trong dải `σ_v` mà bản thảo khai báo** (0,5–2,5 m/s), tức `R` không còn lạc quan như trước nữa.

### ✅ WI-2.3: Association vehicle (Hungarian) — ĐÃ HOÀN THÀNH

- **Mục tiêu:** gán quan sát agent 1 (vehicle) vào track receiver đang có.
- **Cách làm:**
  1. Ma trận chi phí = khoảng cách Euclid tâm giữa mỗi track (đã predict) và mỗi quan sát vehicle.
  2. Giải Hungarian (`scipy.optimize.linear_sum_assignment`).
  3. Track không có gán → giữ nguyên (chỉ predict); quan sát không có track → sinh track mới (age=0, `P0` khởi tạo — cùng giá trị đã khóa ở WI-2.1).
- **Output:** hàm ghép nối thuần (xem điểm lệch bên dưới).
- **Phụ thuộc:** WI-2.1, WI-2.2.

**Kết quả thực hiện:**

- **Đã hiện thực:** `tracking/association.py` — `ma_tran_chi_phi` + `ghep_hungarian` + dataclass `KetQuaGhepNoi` (+ **14 test pass**).

**⚠️ ĐIỂM LỆCH KẾ HOẠCH (có chủ đích):** kế hoạch gốc ghi output là `associate_and_update_vehicle(...) -> tracks`, tức **gộp** ghép nối với cập nhật Kalman — giống cách bản tham chiếu `src/rba_v2u` làm (viết thẳng `K = P @ inv(P + R)` trong vòng lặp ghép). **Đã tách rời**: WI-2.3 chỉ trả lời "quan sát nào thuộc track nào", phép cập nhật để WI-2.6.

Lý do: bản thảo mục 4.2 yêu cầu cập nhật giả định (counterfactual) phải dùng **đúng phép cập nhật** như cập nhật thật. Nếu công thức Kalman nằm lẫn trong vòng lặp ghép nối thì nhánh giả định (WI-4.3) buộc phải chép lại — hai bản chép rất dễ trôi lệch theo thời gian, mà sai lệch đó lại làm hỏng **chính nhãn huấn luyện**. Tách rời cũng khiến kế hoạch không còn mâu thuẫn thứ tự (WI-2.3 không còn phụ thuộc ngược vào WI-2.6).

**Thiết kế theo bản tham chiếu (đã đối chiếu, quy tắc 11):**
- **Hungarian trên toàn ma trận rồi mới áp ngưỡng**, không phải đặt chi phí vô cực trước — làm ngược lại thì `scipy` không xử lý được khi không tồn tại phép gán hợp lệ nào.
- Chi phí là **khoảng cách Euclid tâm**, không đưa vận tốc vào (bản thảo mục 3.2 ghi rõ "Euclidean center distance"; vận tốc khác đơn vị và độ tin cậy thấp hơn nhiều — xem WI-2.2). Có test riêng khẳng định vận tốc không ảnh hưởng chi phí.

**Bất biến quan trọng có test bảo vệ:** mỗi track và mỗi quan sát xuất hiện **đúng một lần** (trong cặp ghép hoặc nhóm không ghép). Vỡ bất biến này nghĩa là có track bị cập nhật hai lần hoặc quan sát bị bỏ quên — hỏng bộ bám mà không có dấu hiệu gì để phát hiện. Test chạy 50 kịch bản ngẫu nhiên để chốt.

**Kiểm chứng trên dữ liệu thật (6 sequence, 1.620 frame, 5.404 quan sát của xe):**

| Chỉ số | Giá trị |
|---|---|
| Ghép được với track có sẵn | 4.463 (**82,6%**) |
| Sinh track mới | 941 (17,4%) |
| Khoảng cách cặp ghép | trung vị **1,21 m** · 90% 4,16 m · max **5,00 m** (đúng bằng ngưỡng) |

Con số "track bị bỏ lỡ" cao trong phép thử này là **do pipeline chưa đủ**: chưa có WI-2.6 nên track không được cập nhật vị trí, cứ dự đoán trôi đi rồi mất khả năng ghép. Sẽ giảm mạnh sau khi có bước cập nhật.

> **Đã kiểm chứng lại sau WI-2.6** (cùng 6 sequence, nay có bước cập nhật): số track sinh ra giảm từ **865 xuống 372** — tức hơn một nửa số track cũ chỉ là **mảnh vỡ** của cùng một vật thể bị mất dấu rồi sinh lại. Dự đoán ở trên là đúng.

**🔴 SỬA MỘT KHẲNG ĐỊNH SAI CỦA CHÍNH TÔI (phát hiện khi rà soát lại):**

Bản đầu tôi dùng hằng số `UAV_ASSOCIATION_GATE_METERS` cho ghép nối **xe**, và viết trong test rằng ngưỡng 5 m là *"như bản thảo mục 3.2 khoá"*. **Khẳng định đó SAI.** Đọc lại nguyên văn bản thảo mục 3.2:

> "...processes the vehicle observations through Hungarian association using Euclidean center distance. Unmatched observations spawn tracks. **UAV candidates** are evaluated sequentially and associated to the nearest receiver track **within a 5-m gate**."

Con số 5 m được khoá **chỉ cho ghép nối UAV**. Với ghép nối xe bằng Hungarian, bản thảo **không nêu ngưỡng nào**.

**Đã sửa:** tách thành hằng số riêng `VEHICLE_ASSOCIATION_GATE_METERS`, ghi rõ trong docstring và constants.py rằng đây là **LỰA CHỌN KỸ THUẬT**, không phải số bản thảo khoá. Vẫn giữ giá trị 5,0 vì (a) không có ngưỡng thì Hungarian sẽ gán bừa một track cách 200 m chỉ vì làm tổng chi phí nhỏ nhất, (b) theo tiền lệ bản tham chiếu `src/rba_v2u` vốn dùng chung `association_threshold_m = 5.0` cho cả hai loại.

Thêm test `test_hai_nguong_ghep_noi_la_hai_hang_so_TACH_BIET` để chốt: hai ngưỡng phải tách biệt dù hiện cùng giá trị — sau này ai muốn chỉnh ngưỡng của xe (bản thảo không ràng buộc) phải sửa được mà không đụng tới ngưỡng UAV (bản thảo khoá cứng).

**Bài học:** khi ghi "theo bản thảo mục X" thì phải **mở lại đúng câu đó** để kiểm, không viết theo trí nhớ. Đây là lần thứ hai tôi mắc lỗi kiểu này (lần trước: kết luận sai về detection lệch 7,7 m do ground truth chưa đầy đủ).

### ✅ WI-2.4: Association UAV candidate (nearest-in-gate 5m) — ĐÃ HOÀN THÀNH

- **Mục tiêu:** với mỗi UAV candidate, tìm track gần nhất trong bán kính 5m (tuần tự, không Hungarian — đúng bản thảo mục 3.2).
- **Cách làm:**
  1. Với từng candidate (theo thứ tự xuất hiện trong frame), tính khoảng cách tới mọi track hiện có (đã update bằng vehicle ở WI-2.3).
  2. Nếu khoảng cách nhỏ nhất ≤ 5m → gán `i(j)`; ngược lại → `i(j) = None` (xử lý theo edge case (a) mục 6.1 `feature_plan.md`).
  3. **Không** update track thật ở bước này (association chỉ để biết `i(j)`, update thật chỉ xảy ra khi policy quyết định gửi — ngoài phạm vi việc tạo dataset).
- **Output:** hàm `ghep_uav_candidate(tracks, position) -> KetQuaGhepUAV`.
- **Phụ thuộc:** WI-2.3.

**Kết quả thực hiện:**

- **Đã hiện thực:** `tracking/uav_association.py` — `ghep_uav_candidate` + `ghep_nhieu_uav_candidate` + dataclass `KetQuaGhepUAV` (+ **12 test pass**).

**Vì sao tuần tự chứ không Hungarian như quan sát xe** — hai bài toán khác bản chất:
- *Quan sát của xe*: xe chắc chắn nhận hết mọi quan sát của chính nó → cần gán tối ưu toàn cục, loại trừ lẫn nhau.
- *UAV candidate*: mỗi cái là **một quyết định truyền tin độc lập**; tại lúc tính đặc trưng ta **chưa biết** cái nào sẽ được gửi, nên không thể gán loại trừ. Hệ quả: hai candidate hoàn toàn có thể cùng trỏ về một track — **hành vi đúng, không phải lỗi**. Đo trên dữ liệu thật: xảy ra 101 lần / 4.399 candidate. Có test chốt hành vi này.

**Hai điểm cải tiến so với bản tham chiếu (đã đối chiếu theo quy tắc 11):**

1. **Không dùng `inf` khi danh sách track rỗng.** Bản tham chiếu trả `float("inf")` rồi phải chặn lại ở tầng feature (`innovation if np.isfinite(innovation) else 50.0`). Ở đây dùng `khoang_cach = None` — chặn ngay từ kiểu dữ liệu, không có đường nào để `inf`/`NaN` lọt vào vector đặc trưng.

2. **Luôn trả khoảng cách kể cả khi ngoài gate.** Bản tham chiếu xử lý **không nhất quán**: không có track nào → chặn ở 50,0; có track nhưng ngoài gate → dùng khoảng cách thật, **không chặn** (đo được tới 69 m trên dữ liệu thật). Bản thảo mục 4.1 nói "a bounded large innovation" cho **mọi** trường hợp không có track hợp lệ. Module này trả khoảng cách thật để **WI-3.7 chặn nhất quán cho cả hai trường hợp** — đúng một chỗ chặn, đúng một quy tắc.

**Kiểm chứng trên dữ liệu thật (6 sequence, 4.399 UAV candidate):**

| Tình huống | Số lượng | Khoảng cách |
|---|---|---|
| Ghép được track `i(j)` | 3.487 (**79,3%**) | trung vị **0,81 m** · 90% 3,96 m |
| Có track nhưng ngoài gate | 912 (20,7%) | trung vị 15,9 m · **max 69 m** |
| Không có track nào | 0 (0,0%) | — |

Cột cuối cho thấy vì sao phải chặn ở WI-3.7: nếu để nguyên 69 m làm giá trị `innovation_norm`, feature này sẽ có đuôi phân bố rất dài, lấn át tín hiệu thật ở dải 0–5 m.

**Ghi chú cho WI-3.7:** bản tham chiếu dùng **50,0 m** làm giá trị chặn `innovation_norm` và **1e6** cho `nis`. Đây là hai mốc tham khảo khi khoá `INNOVATION_NORM_BOUND` (hiện vẫn nằm trong danh sách chưa khoá của `constants.py`).

**⚠️ GHI CHÚ QUAN TRỌNG CHO WI-8.3 (phát hiện khi rà soát lại):** bản thảo mục 4.4 quy định một bước ghép nối **RIÊNG** ở thời điểm giao tin — *"When D_{t,j} = 1, the receiver decodes the object state, **reassociates it geometrically**, and applies a Kalman update."*

Tức trong bài có **hai lần ghép nối UAV khác nhau**:

| Lúc nào | Dùng để làm gì | Thuộc |
|---|---|---|
| Trước khi quyết định gửi | Tính đặc trưng `i(j)` cho Random Forest | **WI-2.4** (module này) |
| Sau khi tin được giao | Chọn track để cập nhật thật | **WI-8.3** |

Hai kết quả **có thể khác nhau** và đó là chủ ý: giữa hai thời điểm, trạng thái tracker đã đổi (candidate khác được giao trước đó trong cùng frame, hoặc gói tin bị trễ nên tới ở frame sau). Dùng lại `i(j)` cũ lúc giao tin là bỏ qua đúng những thay đổi mà bản thảo muốn mô hình hoá. Đã ghi cảnh báo này vào docstring của `uav_association.py`.

### ✅ WI-2.5: Vòng đời track (spawn / tuổi / xóa) — ĐÃ HOÀN THÀNH

- **Mục tiêu:** tăng `age` mỗi frame, tăng `frames_since_external_update` trừ khi track vừa nhận UAV update thật, xóa track sau 8 frame miss liên tiếp.
- **Cách làm:**
  1. Track có bộ đếm `missed_frames`; reset về 0 khi được update (bởi vehicle hoặc UAV thật); tăng 1 khi bị predict mà không match.
  2. `age += 1` mỗi frame tồn tại.
  3. `frames_since_external_update += 1` mỗi frame; reset về 0 chỉ khi có **UAV update thật** (không phải update bằng vehicle) — theo đúng phân biệt ở feature 5, mục 5 nhóm A `feature_plan.md`.
  4. Xóa track khi `missed_frames > 8`.
- **Output:** `danh_dau_da_cap_nhat`, `loai_track_qua_han`, `BoCapPhatIdTrack`.
- **Phụ thuộc:** WI-2.1.

**Kết quả thực hiện:**

- **Đã hiện thực:** `tracking/lifecycle.py` (+ **21 test pass**).

**🔑 ĐIỂM MẤU CHỐT CỦA CẢ BÀI — phân biệt hai kiểu cập nhật:**

| Nguồn cập nhật | `missed_frames` | `frames_since_external_update` |
|---|---|---|
| Quan sát của **xe** | về 0 | **GIỮ NGUYÊN** |
| Tin từ **UAV** | về 0 | về 0 |

Cột phải chính là lý do feature 5 tồn tại: nó đo độ "cũ" của **thông tin hợp tác**, không phải độ cũ của thông tin nói chung. Một track được xe nhìn thấy liên tục nhưng chưa bao giờ nhận tin UAV vẫn phải có giá trị lớn ở cột này — đó đúng là tình huống một tin nhắn UAV mang lại thông tin mới nhất.

Cài nhầm thành "cập nhật nào cũng đặt lại cả hai" sẽ khiến feature 5 luôn xấp xỉ 0 với mọi track mà xe đang nhìn thấy — **xoá sạch tín hiệu** mà RBA-Update cần học, và **không có phép kiểm nào ở bước sau phát hiện ra**. Đã có 2 test riêng chốt hành vi này.

**Chỗ bản thảo mơ hồ, đã chọn theo bản tham chiếu:** "Tracks are removed **after** eight missed frames" — mơ hồ ở đúng một frame (xoá khi `missed == 8` hay `== 9`?). Chọn cách đọc "sống sót qua 8 lần trượt, xoá ở lần thứ 9", tức giữ khi `missed <= 8` — trùng bản tham chiếu `src/rba_v2u` để hai bản cho cùng số track ở mọi frame.

**Kiểm chứng trên dữ liệu thật (6 sequence):**

| Chỉ số | Giá trị |
|---|---|
| Track sinh ra | 865 |
| Track bị xoá | 814 |
| Tuổi khi chết | trung vị **12 frame (1,2 s)** · max 229 frame |
| Track còn sống cuối sequence | 51 — **100% chưa bao giờ nhận tin UAV** |

Con số 100% cuối bảng là **đúng như kỳ vọng**: chưa có WI-8.3 nên chưa có tin nào được giao. Đây cũng là phép kiểm gián tiếp cho thấy `frames_since_external_update` đang giữ đúng mốc "chưa bao giờ" chứ không bị đặt lại nhầm bởi các cập nhật từ xe.

Tuổi khi chết trung vị chỉ 12 frame là do **chưa có WI-2.6**: track không được sửa vị trí nên trôi dần rồi mất khả năng ghép. Sẽ tăng lên đáng kể sau khi có bước cập nhật.

> **Đã đo lại sau WI-2.6** (cùng 6 sequence, nay có bước cập nhật). Kết quả **đúng một nửa** so với dự đoán trên, xin ghi trung thực:
>
> | Chỉ số | Trước (chưa cập nhật) | Sau (có cập nhật) |
> |---|---|---|
> | Track sinh ra | 865 | **372** |
> | Tuổi khi chết — trung vị | 12 frame | **9 frame** |
> | Tuổi khi chết — trung bình | — | **24,9 frame** |
> | Tuổi khi chết — max | 229 frame | **336 frame** |
>
> Trung vị **giảm** chứ không tăng, và đó không phải hồi quy. Giải thích: trước kia mỗi vật thể thật bị vỡ thành nhiều track trung bình dài (chiếm số đông nên kéo trung vị lên). Nay vật thể thật được giữ trong **một** track rất dài (max 336 frame = 33 s), nên phần còn lại của quần thể chủ yếu là track sinh từ phát hiện nhiễu — vốn dĩ sống ngắn. Vì vậy trung vị tụt xuống trong khi trung bình và max đều tăng mạnh. Chỉ số phản ánh đúng chất lượng bám ở đây là **số track sinh ra giảm 2,3 lần**, không phải trung vị tuổi thọ.

### ✅ WI-2.6: Kalman update (dùng chung cho track thật và counterfactual) — ĐÃ HOÀN THÀNH

- **Mục tiêu:** 1 hàm `kalman_update(track, z, R) -> track_mới`, thuần (không sửa track đầu vào), để tái sử dụng cho cả cập nhật vehicle thật (WI-2.3) và cập nhật giả định (WI-4.3).
- **Cách làm:** công thức Kalman chuẩn (Kalman gain `K = P Hᵀ (H P Hᵀ + R)⁻¹`, `x̂ = x̂ + K(z - Hx̂)`, `P = (I - KH)P`), `H` = ma trận quan sát 4×4 đơn vị (vì `z` cùng không gian trạng thái `[x,y,vx,vy]`).
- **Output:** hàm thuần, có unit test kiểm tra tính bất biến (không sửa track đầu vào — quan trọng cho WI-4.3).
- **Phụ thuộc:** WI-2.1, WI-2.2.
- **File:** `src/main_code/tracking/kalman_update.py` · test `tests/main_code/tracking/test_kalman_update.py` (**17 test pass**; toàn bộ `tests/main_code` **203 test pass**).

**API đã triển khai:**

| Hàm | Vai trò |
|---|---|
| `cap_nhat_kalman(track, measurement, tu_external=False)` | Phép cập nhật **duy nhất** của toàn dự án |
| `do_moi_quan_sat(track, measurement)` | Innovation `ν = z − x̂` (bản thảo eq. 5) |
| `nis_day_du(track, measurement)` | NIS 4 chiều — **chỉ để CHẨN ĐOÁN**, ⚠️ KHÔNG phải feature 8 |

**Hai điểm cố ý làm khác bản tham chiếu `src/rba_v2u`** (đã tham khảo trước khi viết, theo quy tắc 11). Bản tham chiếu viết `K = P @ np.linalg.inv(P + R)` rồi `P = (I − K) P`. Cả hai đều đúng đại số; sửa vì lý do **số học**, vì `P` chạy qua hàng trăm frame và trực tiếp sinh ra 3 trong 16 đặc trưng (feature 1, 2, 3):

1. **`np.linalg.solve` thay cho `inv`** — giải hệ `S Kᵀ = Pᵀ` ổn định hơn và rẻ hơn nghịch đảo tường minh.
2. **Dạng Joseph `P' = (I−K)P(I−K)ᵀ + K R Kᵀ`** thay cho `(I−K)P`. Dạng Joseph là **tổng hai dạng toàn phương** nên luôn đối xứng và nửa xác định dương bất kể sai số làm tròn; dạng rút gọn thì không có bảo đảm đó. Đã đo trên dữ liệu thật: **lệch đối xứng lớn nhất = 0,000e+00**, **trị riêng nhỏ nhất toàn cục = 4,70e−02 > 0** trên 21.518 lần cập nhật.

**Cố ý gộp bộ đếm vào phép cập nhật:** hàm gọi luôn `lifecycle.danh_dau_da_cap_nhat` bên trong, để không thể xảy ra lỗi "cập nhật xong mà `missed_frames` vẫn tưởng đang mất dấu". Tham số `tu_external` quyết định có đặt lại `frames_since_external_update` hay không (xem bảng ở WI-2.5).

#### 🔬 Kiểm chứng P0/Q/R trên dữ liệu thật — món nợ từ WI-2.1

Ở WI-2.1 khi khoá `P0` tôi đã ghi là *"sẽ kiểm chứng bằng phép thử NIS khi có bước cập nhật"*. Nay trả nợ. Chạy trọn vòng bám (dự đoán → Hungarian → cập nhật → sinh/xoá) bằng quan sát của **xe** trên **toàn bộ 34 sequence**, 21.518 lần cập nhật.

**(a) NIS — bộ lọc có tự mâu thuẫn không?**

| Chỉ số | Đo được | Lý tưởng (χ², 4 dof) |
|---|---|---|
| NIS trung bình | **0,794** | 4,0 |
| NIS trung vị | 0,134 | 3,36 |
| Tỉ lệ NIS > 9,49 | 1,08% | 5% |

NIS **nhỏ hơn nhiều** so với lý tưởng ⇒ bộ lọc **quá thận trọng**, không hề quá tự tin. Tách theo thành phần để tìm nguyên nhân:

| | Innovation thực tế (trung vị) | Độ lệch **khai báo** (trung vị) | Tỉ lệ |
|---|---|---|---|
| Vị trí | **0,155 m** | `σ_p` = 1,565 m (từ R) | ~10× |
| Vận tốc | 0,534 m/s | `σ_v` = 1,566 m/s (từ R) | ~3× |

**Nguyên nhân nằm ở `R`, không nằm ở phép cập nhật.** `R` dựng từ công thức bản thảo mục 3.2 `σ_p = max{0,25 ; 2,5(1−c)}`. Điểm tin cậy của detector trên bộ này có trung vị chỉ **0,374**, nên công thức trả về `σ_p ≈ 1,57 m` — trong khi detector thực tế ổn định tới **0,155 m** giữa hai frame liên tiếp. Đây **không phải lỗi**: bản thảo mục 8 (hạn chế thứ tư) nói thẳng đây là **proxy**, không phải hiệp phương sai đã hiệu chuẩn. Công thức này bản thảo khoá, **không được sửa**.

**(b) NEES — bộ lọc có ĐÚNG không?** (phép kiểm quyết định, đối chiếu ground truth WI-1.3; ground truth chỉ dùng offline để đo, không đi vào luồng online — không vi phạm G0)

| Chỉ số | Đo được | Lý tưởng (χ², 2 dof) |
|---|---|---|
| Sai số bám thật so với GT | trung vị **0,377 m** | — |
| Độ bất định khai báo từ `P` | trung vị **0,442 m** | — |
| **Tỉ lệ khai báo / thật** | **1,17×** | 1,0 |
| NEES trung bình | 1,088 | 2,0 |
| Tỉ lệ NEES > 5,99 | **2,14%** | 5% |

**Kết luận: `P0` và `Q` được hiệu chuẩn tốt.** `P` khai báo độ bất định 0,442 m trong khi sai số thật là 0,377 m — sai lệch chỉ **17%**, và lệch về **phía an toàn** (thận trọng hơn thực tế). Không có vùng nào bộ lọc quá tự tin: tỉ lệ vượt ngưỡng 95% chỉ là 2,14%, thấp hơn mức 5% cho phép. Đây chính là điều quan trọng nhất, vì `P` sinh trực tiếp ra feature 1 (`tr(P)`), feature 2 (`position_std`) và feature 3 (`velocity_std`).

**(c) Các chỉ số vận hành khác (34 sequence):**

| Chỉ số | Giá trị |
|---|---|
| Số track/frame trung bình | 3,89 |
| Tuổi track — trung vị / trung bình / max | 9 / 22,3 / **777 frame (78 s)** |
| **Tỉ lệ UAV candidate ghép được track trong gate 5 m** | 13.503/16.712 = **80,80%** |
| Innovation vị trí — trung vị / p95 / max | 0,155 / 1,594 / 5,000 m |

Con số 80,80% ở trên là **chốt** (trước đây 79,3% chỉ là cận dưới vì chưa có bước cập nhật). Nghĩa là **19,2% UAV candidate không có track receiver nào trong gate** — đúng nhóm mà bản thảo mục 4.1 quy định phải gán "a bounded large innovation", và là lý do WI-3.7/WI-3.8 buộc phải khoá hai hằng số `INNOVATION_NORM_BOUND` và `NIS_BOUND` (hiện vẫn `NotImplementedError`).

**Điều gì vẫn CHƯA được kiểm chứng ở đây:** phép cập nhật mới chỉ chạy với quan sát của **xe**. Nhánh `tu_external=True` (tin từ UAV) đã có unit test nhưng chưa có dữ liệu thật đi qua — phải đợi WI-8.3. Nhánh cập nhật **giả định** (WI-4.3) cũng vậy.

---

## Nhóm 3 — 16 feature (mỗi feature 1 đầu việc)

Input chung cho cả nhóm: track receiver `i(j)` (hoặc `None`), candidate `j`, kịch bản kênh hiện tại. Công thức xem đúng bảng tương ứng trong `feature_plan.md` mục 5 — ở đây chỉ ghi bước triển khai.

---

### 📊 KIỂM CHỨNG TOÀN NHÓM 3 TRÊN DỮ LIỆU THẬT

Chạy trọn `build_features` cho **16.712 UAV candidate** (toàn bộ 34 sequence, kịch bản kênh mặc định). **0 giá trị NaN/inf.**

| # | Feature | min | trung vị | max | std |
|---|---|---|---|---|---|
| 1 | `receiver_cov_trace` | 0,39 | 0,77 | 746,44 | 192,33 |
| 2 | `position_std` | 0,28 | 0,44 | 12,17 | 1,00 |
| 3 | `velocity_std` | 0,34 | 0,44 | 15,01 | 6,01 |
| 4 | `track_age` | 0 | 44 | 777 | 129,24 |
| 5 | `time_since_external_update` | 10 000 | 10 044 | 10 777 | 129,24 |
| 6 | `receiver_speed` | 0,001 | 5,22 | 11,10 | 1,21 |
| 7 | `innovation_norm` | 0,009 | 0,58 | **50,00** | 9,00 |
| 8 | `nis` | 0,00004 | 0,18 | 420,76 | 45,39 |
| 9 | `candidate_sigma_pos` | 0,70 | 1,35 | 2,00 | 0,31 |
| 10 | `candidate_sigma_vel` | 0,70 | 1,35 | 2,00 | 0,31 |
| 11 | `candidate_confidence` | 0,20 | 0,46 | 0,72 | 0,12 |
| 12 | `sender_receiver_distance` | 35,17 | 50,46 | 101,11 | 6,40 |
| 13 | `snr_db` | 10,0 | 10,0 | 10,0 | **0** |
| 14 | `p_loss` | 0,0 | 0,0 | 0,0 | **0** |
| 15 | `delay_ratio` | 0,1667 | 0,1667 | 0,1667 | **0** |
| 16 | `message_bits_ratio` | 1,0 | 1,0 | 1,0 | **0** |

#### 🔴 PHÁT HIỆN 1: feature 9 và feature 10 TRÙNG NHAU 100%

`candidate_sigma_pos` và `candidate_sigma_vel` **giống hệt nhau ở cả 16.712/16.712 dòng**, tương quan Pearson = 1,000000.

Đây là **hệ quả tất yếu** của công thức bản thảo cộng với dải điểm tin cậy của detector, không phải lỗi cài đặt:

- Bản thảo mục 3.2: `σ_v = max{0,5 ; σ_p}`.
- Điểm tin cậy lớn nhất mà detector sinh ra trên bộ này là **0,7181**, nên `σ_p = 2,5·(1−c) ≥ 0,7048`.
- `0,7048 > 0,5` ⇒ sàn 0,5 **không bao giờ có hiệu lực** ⇒ `σ_v ≡ σ_p`.

Sàn 0,5 chỉ kích hoạt khi `c > 0,8`, mà detector này chưa từng đạt tới. Hệ quả phải nhớ khi đọc kết quả ở Nhóm 10-11:

- **Số đặc trưng thực chất là 15, không phải 16.**
- Random Forest sẽ chia **ngẫu nhiên** giữa hai cột trùng nhau, làm `feature_importance` của mỗi cột bị **chia đôi** một cách giả tạo. Không được diễn giải "feature 9 kém quan trọng" mà không nhắc tới điều này.
- Ablation "(iii) channel features" ở mục 5.4 bản thảo không bị ảnh hưởng, nhưng nếu sau này làm ablation nhóm Sender thì phải bỏ **cả hai** cột cùng lúc mới có ý nghĩa.

**Không sửa công thức** — bản thảo khoá `σ_v = max{0,5; σ_p}`. Ghi nhận và báo cáo trung thực là cách xử lý đúng.

#### 🟡 PHÁT HIỆN 2: chỉ 11/16 cột có phương sai trong bảng huấn luyện

- 4 cột nhóm D có phương sai **đúng bằng 0** — bản thảo mục 5.4 khoá cấu hình huấn luyện là **một điểm duy nhất** (20 ms, p_loss 0, SNR 10 dB), sweep thì *"disabled during pilot development"*. Đã ghi rõ ở docstring `features/channel.py` để sau này thấy `feature_importance ≈ 0` thì biết là đúng thiết kế.
- 1 cột trùng lặp (feature 10).
- ⇒ **11 cột thực sự mang thông tin.**

#### ✅ Hai giá trị chặn hoạt động đúng như thiết kế

| Chặn | Số dòng bị kẹp | Nhận xét |
|---|---|---|
| `INNOVATION_NORM_BOUND` = 50,0 | **73 (0,44%)** | Khớp đúng dự đoán khi khoá hằng số (2,3% của nhóm ngoài gate) |
| `NIS_BOUND` = 615,38 | **0** | Giá trị lớn nhất thực tế là 420,76 — chặn này là **bảo đảm toán học**, không phải phép cắt đang hoạt động. Đúng như mong muốn |

#### ✅ Kiểm tra tỉnh táo khớp với trạng thái hệ thống

`time_since_external_update` có **min = 10 000**, tức **chưa một track nào từng nhận tin UAV**. Đúng như kỳ vọng: WI-8.3 chưa làm nên chưa có gói tin nào được giao. Đây là phép kiểm gián tiếp cho thấy mốc canh và bộ đếm đang hoạt động đúng.

### ✅ WI-3.1: Feature 1 — `tr(P)` — ĐÃ HOÀN THÀNH
- Lấy `P` của track `i(j)` (hoặc `P0` nếu `i(j) is None`, theo edge case mục 6.1). Tính `trace(P)`.
- **File:** `src/main_code/features/receiver_belief.py` · test `tests/main_code/features/test_receiver_belief.py` (**10 test pass**).
- API: `feature_1_receiver_cov_trace(track | None) -> float`, kèm hàm dùng chung `hiep_phuong_sai_hien_hanh(track | None)` để cả feature 1-2-3 xử lý ca biên **giống hệt nhau** (ba nơi tự xử lý riêng là ba cơ hội trôi lệch).
- Hàm dùng chung trả về **bản sao** của `P`, không phải tham chiếu — chặn khả năng một phép tính đặc trưng vô tình ghi đè niềm tin của tracker thật.

**🔀 ĐIỂM LỆCH CÓ CHỦ ĐÍCH so với `src/rba_v2u` (đã tra bản tham chiếu trước khi viết, theo quy tắc 11):**

Ở nhánh không có track, `rba_v2u/tracker.py:108` gán `cov_trace = 2.0 * initial_position_std**2` — chỉ lấy **phần vị trí** của `P0`. Với `P0` của ta con số đó là **8,0**, còn vết đầy đủ là **458,0**. Ta lấy vết đầy đủ, vì ba lý do:

1. Cách của bản tham chiếu **tự mâu thuẫn với chính định nghĩa feature 1**: ở nhánh *có* track, cùng cột đó lấy `np.trace(track.P)` đầy đủ 4×4. Một cột dữ liệu không thể mang hai định nghĩa tuỳ theo dòng.
2. Bản thảo mục 4.1 nói gán *"the initial receiver uncertainty"* — tức `P0`, không nói lấy một khối con của `P0`.
3. Khi không có track, ta **không biết gì** về vận tốc vật thể. Bỏ thành phần vận tốc của `P0` chính là vứt đúng phần bất định lớn nhất và thật nhất.

**Đã đo trên đúng quần thể sẽ vào tập huấn luyện** (16.712 UAV candidate, 34 sequence):

| Nhóm | Tỉ lệ | `tr(P)` |
|---|---|---|
| Có track ghép được | 80,80% | trung vị **0,75** · p99 **498,6** · max 746,4 |
| Không có track | 19,20% | **458,0** (hằng số) |

**2,21% track thật có `tr(P)` vượt 458**, nên hai nhóm **chồng lấn** — feature không suy biến thành biến nhị phân trá hình. Còn giá trị 8,0 của bản tham chiếu rơi vào **giữa** phân bố track thật, tức tín hiệu "bên nhận chưa có track nào ở đây" bị hoà lẫn và mất hẳn. Đã chốt bằng test `test_feature_1_khong_co_track_dung_VET_DAY_DU_cua_P0`.

### ✅ WI-3.2: Feature 2 — `position_std`
- Lấy khối `P[0:2,0:2]`. Áp công thức đã chọn ở mục 8-điểm-2 `feature_plan.md` (`sqrt((P_xx+P_yy)/2)`). Ghi chú rõ đây là lựa chọn kỹ thuật trong docstring.

### ✅ WI-3.3: Feature 3 — `velocity_std`
- Tương tự WI-3.2 nhưng trên `P[2:4,2:4]`.

### ✅ WI-3.4: Feature 4 — `track_age`
- Đọc trực tiếp `track.age` (đơn vị đã chọn ở mục 8-điểm-3, ví dụ frame). Nếu `i(j) is None`: giá trị mặc định cần định nghĩa (ví dụ 0, ghi rõ lý do).

### ✅ WI-3.5: Feature 5 — `time_since_external_update`
- Đọc `track.frames_since_external_update` (WI-2.5). Track mới/không từng nhận UAV update: dùng quy ước đã chọn ở mục 8-điểm-3 `feature_plan.md` (ví dụ = `track_age`).

### ✅ WI-3.6: Feature 6 — `receiver_speed`
- Lấy `(vx, vy)` của **agent 1 (xe)** tại frame hiện tại (không phải của track UAV) — nguồn: pose/velocity ước lượng của receiver, không phải từ track đang associate. `sqrt(vx²+vy²)`.

### ✅ WI-3.7: Feature 7 — `innovation_norm`
- Tính `ν = z - x̂⁻` (WI-2.1 output + candidate measurement WI-2.2), lấy `[νx, νy]`, tính `‖·‖₂`. Nếu `i(j) is None`: dùng giá trị chặn trên đã chọn ở mục 8-điểm-4.

### ✅ WI-3.8: Feature 8 — `nis`
- `‖Δp‖² / (σ_receiver_pos² + σ_candidate_pos²)` — tái sử dụng `Δp` từ WI-3.7, `σ_receiver_pos²` từ WI-3.2 (bình phương lại), `σ_candidate_pos²` từ WI-3.9.

### ✅ WI-3.9: Feature 9 — `candidate_sigma_pos`
- `max(0.25, 2.5*(1-c))` — dùng `Measurement.sigma_pos` (WI-2.2). An toàn: thuộc tính này **không bao giờ** bị nới rộng.

### ✅ WI-3.10: Feature 10 — `candidate_sigma_vel`
- `max(0.5, candidate_sigma_pos)` — phụ thuộc WI-3.9.
- 🔴 **BẮT BUỘC dùng `Measurement.sigma_vel_ban_thao`, TUYỆT ĐỐI KHÔNG dùng `Measurement.sigma_vel`.** Xem cảnh báo dưới đây.

### ✅ WI-3.11: Feature 11 — `candidate_confidence`
- Đọc thẳng `confidence` từ cache detector (WI-1.2), không tính lại.

### ✅ WI-3.12: Feature 12 — `sender_receiver_distance`
- Tính từ transform pose 2 agent (đã có sẵn khi build cache ở WI-1.1, hoặc tính lại từ YAML `lidar_pose`) — chuẩn Euclid phần tịnh tiến, theo lựa chọn ở mục 8-điểm-5.

### ✅ WI-3.13: Feature 13 — `snr_db`
- Đọc trực tiếp từ đối tượng kịch bản kênh (Nhóm 5, WI-5.1) đang active cho frame/run hiện tại.

### ✅ WI-3.14: Feature 14 — `p_loss`
- Tương tự WI-3.13, đọc từ kịch bản kênh.

### ✅ WI-3.15: Feature 15 — `delay_ratio`
- `delay_ms / d_max` (`d_max = 120ms`, theo lựa chọn mục 8-điểm-6), `delay_ms` đọc từ kịch bản kênh.

### ✅ WI-3.16: Feature 16 — `message_bits_ratio`
- Đọc số bit cố định từ cấu hình codec (208 bit / 26 byte), chuẩn hóa theo lựa chọn đã ghi ở mục 5 nhóm D `feature_plan.md`. Lưu ý: gần như hằng số — viết test xác nhận giá trị đúng, không phải test "có phương sai".

### ✅ WI-3.17: `features/feature_builder.py` — gộp 16 feature + xử lý edge case chung
- **Mục tiêu:** 1 hàm `build_features(track_or_none, candidate, channel) -> np.ndarray[16]` gọi tuần tự WI-3.1→3.16, đúng thứ tự cột đã định nghĩa ở `core/schema.py` (WI-0.2).
- **Cách làm:** implement nhánh `if track is None` dùng chung 1 lần (không lặp lại trong từng feature riêng) để áp `P0`/innovation bị chặn cho toàn bộ nhóm A+B liên quan (WI-3.1, 3.2, 3.3, 3.7, 3.8) — tránh 5 chỗ code rời rạc cùng xử lý 1 edge case.
- **Output:** vector 16 phần tử theo đúng thứ tự cột `core/schema.py`.
- **Phụ thuộc:** WI-3.1 → WI-3.16, WI-0.2.

---

## Nhóm 4 — Nhãn utility (counterfactual)

**File:** `labels/gt_matching.py` (WI-4.1) và `labels/utility_label.py` (WI-4.2..4.6) · test `tests/main_code/labels/test_utility_label.py` (**23 test pass**).

---

### 🔴 PHÁT HIỆN LỚN NHẤT CỦA NHÓM 4 — phân bố nhãn lưỡng cực, phải mang tới Nhóm 7 và 10

Đã sinh nhãn thật cho **14.191 candidate** thuộc `utility_train` + `utility_calibration`. Khớp được GT: **92,53%**. Có track receiver: **79,46%**.

| Nhóm con | Số dòng | `u` trung vị | `u` trung bình | Tỉ lệ `u > 0` |
|---|---|---|---|---|
| **CÓ** track receiver | 11.098 (84,5%) | **0,026 m** | 0,095 m | 66,1% |
| **KHÔNG** có track | 2.033 (15,5%) | **9,589 m** | 9,461 m | **100,0%** |

Nhãn của nhóm không có track lớn hơn nhóm còn lại **khoảng 360 lần** ở trung vị, và **100% dương** — hai quần thể gần như **tách rời hoàn toàn**.

**Đây không phải lỗi.** Nó là hệ quả trực tiếp của chính quy định bản thảo: `ell^-` = miss penalty **10 m** khi không có track (mục 4.2), còn `ell^+` = khoảng cách từ hộp candidate tới GT (thường < 0,5 m vì detector khá chính xác), nên `u ≈ 10 − 0,4 ≈ 9,6` gần như luôn luôn.

**Nhưng nó có hệ quả nghiêm trọng cho cách đọc kết quả, phải xử lý ở Nhóm 7 và 10:**

Điều kiện "không có track receiver" **đọc thẳng ra được** từ 4 trong 16 đặc trưng — feature 1 = 458,0 · feature 4 = 0 · feature 5 = 10 000 · feature 7 lớn. Nên Random Forest sẽ học rất tốt một quy tắc gần như tầm thường: *"bên nhận chưa có track ở đây thì gửi"*. Hệ quả:

1. **Spearman ở gate G4 sẽ đẹp vì lý do sai.** Tương quan tổng thể bị 15,5% nhóm tách rời này kéo lên, không phản ánh năng lực xếp hạng trong nhóm khó (84,5% còn lại, nơi `u` chỉ dao động quanh 0,03 m).
2. **BẮT BUỘC báo cáo tách hai nhóm con** ở Nhóm 10-11: Spearman/AUROC riêng cho nhóm CÓ track và nhóm KHÔNG có track. Chỉ báo con số gộp là trình bày gây hiểu nhầm.
3. Nhóm CÓ track mới là nơi luận điểm bài báo được kiểm chứng thật — đó chính là chỗ "receiver belief" phải phân biệt được *"reliable but redundant"* với *"moderately reliable but corrective"* (bản thảo mục 7.1).

Thống kê tổng thể để đối chiếu: `u` trung bình **1,429** nhưng trung vị chỉ **0,034** (lệch 42 lần) · min −1,759 · max 9,994 · 66,05% dương · 7,47% bằng 0 (đúng bằng tỉ lệ không khớp GT) · 26,48% âm · beneficial (`u > 0,02`) **56,45%**.

**Không sửa gì** — cả miss penalty 10 m lẫn quy tắc sinh track đều theo bản thảo. Việc cần làm là báo cáo trung thực và tách nhóm khi đánh giá.

---

### ✅ WI-4.1: `offline_match()` — khớp candidate với GT

- **Mục tiêu:** với 1 candidate, tìm object GT tương ứng (nếu có) từ bảng GT (WI-1.3).
- **Cách làm:** dùng gate khoảng cách hình học (đề xuất 5m, theo mục 6.3 `feature_plan.md` — ghi rõ là suy luận theo ngữ cảnh) giữa vị trí candidate và từng object GT cùng frame; chọn khoảng cách nhỏ nhất trong gate. Không có object nào trong gate → trả `None`.
- **Output:** `gt_position | None`.
- **Phụ thuộc:** WI-1.2, WI-1.3.

### ✅ WI-4.2: Tính `ℓ⁻` (loss trước update)

- **Cách làm:** nếu `i(j)` tồn tại (từ WI-2.4): `ℓ⁻ = ‖p̂⁻_{i(j)} - p_gt‖₂`. Nếu không: `ℓ⁻ = 10.0` (miss penalty, mục 4.2 bản thảo) — **khác** với edge case dùng cho feature (WI-3.7), không nhầm lẫn (đã ghi rõ ở mục 6.1 `feature_plan.md`).
- **Phụ thuộc:** WI-2.4, WI-4.1.

### ✅ WI-4.3: Counterfactual Kalman update (bản sao tracker)

- **Cách làm:**
  1. `tracker_copy = deepcopy(tracker_thật)` — chỉ copy phần cần thiết (track `i(j)` hoặc toàn bộ dict track, tùy cấu trúc dữ liệu).
  2. Gọi lại **đúng hàm** `kalman_update` đã viết ở WI-2.6 (không viết hàm update thứ hai) trên `tracker_copy[i(j)]` với `z, R` từ WI-2.2.
  3. Assert: `tracker_thật` không đổi sau bước này (unit test bắt buộc — đúng ràng buộc mục 6.4 `feature_plan.md`).
- **Phụ thuộc:** WI-2.6.

### ✅ WI-4.4: Tính `ℓ⁺` (loss sau update)

- **Cách làm:** `ℓ⁺ = ‖p̂⁺_{i(j)} - p_gt‖₂` lấy từ `tracker_copy` ở WI-4.3.
- **Phụ thuộc:** WI-4.3.

### ✅ WI-4.5: Tính `u` + xử lý 3 edge case

- **Cách làm:**
  1. Nếu `offline_match` (WI-4.1) trả `None` → `u = 0`, **bỏ qua** WI-4.2–4.4 (không tính `ℓ⁻/ℓ⁺` vô nghĩa).
  2. Ngược lại: `u = ℓ⁻ - ℓ⁺` (WI-4.2, WI-4.4).
  3. Ghi thêm cột phụ `beneficial = 1 if u > 0.02 else 0` (chỉ để chẩn đoán AUROC sau này, không dùng làm target RF).
- **Phụ thuộc:** WI-4.1, WI-4.2, WI-4.4.

### ✅ WI-4.6: `labels/utility_label.py` — gộp toàn bộ WI-4.1→4.5

- **Mục tiêu:** 1 hàm `compute_utility(tracker, candidate, gt_table) -> (loss_before, loss_after, utility)`.
- **Ràng buộc bắt buộc khi code:** hàm này **chỉ được gọi** trong `dataset/candidate_dataset.py` khi `split in {"utility_train", "utility_calibration"}` (Nhóm 6) — tự thân hàm không cần biết về split, nhưng nơi gọi phải giới hạn.
- **Phụ thuộc:** WI-4.1 → WI-4.5.

---

## Nhóm 5 — Channel scenario

### ✅ WI-5.1: `channel/channel_scenario.py`

- **Mục tiêu:** cung cấp `(snr_db, p_loss, delay_ms)` cho 1 frame, theo kịch bản đang active (mặc định hoặc 1 điểm trong sweep).
- **Cách làm:**
  1. Cấu hình mặc định: `snr_db=10.0, p_loss=0.0, delay_ms=20.0, d_max=120.0` (đúng mục 5.4 bản thảo).
  2. Hàm `sweep_scenarios() -> list[(delay_ms, p_loss)]` cho `delay ∈ {0,100,300,500,1000}`, `p_loss ∈ {0,0.1,0.3}` — chỉ dùng khi chạy đánh giá độ nhạy (ngoài phạm vi bảng huấn luyện RF).
- **Output:** object/dataclass đơn giản, không phụ thuộc gì khác.
- **Phụ thuộc:** không.

---

## Nhóm 6 — Candidate dataset (orchestration)

**File:** `dataset/run_signature.py` (WI-6.0) · `dataset/candidate_dataset.py` (WI-6.1) · `dataset/g0_audit.py` (WI-6.2) · `data/agent_state.py` (WI-1.4, bổ sung) · test `tests/main_code/dataset/` (**64 test pass**).

### ✅ Kết quả chạy thật

Bảng candidate: **16.712 hàng × 24 cột** (4 metadata + 16 đặc trưng + 4 nhãn) tại `work/candidate_dataset.parquet`, dựng trong ~40 giây.

| Vai trò | Số hàng | Có nhãn | `u` trung vị |
|---|---|---|---|
| `utility_train` | 9.234 | 9.234 | 0,0364 |
| `utility_calibration` | 4.957 | 4.957 | 0,0297 |
| `val_eval` | 2.521 | **0** | — |

**Đối chiếu chéo:** ba con số này trùng **khít từng chữ số** với hai lần chạy kiểm chứng độc lập trước đó (Nhóm 3 đo 16.712 hàng đặc trưng; Nhóm 4 đo 14.191 nhãn với trung vị 0,0364/0,0297). Pipeline gộp tái lập đúng kết quả của các phần rời — không có sai lệch nào lọt vào khi ghép.

`val_eval` có **0 nhãn** là đúng thiết kế: ràng buộc G0 cấm chạm ground truth ở vai trò đánh giá. Bốn cột nhãn để `None`, không phải 0,0.

### 🔴 Một lỗi tôi tự cài sai rồi tự phép kiểm bắt được

Phép kiểm đầu của WI-6.2 ban đầu tôi viết là *"bảng không được chứa cột nào thuộc `FORBIDDEN_FEATURE_COLUMNS`"*. Chạy lên thì đỏ ngay: bốn cột nhãn (`loss_before`, `loss_after`, `utility`, `beneficial`) **nằm trong** danh sách đó.

Đọc lại mới thấy tôi hiểu sai tên hằng số: `FORBIDDEN_FEATURE_COLUMNS` là *cột không được làm **đặc trưng***, không phải *cột bị cấm khỏi bảng*. Bốn cột nhãn **bắt buộc phải có mặt** — chúng chính là thứ Nhóm 7 sẽ fit. Ranh giới thật nằm ở chỗ khác: chúng không được nằm trong 16 cột `X`.

Đã sửa thành hai phép kiểm tách bạch: (a) vùng đặc trưng không giao với danh sách cấm; (b) bảng không chứa cột ground truth **thô** (`ground_truth_*`, `oracle_gain`). Có test chốt riêng để không ai "sửa lại cho chặt hơn" rồi làm hỏng.

---

### ✅ WI-6.0: Khóa protocol trước khi build (kiểm tra leakage + resume signature)

- **Mục tiêu:** tương đương CP3 trong hướng dẫn — khóa protocol **trước khi** chạy vòng lặp tốn thời gian ở WI-6.1, không phải chỉ phát hiện lỗi sau khi đã build xong.
- **Cách làm:**
  1. Đọc `sequence_manifest.csv` (WI-1.0), assert không có sequence nào xuất hiện ở 2 role khác nhau (`utility_train` ∩ `utility_calibration` ∩ `val_eval` = ∅).
  2. Tính 1 chữ ký (hash) từ: nội dung `sequence_manifest.csv` + cấu hình tham số đã khóa (mục 8 `feature_plan.md`: Q, P0, bound innovation, tỉ lệ 17/8, ...) + version code.
  3. Nếu bảng candidate đầu ra đã tồn tại và chữ ký khớp → cho phép bỏ qua WI-6.1 (resume), không build lại từ đầu; nếu chữ ký khác → build lại toàn bộ (không dùng bảng cũ lẫn tham số mới).
- **Output:** `run_signature.json` (giống tinh thần `CP3_run_signature.json` trong hướng dẫn, nhưng tự viết, không phụ thuộc `tools/build_protocol_tables.py`).
- **Phụ thuộc:** WI-1.0.

### ✅ WI-6.1: `dataset/candidate_dataset.py` — vòng lặp chính

- **Mục tiêu:** hiện thực đúng quy trình mục 7 `feature_plan.md` thành code, sinh bảng candidate.
- **Cách làm:** dùng nguyên văn pseudocode mục 7 `feature_plan.md`, thay từng bước bằng lời gọi hàm đã có: `data_loader` (WI-1.2) → `receiver_tracker.predict/associate/update` (Nhóm 2) → `feature_builder.build_features` (WI-3.17) → `utility_label.compute_utility` (WI-4.6, chỉ khi split hợp lệ) → ghi 1 dòng vào bảng output. Kiểm tra `run_signature.json` (WI-6.0) trước khi chạy để quyết định resume hay build lại.
- **Output:** bảng candidate (Parquet/CSV) đúng cột `core/schema.py`.
- **Phụ thuộc:** WI-6.0, toàn bộ Nhóm 1–5.

### ✅ WI-6.2: Kiểm tra ràng buộc G0 tự động

- **Mục tiêu:** script/test tự động assert bảng candidate ở WI-6.1 không chứa bất kỳ cột nào trong `FORBIDDEN_COLUMNS` (WI-0.2), và không có sequence nào xuất hiện ở cả 2 split khác nhau — chạy lại sau WI-6.1 như một bước xác nhận độc lập, kể cả khi WI-6.0 đã kiểm tra trước.
- **Phụ thuộc:** WI-6.1, WI-0.2.

---

## Nhóm 7 — Random Forest

**File:** `model/utility_model.py` · test `tests/main_code/model/test_utility_model.py` (**21 test pass**). Artefact: `work/utility_model.joblib` + `work/utility_model_report.json`.

### ✅ Kết quả chạy thật

Fit trên 9.234 mẫu `utility_train`; ngưỡng chọn trên 4.957 mẫu `utility_calibration`.

**`tau = 0,088277`** (phân vị 0,7 của **dự đoán**, đúng eq. 8).

| Nhóm | n | Spearman | AUROC | `u` trung vị |
|---|---|---|---|---|
| Tổng thể | 4.957 | 0,4502 | 0,6589 | 0,0297 |
| **CÓ** track receiver | 4.157 | **0,3436** | 0,6573 | 0,0242 |
| **KHÔNG** có track | 800 | 0,4451 | 0,7303 | 9,3994 |

**Gate G4 của bản thảo (Spearman ≥ 0,20 và AUROC ≥ 0,62) ĐẠT ở cả ba nhóm.**

---

### 🔴 PHÁT HIỆN THEN CHỐT: mô hình rừng KHÔNG tốt hơn một đặc trưng thô

So sánh công bằng trên **cùng** tập `utility_calibration` (rừng fit trên tập khác, `innovation_norm` không cần fit gì):

| Nhóm | n | Spearman của **rừng** | Spearman của **`innovation_norm` một mình** |
|---|---|---|---|
| Tổng thể | 4.957 | 0,4502 | **0,4630** |
| **CÓ** track receiver | 4.157 | 0,3436 | **0,3716** |
| KHÔNG có track | 800 | **0,4451** | 0,1408 |

Ở nhóm **CÓ track receiver — đúng nhóm mà luận điểm bài báo cần chứng minh** — một cột thô xếp hạng **tốt hơn** cả mô hình 16 đặc trưng. Rừng chỉ thắng rõ ở nhóm không có track (0,4451 so với 0,1408), nơi `innovation_norm` bị kẹp nên mất thông tin.

**Nguyên nhân cấu trúc, không phải lỗi cài đặt.** Nhãn gần như là hàm của feature 7 **theo chính định nghĩa**:

- Detector của bên gửi khá chính xác: `z` cách ground truth trung vị **0,42 m**.
- Nên `ell^- = ||track − gt|| ≈ ||track − z|| = innovation_norm`. Đo được: **Pearson(`loss_before`, `innovation_norm`) = 0,86**.
- Còn `ell^+` nhỏ và khá ổn định (trung vị **0,34 m**).
- Vậy `u = ell^- − ell^+ ≈ innovation_norm − 0,34`.

`feature_importance` xác nhận: `innovation_norm` chiếm **0,7935**, trong khi **cả 5 đặc trưng nhóm "Receiver belief"** (`receiver_cov_trace`, `position_std`, `velocity_std`, `track_age`, `time_since_external_update`) cộng lại chỉ **0,0020** — tức gần như bằng 0.

| Đặc trưng | Importance |
|---|---|
| `innovation_norm` | 0,7935 |
| `candidate_confidence` | 0,0550 |
| `sender_receiver_distance` | 0,0429 |
| `candidate_sigma_vel` | 0,0333 |
| `receiver_speed` | 0,0328 |
| `candidate_sigma_pos` | 0,0237 |
| `nis` | 0,0167 |
| `velocity_std` · `position_std` · `receiver_cov_trace` | 0,0008 · 0,0008 · 0,0004 |
| `track_age` · `time_since_external_update` · 4 cột kênh | **0,0000** |

**Điều này đụng thẳng vào luận điểm trung tâm của bản thảo.** Mục 7.1 viết: *"Receiver covariance and time since external update quantify accumulated prediction uncertainty"* — nhưng trên bộ dữ liệu này, hai đại lượng đó đóng góp gần như bằng không.

**Bản thảo đã lường trước tình huống này** và quy định cách xử lý (mục 6.2, ngay sau danh sách gate): *"Failure of G4 after G1 passes **rejects the current utility representation** rather than motivating a larger model without diagnosis."* Ở đây G4 **đạt**, nên chưa kích hoạt điều khoản đó — nhưng tinh thần thì rõ: kết quả phải được chẩn đoán và báo cáo trung thực, không được che bằng cách chỉ trình bày con số gộp.

**Việc phải làm ở Nhóm 10-11 (đã đưa vào kế hoạch):**
1. Báo cáo **tách nhóm con** bắt buộc — con số gộp 0,4502 che mất việc rừng thua đặc trưng thô ở nhóm chính.
2. Thêm một **đường cơ sở "chỉ dùng `innovation_norm`"** vào bảng so sánh policy. Không có nó thì không trả lời được câu hỏi *"16 đặc trưng có đáng không"*.
3. Ablation *"(i) receiver covariance and age"* ở mục 5.4 bản thảo nay có dự đoán rõ: **bỏ nhóm đó gần như không đổi kết quả**. Đó là một dự đoán kiểm chứng được, và là đóng góp trung thực của bản chạy này.

**Không sửa gì trong Nhóm 7** — cấu hình rừng, ngưỡng và công thức nhãn đều theo đúng bản thảo. Đây là kết quả thực nghiệm, không phải lỗi cần vá.

---

### 🟡 Hai điều nhỏ hơn phát hiện khi làm nhóm này

**(a) Artefact lưu bằng CLI không nạp lại được — LỖI THẬT, đã sửa.** Bản đầu `joblib.dump` thẳng `UtilityModel`. Khi chạy `python -m main_code.model.utility_model`, Python đăng ký module dưới tên `__main__`, nên lớp bị ghi kèm tham chiếu `__main__.UtilityModel` và **không module nào khác nạp lại được** (`AttributeError`). Lỗi này chỉ lộ ra khi nạp từ tiến trình khác — tức sẽ nổ ở **Nhóm 8**, sau khi đã tưởng Nhóm 7 xong. Đã sửa: ghi thành dict phẳng, dựng lại `UtilityModel` lúc nạp. Có test mô phỏng đúng tình huống.

**(b) Tái lập được tới sai số làm tròn, KHÔNG phải từng bit.** Bản thảo khoá `n_jobs = 2`, mà sklearn cộng trung bình 80 cây theo thứ tự luồng hoàn thành nên tổng lệch cỡ **1e-15**. Hệ quả duy nhất: một candidate có dự đoán cách `tau` dưới 1e-15 về lý thuyết có thể lật quyết định giữa hai lần chạy — xác suất không đáng kể nhưng khác 0. Muốn tái lập tuyệt đối thì phải đặt `n_jobs = 1`, và khi đó là **lệch bản thảo**, phải ghi rõ.

---

⚠️ **Chú thích tên gọi (tránh nhầm với thư mục dataset gốc):** `split == "utility_train"` / `"utility_calibration"` dưới đây là 2 tập con **tự chia ra từ thư mục `data/v2u4real_dataset/train`** (25 sequence, theo quyết định thực dụng ở mục 2.2 `feature_plan.md`), **khác hoàn toàn** với thư mục `data/v2u4real_dataset/val` (9 sequence — dùng làm tập đánh giá cuối ở Nhóm 9 bên dưới, không tham gia fit/hiệu chỉnh RF).

### ✅ WI-7.1: Fit RF trên utility_train

- **Cách làm:** `X = 16 cột feature`, `y = utility`; `RandomForestRegressor(n_estimators=80, max_depth=9, min_samples_leaf=15, n_jobs=2)` (đúng cấu hình resource-optimized, mục 4.2 bản thảo) — chỉ fit trên dòng có `split == "utility_train"`.

### ✅ WI-7.2: Chọn ngưỡng τ trên utility_calibration

- **Cách làm:** dự đoán `f_θ(φ)` trên các dòng `split == "utility_calibration"`, lấy `τ = Quantile_0.7`.

### ✅ WI-7.3: Đánh giá predictiveness

- **Cách làm:** Spearman correlation giữa `u_hat` và `u` thật trên utility_calibration; AUROC với nhãn phụ `beneficial` (WI-4.5) — chỉ để báo cáo, không dùng để chọn tham số.

### ✅ WI-7.4: Đóng băng model + lưu artifact

- **Mục tiêu:** sau WI-7.1–7.3, `f_θ` và `τ` không được thay đổi nữa trong toàn bộ phần còn lại (Nhóm 8 trở đi chỉ suy luận, không fit lại).
- **Cách làm:** serialize model (`joblib`/`pickle`) + `τ` + chữ ký cấu hình (hash của feature columns, hyperparameter, seed) ra 1 file artifact duy nhất, dùng lại xuyên suốt Nhóm 8–11.
- **Phụ thuộc:** WI-7.1, WI-7.2.

---

## Nhóm 8 — Policy & baseline replay (sau khi model đã đóng băng)

**File:** `policy/policies.py` (WI-8.1) · `policy/packet_channel.py` (WI-8.2) · `policy/replay.py` (WI-8.3) · test `tests/main_code/policy/` (**27 test pass**).

### ✅ Kết quả replay trên `val_eval` (9 sequence, 2.521 candidate)

| Chính sách | Gửi | Tới nơi | Tổng bit | Send% |
|---|---|---|---|---|
| `no_coop` | 0 | 0 | 0 | 0,00% |
| `all` | 2.521 | 2.521 | 524.368 | 100,00% |
| `periodic_3` | 849 | 849 | 176.592 | 33,68% |
| `random_30` | 737 | 737 | 153.296 | 29,23% |
| `uncertainty` | 163 | 163 | 33.904 | 6,47% |
| `innovation` | 160 | 160 | 33.280 | 6,35% |
| **`learned`** | **373** | **373** | **77.584** | **14,80%** |

Tỉ lệ tới nơi 100% ở mọi chính sách là **đúng cấu hình mặc định**: bản thảo mục 5.4 khoá `p_loss = 0` và trễ 20 ms < `d_max` 120 ms, nên eq. 4 không loại gói nào. Biến thiên chỉ xuất hiện khi bật sweep (Nhóm 10).

### 🔎 Kiểm chéo Nhóm 6 ↔ Nhóm 8: hai vòng lặp độc lập cho ĐÚNG cùng một kết quả

Chạy replay với kịch bản **quá hạn** (trễ 1000 ms > `d_max`) nên không gói nào tới nơi, tức tracker tiến triển **y hệt** vòng lặp của Nhóm 6. Khi đó số quyết định gửi phải tính trên đúng bộ đặc trưng mà Nhóm 6 đã ghi ra Parquet:

| Chính sách | Replay (Nhóm 8) | Bảng candidate (Nhóm 6) | Khớp |
|---|---|---|---|
| `all` | 2.521 | 2.521 | ✅ |
| `uncertainty` | 353 | 353 | ✅ |
| `innovation` | 356 | 356 | ✅ |
| `learned` | 649 | 649 | ✅ |

Khớp **tuyệt đối cả bốn**. Đây là bằng chứng mạnh nhất có được rằng hai vòng lặp — viết riêng, chạy riêng — tính ra cùng một bộ 16 đặc trưng cho cùng một trạng thái tracker.

### 🔵 Hệ quả phát hiện được nhờ phép kiểm trên: RBA-Update TỰ ĐIỀU TIẾT

Bảng trên cho `learned` = **649** candidate (25,7%) khi **không** có phản hồi, so với **373** (14,8%) khi kênh hoạt động bình thường. Chênh lệch **43%** này đến từ **vòng phản hồi**: tin được giao làm niềm tin bên nhận tốt lên → utility dự đoán của các candidate sau giảm → chính sách tự bớt gửi.

Phân rã đầy đủ khoảng cách từ 30% (phân vị 0,7) xuống 14,8%:

| Chặng | Tỉ lệ gửi | Nguyên nhân |
|---|---|---|
| Trên `utility_calibration` (theo định nghĩa `tau`) | 30,0% | — |
| Trên `val_eval`, **không** phản hồi | 25,7% | Lệch phân bố giữa hai tập |
| Trên `val_eval`, **có** phản hồi | **14,8%** | **Vòng phản hồi tự điều tiết** |

⚠️ **Đính chính một giải thích thiếu của chính tôi:** ban đầu tôi quy toàn bộ khoảng cách 30% → 14,8% cho lệch phân bố giữa hai tập. Sai — lệch phân bố chỉ giải thích được 30% → 25,7%, còn phần lớn hơn (25,7% → 14,8%) là do vòng phản hồi.

Ba baseline cũng tự điều tiết theo cùng cơ chế, thậm chí mạnh hơn theo tỉ lệ: `uncertainty` 353 → 163, `innovation` 356 → 160.

Đây là con số **phải báo cáo nguyên trạng**; hiệu chỉnh lại `tau` trên `val_eval` cho đủ 30% sẽ là rò rỉ tập đánh giá.

Đầu vào chung: `f_θ`, `τ` từ WI-7.4; `features/feature_builder.py` (WI-3.17) chạy được trên **mọi split** (kể cả sequence không có GT, vì suy luận không cần GT).

### ✅ WI-8.1: `policy/policy_replay.py` — hiện thực 7 baseline

- **Mục tiêu:** với mỗi frame/candidate, mỗi policy trả về quyết định gửi `A_{t,j} ∈ {0,1}` (mục 5.3 bản thảo).
- **Cách làm:** hiện thực 7 hàm quyết định độc lập, cùng chữ ký `decide(candidate, tracker_state, φ, rng) -> bool`:
  1. `no_coop`: luôn `False`.
  2. `all`: luôn `True`.
  3. `periodic_3`: `True` khi `frame_id % 3 == 0`.
  4. `random_30`: `True` với xác suất 0.3, dùng **biến ngẫu nhiên xác định theo (sequence, frame, seed)** — không dùng RNG toàn cục (để tái lập được).
  5. `uncertainty`: `True` khi `receiver_pos_std ≥ 2 m` (đọc thẳng feature 2 đã tính ở WI-3.2).
  6. `innovation`: `True` khi `innovation_norm ≥ 2 m` (feature 7, WI-3.7).
  7. `learned`: `True` khi `f_θ(φ) ≥ τ` (eq. 9 bản thảo).
- **Output:** hàm factory `get_policy(name) -> decide_fn`.
- **Phụ thuộc:** WI-3.17, WI-7.4.

### ✅ WI-8.2: Packet delivery replay dùng chung biến ngẫu nhiên

- **Mục tiêu:** hiện thực đúng eq. 4 bản thảo: `D_{t,j} = A_{t,j} · I[U_{q,t,j} > p_loss] · I[delay ≤ d_max]`.
- **Cách làm:**
  1. Sinh `U_{q,t,j}` **1 lần duy nhất** cho mỗi `(sequence, frame, candidate)` từ seed thực nghiệm — dùng lại y hệt giữa mọi policy (paired comparison, không sinh lại RNG cho từng policy).
  2. Với mỗi policy ở WI-8.1: `delivered = A_{t,j} and (U > p_loss) and (delay_ms ≤ d_max)`.
- **Output:** hàm `is_delivered(candidate, policy_decision, channel, U) -> bool`.
- **Phụ thuộc:** WI-5.1, WI-8.1.

### ✅ WI-8.3: Áp update thật lên receiver tracker khi delivered

- **Mục tiêu:** khi `D_{t,j}=1`, tracker **thật** (không phải bản sao counterfactual) được cập nhật — đây khác hoàn toàn WI-4.3 (Kalman update giả định trên bản sao chỉ dùng để tạo nhãn).
- **Cách làm:** với mỗi policy, chạy 1 vòng receiver tracker **độc lập** (mỗi policy có trạng thái track riêng, không dùng chung 1 tracker cho 7 policy — vì quyết định gửi khác nhau sẽ làm track khác nhau qua thời gian). Khi delivered: gọi `kalman_update` (WI-2.6) trên track thật, reset `frames_since_external_update` (WI-2.5).
- **Output:** với mỗi policy, quỹ đạo track hoàn chỉnh qua toàn bộ sequence.
- **Phụ thuộc:** WI-2.6, WI-8.2.

### ✅ QUYẾT ĐỊNH ĐÃ CHỐT: đóng gói vận tốc cho candidate chưa biết vận tốc

Món nợ mang từ WI-2.2 sang, nay trả bằng **số đo** chứ không bằng lập luận suông.

**Bối cảnh.** Bản thảo mục 4.4: *"the receiver **decodes** the object state ... and applies a Kalman update"*. Bên nhận chỉ biết những gì nằm trong gói tin (Bảng 3), nên `R` của cập nhật thật phải dựng từ độ bất định **đã giải mã**. Nhưng 9,44% candidate chưa ước lượng được vận tốc, mà codec của bản thảo **không có cờ "vận tốc chưa biết"**, nên buộc phải chọn một trong hai cách diễn đạt.

**Đã đo trên toàn bộ `val_eval`, cả 6 chính sách có gửi tin** (RMSE vị trí track so với ground truth, gate 5 m):

| Chính sách | (a) `ban_thao` | (b) `bo_loc` | Chênh lệch |
|---|---|---|---|
| `all` | 1,0438 | 0,9934 | **−0,0504** |
| `periodic_3` | 1,0514 | 1,0073 | −0,0441 |
| `random_30` | 1,0284 | 0,9969 | −0,0315 |
| `uncertainty` | 1,0556 | 1,0241 | −0,0315 |
| `innovation` | 1,0408 | 1,0366 | −0,0042 |
| `learned` | 1,0473 | 1,0084 | −0,0388 |

Hướng (b) **tốt hơn ở cả sáu chính sách**. Dấu nhất quán nên đây là hiệu ứng thật, không phải nhiễu — đúng như dự đoán: khai báo `sigma_v = 15` khi chưa biết vận tốc giúp bộ lọc không tin vào con số 0 bịa ra.

**Nhưng đã CHỌN (a) `ban_thao` làm mặc định.** Ba lý do, xếp theo trọng số:

1. **Bản thảo là phương châm tối cao.** Mục 3.2 khoá `sigma_v = max{0,5; sigma_p}`, và đó cũng chính là đại lượng feature 10 mang. Chọn (b) tạo ra **hai định nghĩa cho cùng một đại lượng** — đúng loại vấn đề đã bị bác ở WI-3.1 khi bản tham chiếu dùng hai định nghĩa cho `tr(P)`.
2. **Giá phải trả rất nhỏ và đã đo được:** tối đa **5 cm** trên nền RMSE ~1,04 m, tức **dưới 5%**. Không đủ để đánh đổi tính nhất quán với bản thảo.
3. Hướng (b) cần một giả định thêm mà bản thảo không cho: dải lượng tử hoá của trường 8 bit phải phủ tới 15 m/s. Bản thảo chỉ nói *"uniformly quantized within configured ranges"* mà không nêu dải.

**Hướng (c)** (loại candidate chưa biết vận tốc khỏi tập ứng viên) **đã loại**: nó đổi hẳn tập candidate, lệch bản thảo ở chỗ khó biện minh hơn nhiều so với 5 cm.

Tham số `nguon_sigma_vel` **vẫn giữ lại** trong `giai_ma_goi_tin`, để Nhóm 10 chạy lại được đúng phép đo trên đây như một ablation, và để con số 5 cm này kiểm chứng lại được.

---

---

## Nhóm 9 — Đánh giá tracking (cần ground truth)

**File:** `evaluation/tracking_metrics.py` (WI-9.1, 9.2, 9.4) · `evaluation/mot_metrics.py` (WI-9.3 phần cài được) · test `tests/main_code/evaluation/` (**18 test pass**).

### ✅ KẾT QUẢ trên `val_eval` (9 sequence, 7.129 object-frame ground truth)

**Bộ chẩn đoán nội bộ (bản thảo mục 5.5, eq. 10):**

| Chính sách | Recall | Precision | RMSE_p | **Q** | Send% | Tổng bit | bit/s |
|---|---|---|---|---|---|---|---|
| `no_coop` | 0,5524 | 0,4463 | 0,7837 | **0,5132** | 0,00% | 0 | 0 |
| `all` | 0,5914 | 0,4225 | 0,8288 | **0,5499** | 100,00% | 524.368 | 2.119,5 |
| `periodic_3` | 0,5821 | 0,4371 | 0,7997 | 0,5421 | 33,68% | 176.592 | 713,8 |
| `random_30` | 0,5771 | 0,4345 | 0,7748 | 0,5383 | 29,23% | 153.296 | 619,6 |
| `uncertainty` | 0,5859 | 0,4331 | 0,8344 | 0,5442 | 6,47% | 33.904 | 137,0 |
| `innovation` | 0,5845 | 0,4318 | 0,8089 | 0,5441 | 6,35% | 33.280 | 134,5 |
| **`learned`** | 0,5866 | 0,4318 | 0,7845 | **0,5474** | 14,80% | 77.584 | 313,6 |

**Ba gate của bản thảo mục 5.6 — ĐỀU ĐẠT:**

| Gate | Yêu cầu | Đo được | Kết luận |
|---|---|---|---|
| **G1** | `all` cải thiện `Q` so với `no_coop` | 0,5499 so với 0,5132 (**+0,0367**) | ✅ ĐẠT |
| **G2** | RBA-Update gửi ít bit hơn `all` | 77.584 so với 524.368 (**14,8%**) | ✅ ĐẠT |
| **G3** | RBA-Update không kém `no_coop` quá 0,02 `Q` | **tốt hơn** +0,0342 | ✅ ĐẠT |

`learned` giữ được **93,2%** phần cải thiện `Q` mà `all` đạt được, với **14,8%** số bit.

---

### 🔴 KẾT QUẢ VÀ MÂU THUẪN: `Q` và `MOTA` nói ngược nhau

**CLEAR-MOT (WI-9.3):**

| Chính sách | FN | FP | IDS | **MOTA** | MOTP | MT | ML |
|---|---|---|---|---|---|---|---|
| `no_coop` | 3.191 | 4.885 | 52 | **−0,1401** | 0,4904 | 0,5579 | 0,3474 |
| `all` | 2.913 | 5.763 | 95 | **−0,2303** | 0,5010 | 0,5158 | 0,3632 |
| `periodic_3` | 2.979 | 5.345 | 57 | −0,1756 | 0,4754 | 0,5632 | 0,3158 |
| `random_30` | 3.015 | 5.355 | 72 | −0,1842 | 0,4677 | 0,5737 | 0,3000 |
| `uncertainty` | 2.952 | 5.467 | 59 | −0,1892 | 0,5285 | 0,5789 | 0,2895 |
| `innovation` | 2.962 | 5.483 | 73 | −0,1948 | 0,5152 | 0,5737 | 0,3000 |
| `learned` | 2.947 | 5.502 | 58 | −0,1933 | 0,4816 | 0,5211 | 0,3526 |

**Theo `Q` thì hợp tác giúp ích (G1 đạt); theo `MOTA` thì hợp tác làm TỆ ĐI** — `no_coop` có MOTA **tốt nhất** (−0,1401), `all` **tệ nhất** (−0,2303).

**Nguyên nhân, đã truy được:** `Q = Recall − 0,05·RMSE_p` **hoàn toàn không phạt false positive**. Hợp tác làm tăng recall (2.913 FN so với 3.191) nhưng tăng FP nhiều hơn (5.763 so với 4.885), vì mỗi tin UAV được giao mà không ghép được track nào sẽ **sinh một track mới**. `Q` chỉ thấy phần được; `MOTA` thấy cả phần mất.

**Bản thảo đã tự cảnh báo đúng điều này** (mục 5.5): *"It is used for pipeline gates, **not as a replacement for standard tracking metrics**."* Số đo trên đây cho thấy lời cảnh báo đó không phải hình thức — hai chỉ số cho hai kết luận **trái ngược** trên cùng bộ dữ liệu.

**Bắt buộc khi viết báo cáo (Nhóm 11):** không được chỉ trình bày `Q` rồi kết luận "hợp tác cải thiện chất lượng bám". Phải trình bày cả hai và nêu rõ nguyên nhân phân kỳ.

### 🔴 Một lỗi TÔI TỰ GÂY RA và tự phép rà soát bắt được: `bit_per_s` gộp sai

Module `tracking_metrics.py` ghi rõ trong docstring nguyên tắc *"gộp bằng cách cộng dồn đếm, KHÔNG lấy trung bình các tỉ lệ"* — rồi chính tôi lại tính `bit_per_s` gộp bằng `mean()` của bitrate từng sequence. Đúng nghịch lý Simpson mà tôi vừa cảnh báo ở dòng trên.

Đã đo mức sai lệch trên dữ liệu thật, **không nhỏ**:

| Chính sách | Trung bình tỉ số (SAI) | Cộng dồn (ĐÚNG) | Lệch |
|---|---|---|---|
| `all` | 2.342,6 | 2.119,5 | +10,5% |
| `periodic_3` | 793,0 | 713,8 | +11,1% |
| `random_30` | 708,0 | 619,6 | +14,3% |
| `uncertainty` | 147,8 | 137,0 | +7,9% |
| `innovation` | 172,4 | 134,5 | **+28,2%** |
| `learned` | 381,3 | 313,6 | +21,6% |

Sai lệch tới **28%** ở `innovation` — đủ để làm sai lệch hẳn cột bitrate của Bảng 6 và mọi so sánh hiệu quả bit. Đã sửa thành `tổng bit / tổng thời lượng` và chốt bằng test riêng. Không ảnh hưởng G1/G2/G3 (G2 dùng **tổng bit**, không dùng bitrate).

### Một giả thuyết của tôi đã bị số đo BÁC BỎ

Tôi nghi precision thấp (~0,43) là do track trôi ra ngoài miền đánh giá GT (`x ∈ [−15, 100]`) nên bị tính oan thành false positive. **Đo lại: chỉ 1,3-1,5% track nằm ngoài miền** ở mọi chính sách. Không phải nguyên nhân. Precision thấp là thật.

**MOTA âm ở mọi chính sách** là do **precision chỉ ~0,43** — hơn một nửa số track không ghép được GT nào trong 5 m. Hai nguồn: detector ở ngưỡng tin cậy 0,2 sinh nhiều phát hiện sai, và quy tắc "quan sát không ghép được thì sinh track mới" (bản thảo mục 3.2) biến mỗi phát hiện sai thành một track. Đây là hạn chế của **cấu hình bản thảo**, không phải lỗi cài đặt, nhưng phải báo cáo thẳng.

---

### 🟡 Vì sao AMOTA/AMOTP/sAMOTA giữ PENDING

AMOTA của AB3DMOT là **trung bình MOTA trên một dãy điểm recall**, muốn quét recall thì phải có **điểm số xếp hạng cho từng track** để lần lượt loại các track điểm thấp. Quỹ đạo của ta không mang điểm số như vậy — một track là hợp nhất của nhiều quan sát qua nhiều frame, và bản thảo không định nghĩa cách gán điểm tin cậy cho nó.

Tự bịa một điểm (ví dụ `1/tr(P)`) rồi gọi kết quả là AMOTA sẽ là **quy ước tự chế đội lốt chuẩn benchmark** — đúng loại việc mà bản thảo tránh khi giao bảng chính cho *"the official tracking evaluation"*. Đã xác nhận evaluator đó **không có** trong `V2U4Real/opencood`. Vì vậy giữ **PENDING**, đúng như chính bản thảo ghi ở Bảng 6.

**Cách gỡ nếu cần sau này:** hoặc lấy được evaluator chính thức, hoặc mở rộng WI-8.3 để quỹ đạo mang theo điểm tin cậy của quan sát gần nhất — nhưng phải ghi rõ đó là **lựa chọn kỹ thuật**, không phải AB3DMOT nguyên bản.

---

⚠️ **Ghi chú tập đánh giá:** `test` (thư mục gốc) không có YAML → không đánh giá được cục bộ (mục 2.4 `feature_plan.md`). **`data/v2u4real_dataset/val`** (9 sequence, có YAML, hoàn toàn không tham gia fit/hiệu chỉnh RF ở Nhóm 7 — theo quyết định thực dụng mục 2.2 `feature_plan.md`: `train` để fit, `val` để đánh giá) dùng làm **tập đánh giá cuối**. Vẫn nên gắn cột `evaluation_source = "val_local_eval"` trong mọi output, vì không chắc `val` HuggingFace ánh xạ đúng "official-test" mà bản thảo dùng để nộp bài chính thức.

### ✅ WI-9.1: Lấy GT tập đánh giá `val`

- **Cách làm:** sequence `val` đã được chọn/audit ở WI-1.0 (dùng chung `sequence_manifest.csv`, không audit lại lần 2). Gọi `data/gt_extractor.py` (WI-1.3) cho các sequence `role == "val_eval"`, gắn cột `evaluation_source = "val_local_eval"` vào bảng GT xuất ra.
- **Phụ thuộc:** WI-1.0, WI-1.3.

### ✅ WI-9.2: Diagnostic nội bộ (RMSE_p, recall, precision, Q)

- **Cách làm:** với quỹ đạo track mỗi policy (WI-8.3), match track–GT trong gate 5m (mục 5.5 bản thảo), tính:
  - `recall = số GT được match / tổng số GT`
  - `precision = số track được match / tổng số track`
  - `RMSE_p` = căn trung bình bình phương khoảng cách các cặp match
  - `Q = Recall − 0.05 · RMSE_p` (eq. 10 bản thảo)
- **Phụ thuộc:** WI-8.3, WI-9.1.

### ✅ WI-9.3: Evaluator tracking kiểu AB3DMOT (AMOTA/AMOTP/sAMOTA/MOTA/MOTP/MT/ML)

- **Mục tiêu:** bảng chính theo mục 5.5/Bảng 6 bản thảo. **Không có sẵn trong `V2U4Real/opencood`** (đã xác nhận `eval_utils.py` chỉ có AP/mAP detection) — đây là phần **hoàn toàn mới phải tự viết**.
- **Cách làm:**
  1. Tìm hiểu công thức AMOTA/AMOTP/sAMOTA theo đúng convention AB3DMOT (bản thảo trích dẫn [12] Weng et al., IROS 2020) — quét nhiều ngưỡng recall, tính MOTA-trung-bình theo các ngưỡng đó.
  2. Input: quỹ đạo track theo từng frame/policy (WI-8.3) + GT theo từng frame (WI-9.1), cùng ID theo thời gian (để tính ID switch cho MOTA).
  3. Output: 1 dòng/policy: `AMOTA, AMOTP, sAMOTA, MOTA, MOTP, MT (mostly tracked), ML (mostly lost)`.
- **Phụ thuộc:** WI-8.3, WI-9.1. Đây là việc nặng nhất trong Nhóm 9 — nên tách thành nhiều đầu việc con nếu triển khai thật (WI-9.3a: ID matching qua thời gian, WI-9.3b: tính theo ngưỡng recall, WI-9.3c: gộp AMOTA...).

### ✅ WI-9.4: Communication metrics

- **Cách làm:** với mỗi policy: tổng số bit đã gửi (từ WI-3.16 × số candidate gửi), bit/s (chia theo tổng thời lượng sequence), send rate (`A=1` / tổng candidate), on-time delivery rate (`D=1` / `A=1`).
- **Phụ thuộc:** WI-8.2, WI-8.3.

---

## Nhóm 10 — Thống kê & gates quyết định

**File:** `evaluation/bootstrap_gates.py` (WI-10.1, 10.2) · `evaluation/channel_sweep.py` (WI-10.3) · test `tests/main_code/evaluation/test_bootstrap_gates.py` (**17 test pass**).

### ✅ SÁU GATE ĐỀU PASS

| Gate | Số liệu | |
|---|---|---|
| G0 | Kiểm tự động ở WI-6.2 + test quét từng dòng import | ✅ |
| G1 | Q(all) − Q(no_coop) = **+0,0367** | ✅ |
| G2 | 77.584 so với 524.368 bit (**14,8%**) | ✅ |
| G3 | Q(learned) − Q(no_coop) = **+0,0342** (yêu cầu ≥ −0,02) | ✅ |
| G4 | Spearman 0,4502 ≥ 0,20 · AUROC 0,6589 ≥ 0,62 | ✅ |
| G5 | Khoảng tin cậy ghép cặp xác nhận (bảng dưới) | ✅ |

### ✅ WI-10.1 — Khoảng tin cậy 95%, paired bootstrap 10.000 lần theo SEQUENCE

| Hiệu `Q` | Quan sát | Khoảng 95% | Kết luận |
|---|---|---|---|
| `learned` − `no_coop` | **+0,0340** | [+0,0108, +0,0607] | Khác 0 → hợp tác có chọn lọc **thật sự giúp ích** |
| `learned` − `all` | **−0,0027** | [−0,0064, −0,0002] | Khác 0 → kém `all` một chút, nhưng **chỉ 0,27%** và nằm sâu trong dung sai 0,02 của G3 |
| `all` − `no_coop` | +0,0367 | [+0,0126, +0,0636] | Khác 0 |

**Diễn giải đúng mức:** `learned` giữ được **92,6%** phần cải thiện mà `all` đạt được (0,0340 / 0,0367) với **14,8%** số bit. Phần thua `all` là **có thể phát hiện thống kê nhưng không đáng kể về độ lớn** — đúng loại phát biểu mà cỡ mẫu **n = 9 sequence** cho phép, không hơn.

⚠️ **n = 9 là rất nhỏ.** Khoảng tin cậy rộng (ví dụ [+0,0108, +0,0607] — biên trên gấp 5,6 lần biên dưới). Mọi kết luận phải kèm con số này.

---

### ✅ WI-10.1: Paired bootstrap theo sequence

- **Cách làm:** với mỗi policy, tính `Q`/metric mong muốn **theo từng sequence** (không theo frame — frame trong cùng sequence không độc lập, mục 5.5 bản thảo); resample sequence (có hoàn lại) nhiều lần để ra khoảng tin cậy, so sánh cặp `learned` vs `no_coop`/`all`.
- **Phụ thuộc:** WI-9.2 hoặc WI-9.3 (tùy metric).

### ✅ WI-10.2: Gates G0–G5 tự động

- **Cách làm:** hiện thực đúng Bảng 3 hướng dẫn / mục 5.6 bản thảo thành các hàm assert trả `PASS/FAIL` + lý do:
  - `G0`: đã tự kiểm ở WI-6.2 (không GT ID trong feature/payload).
  - `G1`: `Q(all) > Q(no_coop)`.
  - `G2`: `bit/s(learned) < bit/s(all)`.
  - `G3`: `Q(learned) ≥ Q(no_coop) − 0.02`.
  - `G4`: Spearman/AUROC (WI-7.3) ≥ ngưỡng khóa (0.20 / 0.62, mục 5.6 bản thảo).
  - `G5`: khoảng tin cậy (WI-10.1) trên tập đánh giá xác nhận lợi ích quality–bit vẫn giữ.
- **Output:** 1 báo cáo JSON/bảng, gate nào FAIL thì ghi rõ hành động tiếp theo (đúng cột "Hành động khi FAIL" của Bảng 3 hướng dẫn).
- **Phụ thuộc:** WI-7.3, WI-9.2/9.3, WI-10.1.

### ✅ WI-10.3: Channel sweep replay (tùy chọn, sau khi khóa base config)

- **Mục tiêu:** trả lời RQ3 bản thảo — chính sách còn hiệu quả khi delay/loss tăng không.
- **Cách làm:** lặp lại WI-8.2–8.3 và WI-9.2/9.4 (chỉ cho policy `learned`) với từng điểm trong `sweep_scenarios()` (WI-5.1: `delay×loss`), **không chạy lại WI-7 (không fit lại RF)**.
- **Phụ thuộc:** WI-5.1, WI-8.3, WI-9.2/9.4. Chỉ chạy sau khi G0–G4 pilot đã PASS (đúng mục 14 bản thảo: khóa config trước khi bật sweep).

---

## Nhóm 11 — Báo cáo kết quả cuối

**File:** `evaluation/ablation.py` (WI-11.2).

### 🔴🔴 WI-11.2 — KẾT QUẢ ABLATION: nhóm đặc trưng làm nên TÊN BÀI BÁO không đóng góp gì

Đây là phát hiện quan trọng nhất của toàn bộ lần triển khai này. Bản thảo mục 7.1 nói phép kiểm này là *"directly testable through the feature ablations"* — và nó đã được thực hiện.

**Dự đoán ghi TRƯỚC khi chạy** (dựa trên `feature_importance` ở Nhóm 7): bỏ nhóm receiver-belief gần như không đổi, bỏ nhóm innovation sẽ sụt mạnh. **Kết quả xác nhận đúng cả hai.**

| Cấu hình | Số đặc trưng | Spearman | Δ | Spearman (nhóm CÓ track) | Δ | AUROC | Δ |
|---|---|---|---|---|---|---|---|
| **Đầy đủ** | 16 | 0,4502 | — | 0,3436 | — | 0,6589 | — |
| **Bỏ receiver belief** | 11 | **0,4528** | **+0,0026** | **0,3461** | **+0,0024** | 0,6598 | +0,0009 |
| **Bỏ innovation** | 14 | 0,2575 | **−0,1926** | **0,0591** | **−0,2846** | 0,5380 | −0,1209 |
| Bỏ channel | 12 | 0,4502 | +0,0001 | 0,3437 | +0,0001 | 0,6590 | +0,0001 |

**Ba điều phải nói thẳng:**

1. **Bỏ toàn bộ 5 đặc trưng "receiver belief" làm mô hình TỐT LÊN một chút** (+0,0026 tổng thể, +0,0024 ở nhóm có track). Không phải "giảm không đáng kể" — là **cải thiện**. Nhóm đặc trưng đặt tên cho bài báo (*Receiver-Belief-Aware*) không đóng góp gì đo được trên bộ dữ liệu này.

2. **Toàn bộ năng lực dự báo nằm ở nhóm innovation.** Bỏ 2 đặc trưng đó thì Spearman ở nhóm có track sụt từ 0,3436 xuống **0,0591** — tức **thấp hơn hẳn ngưỡng G4 là 0,20**. Nói cách khác: nếu chỉ có receiver belief và sender/channel, **G4 sẽ FAIL**.

3. **Bỏ nhóm channel không đổi gì** (+0,0001) — đúng như dự đoán, vì 4 cột đó có phương sai bằng 0 ở cấu hình huấn luyện (bản thảo mục 5.4 khoá một điểm duy nhất).

**Điều này KHÔNG có nghĩa cài đặt sai.** Ba lớp bằng chứng độc lập cùng chỉ một hướng: `feature_importance` (receiver belief 0,0020 / 16 cột), so sánh với đặc trưng thô (`innovation_norm` một mình xếp hạng **tốt hơn** cả mô hình ở nhóm có track), và ablation này. Nguyên nhân cấu trúc đã truy được ở Nhóm 7: detector bên gửi chính xác (cách GT trung vị 0,42 m) nên `u ≈ innovation_norm − 0,34` **gần như theo định nghĩa**.

**Bản thảo đã quy định sẵn cách xử lý** (mục 5.6): *"Failure of G4 after G1 passes **rejects the current utility representation** rather than motivating a larger model without diagnosis."* Ở đây G4 **đạt** nhờ nhóm innovation, nên chưa kích hoạt điều khoản. Nhưng luận điểm trung tâm — receiver belief bổ sung thông tin — **không được số liệu ủng hộ trên bộ dữ liệu này**, và báo cáo cuối (WI-11.3) phải nói đúng như vậy.

**Ghi chú về ánh xạ nhóm (i):** bản thảo viết *"receiver covariance and age"*, ta ánh xạ thành 5 cột `receiver_cov_trace`, `position_std`, `velocity_std`, `track_age`, `time_since_external_update`. **Không** gồm `receiver_speed` vì đó là tốc độ xe nhận (ngữ cảnh frame), không phải hiệp phương sai cũng không phải tuổi. LỰA CHỌN KỸ THUẬT khi ánh xạ câu chữ sang cột.

---

### ✅ WI-11.1: Bảng chính (kiểu Bảng 6 bản thảo)

- **Cách làm:** 1 hàng/policy × cột `{AMOTA, MOTA, RMSE_p, bit/s, send%}` — điền từ WI-9.3/9.4 (chạy trên `val`, tập đánh giá đã chọn ở mục 2.2 `feature_plan.md`). Ghi rõ tiêu đề bảng là *"kết quả trên tập đánh giá `val` cục bộ"*, **không** tự gọi đây là "official V2U4Real test" (vì `test` chính thức không có GT cục bộ — mục 2.4). Ô nào cần GT/evaluator chính thức của V2U4Real (nếu sau này có) thì mới ghi `PENDING-REAL` khi chưa chạy.

### ✅ WI-11.2: Bảng ablation (kiểu Bảng 7 bản thảo)

- **Cách làm:** lặp lại WI-7.1–7.3 sau khi loại từng nhóm feature (receiver belief / innovation / channel — mục 5.4 bản thảo), so `Spearman/AUROC/Q/bit/s` với full feature set. Đo `Q`/`bit/s` bằng cách chạy lại WI-9.2/9.4 trên `val`.

### ✅ WI-11.3: Viết kết luận đúng mức bằng chứng

- **Cách làm:** áp đúng khuôn mục 13 hướng dẫn tối ưu tài nguyên — smoke: chỉ kết luận về phần mềm; pilot (đánh giá trên `val` cục bộ): kết luận có điều kiện, kèm số sequence và CI cụ thể, **không** dùng chữ "state of the art", và ghi rõ đây là tập `val` cục bộ chứ không phải "official test" của benchmark; chỉ khi có GT/evaluator chính thức của V2U4Real cho `test` mới viết kết luận về "giao thức V2U4Real đầy đủ".
- **Phụ thuộc:** WI-11.1, WI-11.2, WI-10.2 (trạng thái gate phải đính kèm).

---

## Cách dùng danh sách này khi làm việc

- Có thể làm Nhóm 3 (16 feature) và Nhóm 5 (channel) song song ngay sau khi xong Nhóm 2, vì không phụ thuộc lẫn nhau.
- Nhóm 4 (nhãn) cần đợi WI-3.17 xong (dùng chung logic edge-case "không có track" đã viết 1 lần) để tránh viết trùng 2 nơi.
- Mỗi `WI-*` nên là 1 hàm/file nhỏ có unit test riêng trước khi ghép vào WI-6.1 — không nên viết thẳng `dataset/candidate_dataset.py` rồi mới tách feature sau.
- **Nhóm 8 trở đi tuyệt đối không được sửa ngược lại `f_θ`/`τ` đã đóng băng ở WI-7.4** — nếu kết quả xấu, quay lại Nhóm 3/4 sửa feature/nhãn rồi chạy lại từ Nhóm 6, không "vá" ở Nhóm 8-11.
- **WI-9.3 (evaluator AB3DMOT) là việc nặng và rủi ro nhất** — nên làm mẫu trên 1-2 sequence nhỏ trước, đối chiếu thủ công vài trường hợp (track đúng/sai rõ ràng) trước khi chạy toàn bộ tập đánh giá.
- Nhóm 10 (gates) nên chạy lại **mỗi khi** Nhóm 3/4/7 thay đổi — không phải việc làm 1 lần rồi thôi.
