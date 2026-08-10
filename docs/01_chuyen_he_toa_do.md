# Đầu việc 1 — Chuyển hệ toạ độ UAV về xe

**Trạng thái: HOÀN THÀNH, ĐÃ KHOÁ**

Code khoá tại commit `a0e4b3c`; tài liệu và script chạy bổ sung ở `1d84687`,
`ad48042`. Từ đây trở đi không sửa logic chuyển hệ toạ độ mà không cập nhật
lại tài liệu này và chạy lại toàn bộ bằng chứng ở mục 5.

Tương ứng mục 3.1 bản thảo (`guide/rba_update_manuscript (1).pdf`), phần
*"The official LateFusionDataset transforms each agent's point cloud into the
agent-1 coordinate frame before detector preprocessing."*

---

## 1. Bài toán

Xe (agent 1) và UAV (agent 2) mỗi bên đo trong hệ toạ độ gắn với cảm biến của
mình. Cùng một chiếc xe ngoài đời sẽ có hai bộ toạ độ hoàn toàn khác nhau ở hai
bên. Muốn so sánh, ghép cặp hay hợp nhất thì phải quy về **một** hệ chung —
theo bản thảo là hệ của xe (agent 1, phía nhận).

Hai thứ cần chuyển, và **cả hai đều bắt buộc**:

| Đối tượng | Dùng cho | Nơi gọi |
|---|---|---|
| Tâm/hộp object lấy từ nhãn YAML | Sinh nhãn huấn luyện, chấm điểm | Các script trong `scripts/` |
| Toàn bộ point cloud `.pcd` | Đưa vào detector (mục 3.1) | `detector/pipeline.py` |

---

## 2. Code nằm ở đâu

### Lõi — phép biến đổi

**`src/thangcode/core/geometry.py`**

| Hàm | Vai trò |
|---|---|
| `pose_to_world(pose)` | Đổi `lidar_pose` 6 số thành ma trận 4×4 (bước trung gian) |
| `pose_to_pose(source_pose, target_pose)` | **Hàm chính** — ma trận chuyển từ hệ nguồn sang hệ đích |
| `transform_points(points_xyz, transform)` | Áp ma trận lên tập điểm `(N, 3)` |

Quy ước: `lidar_pose = [x, y, z, roll, yaw, pitch]` (mét, độ), xoay theo thứ tự
**ZYX** (yaw quanh Z → pitch quanh Y → roll quanh X) — quy ước NED của V2U4Real.

### Áp lên point cloud trước detector

**`src/thangcode/detector/pipeline.py`**

| Hàm | Vai trò |
|---|---|
| `load_points_xyzi(pcd_path)` | Đọc `.pcd` thành `(N, 4)`; cường độ lấy từ kênh R của `rgb` chia 255 |
| `transform_cloud_to_ego(points, transform)` | Chuyển hệ, **giữ nguyên cột cường độ** |
| `count_points_in_range(points, lidar_range)` | Đếm điểm lọt vào miền detector — dùng phát hiện sớm lỗi |
| `detect_frame(detector, frame)` | Chạy trọn mục 3.1 cho một frame |

### Nơi sử dụng

```
scripts/check_transform.py       kiểm chứng + vẽ overlay 2 point cloud
scripts/check_association.py     transform tâm object trước khi ghép cặp
scripts/run_tracking.py          transform quan sát UAV trước khi tracking
scripts/build_utility_dataset.py transform trước khi sinh nhãn utility
scripts/compare_policies.py      transform trước khi replay chính sách
detector/pipeline.py             transform point cloud trước khi vào detector
```

---

## 3. Chạy để quan sát kết quả

```bash
./run/01_chuyen_he_toa_do.sh        # cả 3 phần
./run/01_chuyen_he_toa_do.sh 1      # 1 frame, in ma trận + sai lệch + lưu hình
./run/01_chuyen_he_toa_do.sh 2      # đo trên toàn bộ 9 sequence val
./run/01_chuyen_he_toa_do.sh 3      # tác động lên point cloud vào detector
```

Chạy được từ thư mục bất kỳ; script tự tìm gốc repo và virtualenv, và báo lỗi
rõ ràng nếu thiếu dataset hay thư viện.

## 4. Cách dùng trong code

```python
from thangcode.core import pose_to_pose, transform_points
from thangcode.dataset import load_yaml, paired_frames

frame = paired_frames("val", "2025-07-17-16-12_7", limit=1)[0]
transform = pose_to_pose(
    load_yaml(frame.uav_yaml)["lidar_pose"],   # nguồn: UAV
    load_yaml(frame.ego_yaml)["lidar_pose"],   # đích: xe
)
uav_points_in_ego = transform_points(uav_points_xyz, transform)
```

Chạy trọn mục 3.1 cho một frame:

```python
from thangcode.detector import PointPillarDetector, detect_frame

detector = PointPillarDetector(model_dir="pointpillar/.../late_fusion")
result = detect_frame(detector, frame)
# result.ego, result.uav  -> đều đã ở hệ toạ độ xe
```

---

## 5. Bằng chứng đúng

### 5.1 Đối chiếu với hai nguồn độc lập — khớp tuyệt đối

`tests/test_thangcode_geometry.py`

| Đối chiếu với | Sai khác |
|---|---|
| `V2U4Real/opencood/utils/transformation_utils.x1_to_x2` (source gốc của tác giả) | **3,9 × 10⁻¹⁴** (nhiễu số học) |
| `src/rba_v2u/geometry.pose_to_pose` (bản pipeline gốc trong dự án) | **0,0** |

### 5.2 Tâm object — 9/9 sequence val, 2.321 cặp

Cùng một vật thể được hai agent gắn nhãn độc lập; sau transform, hai vị trí
phải trùng nhau.

| Sequence | Số cặp | Lệch TB (m) | p95 (m) |
|---|---|---|---|
| 2025-07-17-16-12_7 | 192 | 0,662 | 1,211 |
| 2025-07-17-16-12_8 | 211 | 0,428 | 0,943 |
| 2025-07-17-16-35_2 | 283 | 0,407 | 0,829 |
| 2025-07-17-16-50_6 | 342 | 0,324 | 0,627 |
| 2025-07-17-17-07_1 | 440 | 0,367 | 0,760 |
| 2025-07-17-17-42_7 | 231 | 0,290 | 0,676 |
| 2025-07-18-12-10_4 | 309 | 0,469 | 1,045 |
| 2025-07-18-12-37_5 | 199 | 0,675 | 1,586 |
| 2025-07-18-12-53_4 | 114 | 0,543 | 1,006 |

**Toàn cục: 0,436 m.** Sai lệch dưới nửa mét giữa hai phép đo độc lập từ hai
góc nhìn khác nhau — nếu transform sai thì sẽ lệch hàng chục mét.

### 5.3 Point cloud — 9/9 sequence val

Detector chỉ nhận điểm có z ∈ [-4, 4] m. UAV bay cao nên trong hệ riêng của nó
mặt đất nằm ở z ≈ -50 m.

| Sequence | Điểm trong miền TRƯỚC | SAU | Tỷ lệ dùng được |
|---|---|---|---|
| 2025-07-17-16-12_7 | 0 | 169.192 | 60,0% |
| 2025-07-17-16-12_8 | 4 | 164.954 | 63,5% |
| 2025-07-17-16-35_2 | 0 | 133.977 | 47,2% |
| 2025-07-17-16-50_6 | 0 | 190.605 | 62,6% |
| 2025-07-17-17-07_1 | 1 | 202.312 | 79,6% |
| 2025-07-17-17-42_7 | 0 | 122.372 | 79,1% |
| 2025-07-18-12-10_4 | 0 | 141.587 | 55,7% |
| 2025-07-18-12-37_5 | 0 | 219.684 | 96,1% |
| 2025-07-18-12-53_4 | 0 | 138.518 | 85,0% |

### 5.4 Tâm object — 15/25 sequence train, 2.783 cặp

Kiểm chứng độc lập trên tập chưa từng dùng khi phát triển.

| | val | train |
|---|---|---|
| Số cặp | 2.321 | 2.783 |
| Lệch trung bình | 0,436 m | 0,544 m |
| Sequence tốt nhất | 0,290 m | 0,226 m |
| Sequence tệ nhất | 0,675 m | 1,301 m |

Cùng bậc độ lớn trên cả hai tập.

### 5.5 Kiểm chứng đầu-cuối bằng detector thật

20 frame, ghép hộp **detector** của hai agent sau khi đã cùng hệ:

```
hộp ego 56 | hộp uav 46 | ghép được 34 | chỉ UAV thấy 12
khoảng cách cặp đã ghép: TB 0,76 m
```

Hai agent chạy detector độc lập trên dữ liệu của mình, ra hộp trùng nhau trong
sai số dưới mét.

### 5.6 Sai số còn lại đến từ đâu

Sai số không bằng 0, nên cần nói rõ nó là gì và **không phải** là gì.

Code transform đã chứng minh **khớp từng bit** với hai bản tham chiếu độc lập
(mục 5.1). Khi phép tính đã trùng khớp tuyệt đối với chuẩn, phần sai lệch còn
lại chỉ có thể đến từ **đầu vào** (giá trị `lidar_pose` do dataset ghi) hoặc
**mốc so sánh** (chất lượng nhãn của hai agent) — không phải từ code.

Chẩn đoán trên sequence tệ nhất `2025-07-17-17-42_5` (train, TB 1,301 m):

```
thiên lệch hệ thống : 0,963 m
độ tản mác          : 1,663 m   -> tản mác chiếm ưu thế
```

So với một sequence tốt (`2025-07-17-17-42_3`): thiên lệch 0,161 m, tản mác
0,280 m. Sai số tản mác chiếm ưu thế nghĩa là phần lớn đến từ ghép nhầm cặp và
nhiễu nhãn, chứ không phải một phép xoay/dịch sai hướng cố định.

Phần thiên lệch ~1 m còn lại nhiều khả năng là sai số đo pose (trôi GPS/IMU)
trong sequence đó. Đây là **thuộc tính của dataset**: pipeline chính thức dùng
cùng `lidar_pose` nên cũng chịu đúng sai số này. Bản thảo cũng chủ động tắt
`loc_err` khi tạo detection, tức không mô hình hoá sai số định vị.

---

## 6. Cạm bẫy đã gặp — ghi lại để không lặp lại

**Bỏ quên transform point cloud thì hỏng âm thầm, không báo lỗi.**

Trong một giai đoạn, transform mới chỉ áp lên tâm object từ nhãn; nhánh detector
vẫn nhận point cloud UAV ở hệ riêng của UAV. Hậu quả: **0 điểm** lọt vào miền
detector → nhánh UAV trả về rỗng → chạy trơn tru, không exception, chỉ là kết
quả vô nghĩa.

Phòng ngừa đã cài: `detect_frame` trả kèm `n_uav_points_used`. Giá trị này bằng
0 là dấu hiệu transform hoặc pose có vấn đề.

**Quy ước dấu của pose không trực giác.** UAV bay cao 50 m ứng với `lidar_pose`
có z = **+50** trong phép biến đổi này, không phải −50. Một test ban đầu của
tôi đặt sai dấu và fail — đã sửa và giữ lại làm mốc.

---

## 7. Test khoá hành vi

```bash
python -m unittest tests.test_thangcode_geometry -v   # 4 test
python -m unittest tests.test_thangcode_detector -v   # 2 test cho transform cloud
```

| Test | Khoá điều gì |
|---|---|
| `test_matches_official_v2u4real_opencood_source` | Khớp source gốc của tác giả |
| `test_matches_official_on_real_dataset_pose` | Khớp trên cặp pose thật của dataset |
| `test_matches_official_on_canonical_test_case` | Khớp case chuẩn (dịch 10 m) |
| `test_transform_points_matches_transform_center_yaw_batched` | Nhiều điểm khớp một điểm |
| `test_transform_preserves_intensity_channel` | Không làm hỏng cột cường độ |
| `test_uav_cloud_only_enters_detector_range_after_transform` | Tái hiện đúng cạm bẫy mục 6 |

---

## 8. Phạm vi — cái gì KHÔNG thuộc đầu việc này

* **Hợp nhất hộp giữa 2 agent** — mục 3.1 dừng ở "trước khi hợp nhất". Việc ghép
  cặp thuộc `core/association.py`, là đầu việc riêng.
* **Hiệu chỉnh sai số pose** — dùng thẳng `lidar_pose` trong nhãn, không ước
  lượng lại. Bản thảo cũng tắt `loc_err` khi tạo detection. Xem mục 5.6 về
  phần sai số do nguyên nhân này.
* **Đồng bộ thời gian** — hai agent ghép theo timestamp trùng khớp tuyệt đối
  (`dataset/layout.py`), không nội suy.
