# Mô tả dữ liệu V2U4Real trong workspace

Tài liệu này mô tả dữ liệu đã materialize tại `data/v2u4real_dataset`, cách các
file PCD và YAML liên hệ với nhau, hệ tọa độ, annotation 3D, các thống kê đã đo
và cách tái tạo toàn bộ kết quả khám phá. Mục tiêu là cung cấp một điểm tham
chiếu kỹ thuật duy nhất trước khi dữ liệu được chuyển sang canonical tables và
đưa vào pipeline cooperative tracking.

## 1. Phạm vi và nguồn số liệu

Các con số bên dưới được đo trực tiếp trên bản dữ liệu cục bộ hiện tại, không
phải ước lượng từ tài liệu bên ngoài:

- thư mục dữ liệu: `data/v2u4real_dataset`;
- trạng thái materialization: `CP0_materialization.json` ghi `pass=true` và
  `extraction_profile=full`;
- tổng dung lượng theo `du`: khoảng **182 GiB**;
- dữ liệu gồm **25 train**, **9 val** và **10 test sequence**;
- toàn cây có **56.420 PCD** và **44.788 YAML**.

Dataset thô không được commit vào Git. Chỉ mã khám phá, bảng thống kê nhỏ và
hình minh họa trong `data_exploration/` được version-control.

## 2. Hai agent và các sensor stream

| Agent | Vai trò trong pipeline này | Sensor point cloud | Camera metadata |
|---|---|---|---|
| `1` | xe mặt đất, ego/receiver | Ouster, M1, Ruby | `camera0`, `camera1`, `camera2` |
| `2` | UAV, sender/helper | Ouster | `camera0` |

Pipeline thí nghiệm chính chỉ sử dụng **Ouster**. M1 và Ruby vẫn tồn tại trong
bản materialize `full`, nhưng không đi vào canonical observation tables hiện
tại. Việc khóa một loại LiDAR tránh trộn các schema và đặc tính sampling khác
nhau trong cùng một detector run.

## 3. Inventory chính xác

Mỗi timestamp đầy đủ có bốn PCD stream: ba từ agent 1 (`m1`, `ouster`, `ruby`)
và một từ agent 2 (`ouster`). Train/val có YAML tương ứng cho cả bốn stream;
test chỉ có PCD.

| Split | Sequence | Timestamp/stream | PCD | YAML | Dung lượng PCD | Dung lượng YAML |
|---|---:|---:|---:|---:|---:|---:|
| train | 25 | 8.723 | 34.892 | 34.892 | 111,737 GiB | 0,172 GiB |
| val | 9 | 2.474 | 9.896 | 9.896 | 31,653 GiB | 0,049 GiB |
| test | 10 | 2.908 | 11.632 | 0 | 38,134 GiB | 0 |
| **Tổng** | **44** | **14.105** | **56.420** | **44.788** | **181,524 GiB** | **0,221 GiB** |

“Timestamp/stream” là số frame của một sensor stream, không phải tổng số file.
Ví dụ train có 8.723 timestamp và bốn PCD trên mỗi timestamp, nên có
`8.723 × 4 = 34.892` PCD.

### Ý nghĩa việc test không có YAML

Test không thiếu point cloud: mỗi sensor stream có đủ 2.908 PCD. Tuy nhiên,
không có metadata/annotation YAML nên code hiện tại không thể:

- lấy `lidar_pose` để phối chuẩn agent;
- tạo frame index theo YAML;
- tạo ground truth;
- chạy CP1 audit hoặc đánh giá tracking có giám sát trên official test.

Vì vậy `pair_rate=0` của test trong bảng khám phá chỉ có nghĩa là “không có
YAML để ghép”, không có nghĩa các file PCD test bị mất.

## 4. Cấu trúc thư mục

Layout điển hình:

```text
data/v2u4real_dataset/
├── train/
│   └── <sequence_id>/
│       ├── 1/
│       │   ├── ouster/<timestamp>.pcd
│       │   ├── m1/<timestamp>.pcd
│       │   ├── ruby/<timestamp>.pcd
│       │   └── yaml/
│       │       ├── ouster/<timestamp>.yaml
│       │       ├── m1/<timestamp>.yaml
│       │       └── ruby/<timestamp>.yaml
│       └── 2/
│           ├── ouster/<timestamp>.pcd
│           └── yaml/ouster/<timestamp>.yaml
├── val/
│   └── <cấu trúc giống train>
└── test/
    └── <sequence_id>/
        ├── 1/{ouster,m1,ruby}/<timestamp>.pcd
        └── 2/ouster/<timestamp>.pcd
```

`sequence_id` ví dụ: `2025-07-17-16-12_1`. Timestamp ví dụ:
`1752740121.4`; phần tên này được giữ nguyên dưới dạng chuỗi để tránh mất chữ
số khi join.

## 5. Quy tắc ghép frame

### 5.1. Ghép PCD với YAML cùng agent

PCD và YAML ghép bằng cùng `split`, `sequence_id`, `agent_id`, loại LiDAR và
timestamp stem:

```text
train/2025-07-17-16-12_1/1/ouster/1752740121.4.pcd
train/2025-07-17-16-12_1/1/yaml/ouster/1752740121.4.yaml
```

### 5.2. Ghép agent 1 với agent 2

Trong một sequence, code lấy giao timestamp của hai map YAML Ouster:

```python
paired = sorted(set(ego_timestamps) & set(uav_timestamps), key=float)
```

Train và val hiện có pair rate Ouster bằng **1,0** ở mọi sequence:

| Split | Sequence | Frame agent 1 | Frame agent 2 | Frame ghép được |
|---|---:|---:|---:|---:|
| train | 25 | 8.723 | 8.723 | 8.723 |
| val | 9 | 2.474 | 2.474 | 2.474 |

Không ghép frame bằng vị trí thứ tự tùy ý giữa hai lần duyệt thư mục. Timestamp
là khóa dữ liệu; khi nối detection cache còn dùng cặp `(sequence_id,
timestamp)` để tránh sai lệch global index.

## 6. Định dạng PCD

### 6.1. Header và schema

Toàn bộ 56.420 PCD đã được quét header. Chỉ có hai schema:

| Sensor | Agent | Encoding | Fields | Kiểu mỗi field |
|---|---|---|---|---|
| Ouster | 1 và 2 | `binary` | `x y z rgb` | bốn `float32` |
| M1/Ruby | 1 | `ascii` | `x y z intensity` | bốn `float32` |

Mọi field có `COUNT=1`. Các Ouster sample là unorganized point cloud với
`height=1` và `width=points`.

Một header Ouster điển hình:

```text
VERSION .7
FIELDS x y z rgb
SIZE 4 4 4 4
TYPE F F F F
COUNT 1 1 1 1
WIDTH 201168
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS 201168
DATA binary
```

### 6.2. Ý nghĩa x, y, z

Mỗi hàng PCD là một điểm bề mặt đã phản xạ tia LiDAR, không phải tâm object.
`(x, y, z)` là tọa độ local, đơn vị mét, với gốc `(0, 0, 0)` tại LiDAR đã tạo
file đó. Pipeline sử dụng convention LiDAR/OpenCOOD:

- x: hướng trước/sau;
- y: hướng trái/phải;
- z: hướng lên/xuống.

PCD agent 1 và PCD agent 2 có hai gốc local khác nhau. Không được concat trực
tiếp hai cloud trước khi áp dụng pose transform.

### 6.3. Trường RGB packed-float

Ouster khai báo `rgb` là float32 nhưng giá trị số học của float không phải màu.
PCL đóng ba byte màu vào pattern bit 32-bit:

```text
bits 16..23 = R
bits  8..15 = G
bits  0..7  = B
```

Vì vậy cần reinterpret bit bằng `view(uint32)`, không dùng phép ép kiểu số học.
Ví dụ `1.2123362e-39` có thể giải mã thành `[13, 51, 128]`.

RGB trong dataset không nên mặc định được hiểu là màu camera thật. Sample
agent 1 chỉ có một RGB duy nhất, trong khi sample UAV có 79 mức grayscale. Nó
có thể là màu/intensity đã ánh xạ hoặc giá trị phục vụ trực quan hóa. Detector
PointPillar hiện tại chủ yếu sử dụng hình học point cloud.

### 6.4. Số điểm trên mỗi PCD

| Split | Agent/sensor | Min | Trung bình | Median | Max |
|---|---|---:|---:|---:|---:|
| train | agent 1 / M1 | 78.750 | 78.750,0 | 78.750 | 78.750 |
| train | agent 1 / Ouster | 121.143 | 192.252,2 | 199.820 | 230.442 |
| train | agent 1 / Ruby | 226.176 | 230.391,3 | 230.400 | 234.240 |
| train | agent 2 / Ouster | 25.787 | 80.167,9 | 85.175 | 98.853 |
| val | agent 1 / M1 | 78.750 | 78.750,0 | 78.750 | 78.750 |
| val | agent 1 / Ouster | 136.815 | 192.118,8 | 194.426 | 237.569 |
| val | agent 1 / Ruby | 230.400 | 230.400,0 | 230.400 | 230.400 |
| val | agent 2 / Ouster | 35.769 | 81.574,3 | 83.368 | 109.179 |
| test | agent 1 / M1 | 78.750 | 78.750,0 | 78.750 | 78.750 |
| test | agent 1 / Ouster | 129.967 | 206.520,7 | 219.392 | 236.045 |
| test | agent 1 / Ruby | 230.272 | 230.399,9 | 230.400 | 230.400 |
| test | agent 2 / Ouster | 36.438 | 80.963,3 | 83.117,5 | 104.688 |

Ouster agent 1 trung bình có hơn hai lần số điểm Ouster agent 2. Điều này không
tự động đồng nghĩa agent 1 phát hiện tốt hơn: góc nhìn trên cao, range, che
khuất và phân bố điểm trên object cũng quan trọng.

### 6.5. Hai sample Ouster đã khảo sát sâu

| Thuộc tính | val agent 1 | val agent 2 |
|---|---:|---:|
| Số điểm | 200.597 | 81.982 |
| Điểm hữu hạn | 100% | 100% |
| x range (m) | `[-104,72; 217,45]` | `[-46,75; 44,16]` |
| y range (m) | `[-66,89; 90,68]` | `[-125,64; 129,82]` |
| z range (m) | `[-3,81; 15,41]` | `[-55,13; -35,24]` |
| p99 distance (m) | 57,30 | 108,46 |
| Số RGB khác nhau | 1 | 79 |

UAV có z local âm lớn đối với các điểm mặt đất vì LiDAR UAV ở trên cao; đây là
dấu hiệu hợp lý của hệ local, không phải lỗi point cloud.

## 7. Nội dung YAML

### 7.1. Schema cấp frame

YAML agent 1 của cả Ouster/M1/Ruby có các khóa:

```yaml
ego_speed: ...
lidar_pose: [x, y, z, roll, yaw, pitch]
camera0: {extrinsic: ..., intrinsic: ...}
camera1: {extrinsic: ..., intrinsic: ...}
camera2: {extrinsic: ..., intrinsic: ...}
vehicles: {...}
```

YAML agent 2 Ouster có cùng các trường chính nhưng chỉ có `camera0`.

### 7.2. lidar_pose

Project diễn giải pose theo thứ tự:

```text
[x, y, z, roll, yaw, pitch]
```

- x/y/z là translation trong hệ world, đơn vị mét;
- roll/yaw/pitch lưu theo độ;
- rotation được dựng theo Euler `ZYX` với thứ tự giá trị `[yaw, pitch, roll]`.

Phép đổi một điểm local sang world:

```text
p_world = T_agent_to_world × p_agent_local
```

Phép đổi dữ liệu từ agent 2 sang hệ agent 1:

```text
p_agent1 = inverse(T_agent1_to_world) × T_agent2_to_world × p_agent2
```

Code chuẩn cho phép biến đổi nằm trong `src/rba_v2u/geometry.py`.

### 7.3. Camera calibration

Mỗi camera có:

- `intrinsic`: ma trận camera 3×3;
- `extrinsic`: ma trận homogeneous 4×4 liên hệ camera với frame cảm biến.

Pipeline Ouster-only hiện không đọc ảnh camera, nhưng calibration được giữ khi
materialize profile `full` và có thể dùng cho kiểm tra projection đa cảm biến.

### 7.4. Annotation vehicles và bounding box 3D

Một object điển hình:

```yaml
vehicles:
  '38':
    location: [x, y, z]
    center: [dx, dy, dz]
    extent: [length, width, height]
    angle: [roll, yaw, pitch]
    obj_type: Car
    speed: 21.7588
```

YAML không cần trường tên `bbox`; bounding box 3D oriented được xác định đầy
đủ bởi:

```text
box_center = location + center
box_size   = extent
box_yaw    = radians(angle[1])
```

`location` và point XYZ trong PCD cùng agent/cùng timestamp nằm trong cùng hệ
LiDAR local, nên có thể overlay trực tiếp. Chỉ khi chuyển box sang world hoặc
sang agent khác mới cần `lidar_pose`.

### 7.5. Sample ghép PCD–YAML

Sample train `1752740121.4` của agent 1 có 201.168 điểm và bốn annotation:

| ID | Class | Center `[x,y,z]` m | Size `[l,w,h]` m | Yaw | Raw speed | Điểm trong box |
|---|---|---|---|---:|---:|---:|
| 1 | Car | `[1,027; 0,043; -0,519]` | `[5,219; 1,878; 2,387]` | -0,66° | 2,90 | 314 |
| 38 | Car | `[-51,814; 33,359; -1,133]` | `[3,862; 1,992; 1,609]` | 178,01° | 21,76 | 33 |
| 5 | Truck | `[64,080; 15,392; 0,153]` | `[6,715; 3,092; 2,955]` | -2,02° | 16,99 | 27 |
| 9 | Cyclist | `[54,029; -3,827; -1,629]` | `[1,295; 0,845; 1,491]` | 1,93° | 4,62 | 14 |

`points_in_box` do script khám phá tự tính, không phải trường trong YAML. Nó là
sanity check cho alignment: box xa/nhỏ có ít điểm là bình thường. Phép đếm cũng
có thể chứa điểm mặt đường/background trong box và không phải semantic point
label.

## 8. Phân bố annotation

Các số dưới đây là **annotation occurrences theo frame**, không phải số object
vật lý duy nhất toàn dataset.

| Agent | Car | Cyclist | Pedestrian | Truck | Tổng |
|---|---:|---:|---:|---:|---:|
| 1 | 45.309 | 97.947 | 10.937 | 8.313 | 162.506 |
| 2 | 23.433 | 19.415 | 954 | 2.825 | 46.627 |
| **Tổng** | **68.742** | **117.362** | **11.891** | **11.138** | **209.133** |

Theo split/agent:

| Split | Agent 1 | Agent 2 |
|---|---:|---:|
| train | 126.498 | 37.252 |
| val | 36.008 | 9.375 |

Trung bình trên toàn bộ YAML Ouster train+val:

- agent 1: **14,513 object/frame**;
- agent 2: **4,164 object/frame**;
- raw speed trung bình agent 1: **2,989**;
- raw speed trung bình agent 2: **4,770**.

Tên `mean_speed_mps` trong artifact hiện phản ánh cách pipeline diễn giải trường
speed. Khi dùng con số này trong báo cáo khoa học, cần xác nhận đơn vị với
metadata chính thức thay vì suy luận chỉ từ tên trường.

## 9. Coverage hợp tác UAV–ego trên validation

Trên toàn bộ 2.474 frame val, object ID được so sánh giữa hai YAML cùng
timestamp:

| Đại lượng | Tổng | Trung bình/frame | Median | Min | Max |
|---|---:|---:|---:|---:|---:|
| object agent 1 (`n_ego`) | 36.008 | 14,555 | 10 | 2 | 73 |
| object agent 2 (`n_uav`) | 9.375 | 3,789 | 3 | 0 | 17 |
| xuất hiện ở cả hai (`n_both`) | 7.519 | 3,039 | 3 | 0 | 12 |
| chỉ UAV thấy (`n_uav_only`) | 1.856 | 0,750 | 0 | 0 | 8 |
| chỉ ego thấy (`n_ego_only`) | 28.489 | 11,515 | 8 | 0 | 67 |

Các tỷ lệ suy ra:

- 80,20% annotation occurrence phía UAV cũng xuất hiện phía ego;
- 19,80% occurrence phía UAV là UAV-only;
- 20,88% occurrence phía ego nằm trong phần giao với UAV.

`n_uav_only` cho thấy có tín hiệu hợp tác tiềm năng, nhưng không tự chứng minh
truyền UAV sẽ cải thiện tracker. Detection quality, pose, association, channel
và policy selection vẫn phải được kiểm tra ở CP2–CP7.

## 10. Artifact khám phá được lưu trong Git

```text
data_exploration/
├── class_and_count_summary.json
├── class_distribution.csv
├── class_distribution.png
├── objects_per_frame_distribution.png
├── sample_trajectory_train.png
├── sample_trajectory_val.png
├── sequence_pair_rate.csv
├── uav_ego_coverage_per_frame.csv
├── pcd/
│   ├── pcd_summary.json
│   ├── val_agent1.png
│   └── val_agent2.png
└── pcd_yaml/
    └── 2025-07-17-16-12_1_agent1_1752740121.4.png
```

Các bảng là nguồn số liệu trực tiếp cho tài liệu này. Hình chỉ nhằm trực quan
hóa, không phải metric benchmark.

## 11. Công cụ tái tạo và kiểm tra

Chạy từ repository root trong virtualenv.

### 11.1. Tạo thống kê tổng quan

```bash
python src/thangcode/data_exploration/explore_dataset.py
```

Lệnh quét toàn bộ YAML train/val và có thể mất hơn một phút tùy ổ đĩa.

### 11.2. In cấu trúc một PCD

```bash
python src/thangcode/data_exploration/inspect_pcd.py \
  --split val --agent 1 --sensor ouster --n 15
```

Hoặc truyền file cụ thể:

```bash
python src/thangcode/data_exploration/inspect_pcd.py /path/to/frame.pcd --n 10
```

### 11.3. Tạo thống kê/hình PCD mẫu của hai agent

```bash
python src/thangcode/data_exploration/explore_pcd.py
```

### 11.4. Ghép PCD với YAML và vẽ bounding box

```bash
python src/thangcode/data_exploration/explore_pcd_yaml.py /path/to/frame.pcd

python src/thangcode/data_exploration/explore_pcd_yaml.py \
  /path/to/frame.pcd \
  --plot-output data_exploration/pcd_yaml/frame.png
```

`--visualize` dùng cửa sổ Open3D khi môi trường tương thích. NumPy 2 yêu cầu
Open3D từ 0.19; script sẽ chặn tổ hợp Open3D 0.18 + NumPy 2 trước khi native
renderer gây segmentation fault và tự fallback sang PNG top-down.

### 11.5. Unit test

```bash
python -m unittest discover -s tests -v
```

Test bao phủ PCD binary, packed RGB, quy tắc ghép timestamp, parse YAML box,
pose convention, codec và leakage guard.

## 12. Liên hệ với pipeline thí nghiệm

Khám phá dữ liệu là bước trước CP1/CP2:

```text
raw PCD + YAML
    ↓ audit và ghép timestamp
frame_index + ground_truth
    ↓ PointPillar export từng agent
detection cache NPY
    ↓ canonical conversion
observations + ground_truth tables
    ↓ utility learning và policy replay
CP4–CP7
```

Các invariant cần giữ:

1. Không sample frame rời rạc; chọn đủ sequence hai agent.
2. Timestamp và sequence ID phải được giữ dưới dạng khóa ổn định.
3. Box/point agent 2 phải chuyển về frame agent 1 trước cooperative fusion.
4. `source_object_id` chỉ dùng offline cho label/evaluation, không đi vào
   policy feature hoặc payload.
5. Kết quả `annotation_proxy` chỉ chứng minh plumbing, không phải detector
   benchmark.

## 13. Hạn chế và lưu ý diễn giải

- Official test cục bộ không có YAML nên chưa thể tạo ground truth test bằng
  pipeline hiện tại.
- RGB Ouster đã giải mã đúng về mặt bit, nhưng ý nghĩa cảm biến chưa được xác
  nhận là màu thật.
- `points_in_box` là sanity check hình học, không phải point segmentation.
- Một PCD sample không đại diện cho mọi điều kiện môi trường; bảng min/mean/max
  toàn split đáng tin cậy hơn khi mô tả mật độ điểm.
- Annotation class mất cân bằng mạnh; Cyclist chiếm tỷ trọng lớn ở agent 1,
  trong khi Pedestrian/Truck ít hơn đáng kể.
- Agent 2 có ít annotation và ít điểm Ouster hơn agent 1; đánh giá policy cần
  tách “không nhìn thấy”, “detector bỏ sót” và “kênh không giao gói”.
- Các metric `quality_score`, RMSE/recall nội bộ của pipeline là diagnostic;
  kết luận benchmark cần evaluator tracking chính thức.

## 14. Kết luận khám phá dữ liệu

Train và validation hiện có cấu trúc sạch cho đường chạy Ouster hai agent:
timestamp ghép 100%, schema PCD nhất quán, YAML có pose và oriented 3D boxes,
và ID chung cho phép đo coverage. UAV đóng góp 1.856 annotation occurrence
UAV-only trên val, tạo cơ sở để thử receiver-belief-aware transmission.

Nút chặn dữ liệu còn lại là official test không có YAML/ground truth trong bản
materialize hiện tại. Vì vậy bước khoa học hợp lý tiếp theo là hoàn tất detector
export và pilot trên các sequence có nhãn, đồng thời xác định evaluator/ground
truth chính thức cho test trước khi tuyên bố kết quả full-val-test.
