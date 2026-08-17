"""constants.py — Nguồn hằng số duy nhất cho mọi tham số dùng trong main_code.

Thuộc: Nhóm 0, WI-0.2 mở rộng (work_breakdown.md, mục "Chuẩn code khi triển
khai", điểm 4 — không dùng số ma thuật).
Định nghĩa/công thức gốc: feature_plan.md mục 8 (bảng tham số cần khóa).

Vai trò:
    Gom toàn bộ số liệu xuất hiện trong bản thảo (khóa cứng, không được đổi)
    và toàn bộ tham số kỹ thuật chưa được bản thảo chỉ định (phải tự quyết
    định, đã ghi rõ lý do). Mọi module khác trong main_code PHẢI import hằng
    số từ đây, không được viết số trực tiếp trong logic nghiệp vụ.

    Các tham số CHƯA khóa (feature_plan.md mục 8, các điểm còn lại) không có
    giá trị mặc định âm thầm ở đây — truy cập chúng sẽ raise NotImplementedError
    kèm hướng dẫn, để không ai vô tình dùng một con số chưa được quyết định.

Phụ thuộc module nội bộ:
    Không có (module nền, giống schema.py).

Không được phụ thuộc ngược:
    Không module nào được ghi đè hằng số ở đây lúc runtime.

Ràng buộc dữ liệu:
    Không áp dụng.

Tác dụng phụ:
    Không có.
"""

from __future__ import annotations

from typing import Final

# ---------------------------------------------------------------------------
# A. Tham số ĐÃ KHÓA — lấy trực tiếp từ bản thảo, không phải lựa chọn kỹ thuật
# ---------------------------------------------------------------------------

# Bản thảo mục 5.1 ("Only Ouster LiDAR and its YAML metadata are materialized")
# và ràng buộc phạm vi dự án (feature_plan.md mục 0): chỉ xử lý Ouster, không
# đụng tới Ruby/M1 dù chúng có sẵn trên đĩa.
LIDAR_TYPE: Final[str] = "ouster"

# Bản thảo mục 3.2, eq. 3 — chu kỳ frame của mô hình constant-velocity.
FRAME_DT_SECONDS: Final[float] = 0.1

# Bản thảo mục 3.2 — UAV candidate được gán vào track receiver gần nhất
# trong bán kính này; ngoài bán kính coi như không có track hợp lệ.
UAV_ASSOCIATION_GATE_METERS: Final[float] = 5.0

# Bản thảo mục 3.2 — track bị xóa sau chừng này frame liên tiếp không được
# cập nhật (dù bằng vehicle hay UAV).
TRACK_MAX_MISSED_FRAMES: Final[int] = 8

# Bản thảo mục 4.2 — dùng làm ell^- khi không tồn tại track receiver hợp lệ
# lúc tính nhãn ngoại tuyến. KHÔNG dùng chung với giá trị chặn innovation
# của feature (feature_plan.md mục 6.1, hai tình huống (a) và (b) khác nhau).
MISS_PENALTY_METERS: Final[float] = 10.0

# Bản thảo mục 4.2 — ngưỡng nhị phân hóa nhãn CHỈ để báo AUROC trên
# utility_calibration, không dùng làm target regression của RF.
BENEFICIAL_THRESHOLD_METERS: Final[float] = 0.02

# Bản thảo eq. 4 — thời hạn (deadline) một gói tin phải tới trước đó mới
# được coi là delivered.
CHANNEL_DEADLINE_MS: Final[float] = 120.0

# Bản thảo mục 5.4 — kịch bản kênh mặc định dùng khi build bảng huấn luyện RF.
DEFAULT_SNR_DB: Final[float] = 10.0
DEFAULT_PACKET_LOSS: Final[float] = 0.0
DEFAULT_DELAY_MS: Final[float] = 20.0

# Bản thảo mục 5.4 — lưới quét kịch bản kênh, chỉ dùng cho WI-10.3 (channel
# sweep), không dùng khi build bảng huấn luyện RF.
CHANNEL_DELAY_SWEEP_MS: Final[tuple[float, ...]] = (0.0, 100.0, 300.0, 500.0, 1000.0)
CHANNEL_LOSS_SWEEP: Final[tuple[float, ...]] = (0.0, 0.1, 0.3)

# Miền lọc hộp dự đoán sau NMS, do `opencood/data_utils/datasets/__init__.py`
# bơm vào cấu hình lúc dựng dataset (KHÔNG có trong file YAML của checkpoint).
# Official chọn theo `mode`: train/val dùng miền rộng, còn test/predict/
# inference dùng miền hẹp (x chỉ từ -15 m, tức bỏ vùng phía sau xe).
# Ta luôn ở chế độ suy luận nên mặc định dùng bản TEST — cũng khớp đúng
# `evaluation_range_xy` trong configs/resource_optimized.yaml của dự án.
GT_RANGE_TRAIN_VAL: Final[tuple[float, ...]] = (-100.8, -80.0, -4.0, 100.8, 80.0, 4.0)
GT_RANGE_TEST: Final[tuple[float, ...]] = (-15.0, -80.0, -4.0, 100.0, 80.0, 4.0)

# Bản thảo mục 4.3, Bảng 3 — kích thước gói tin object semantic cố định.
PACKET_FIELD_BITS: Final[int] = 203
PACKET_TOTAL_BITS: Final[int] = 208
PACKET_TOTAL_BYTES: Final[int] = 26

# Bản thảo mục 3.2 — công thức độ bất định sender từ confidence detector:
# sigma_p = max(SENDER_POSITION_SIGMA_FLOOR, SENDER_POSITION_SIGMA_SCALE * (1 - c))
# sigma_v = max(SENDER_VELOCITY_SIGMA_FLOOR, sigma_p)
SENDER_POSITION_SIGMA_FLOOR: Final[float] = 0.25
SENDER_POSITION_SIGMA_SCALE: Final[float] = 2.5
SENDER_VELOCITY_SIGMA_FLOOR: Final[float] = 0.5

# Bản thảo mục 4.2 — cấu hình Random Forest "resource-optimized".
RF_N_ESTIMATORS: Final[int] = 80
RF_MAX_DEPTH: Final[int] = 9
RF_MIN_SAMPLES_LEAF: Final[int] = 15
RF_N_JOBS: Final[int] = 2

# Bản thảo eq. 8 — ngưỡng tau lấy ở quantile này trên utility_calibration.
THRESHOLD_QUANTILE: Final[float] = 0.7

# Bản thảo mục 5.1 — seed thực nghiệm dùng xuyên suốt (delivery_u, chia
# sequence, random_30 baseline...).
EXPERIMENT_SEED: Final[int] = 20260728

# Bản thảo eq. 10 — trọng số RMSE trong quality score chẩn đoán.
# Q = Recall - RMSE_WEIGHT_IN_QUALITY_SCORE * RMSE_p
RMSE_WEIGHT_IN_QUALITY_SCORE: Final[float] = 0.05

# Bản thảo mục 5.6 — ngưỡng các gate quyết định (G3, G4).
QUALITY_DEGRADATION_TOLERANCE_G3: Final[float] = 0.02
SPEARMAN_GATE_THRESHOLD_G4: Final[float] = 0.20
AUROC_GATE_THRESHOLD_G4: Final[float] = 0.62


# ---------------------------------------------------------------------------
# B. Tham số LỰA CHỌN KỸ THUẬT — bản thảo không khóa số, đã tự quyết định và
#    ghi lý do (feature_plan.md mục 2.2, mục 6.3, mục 8). KHÔNG được trích
#    dẫn nhầm thành "theo bản thảo" ở bất kỳ đâu dùng các hằng số này.
# ---------------------------------------------------------------------------

# feature_plan.md mục 6.3 — LỰA CHỌN KỸ THUẬT: dùng lại đúng bán kính chẩn
# đoán (5m, mục 5.5 bản thảo) làm gate khớp GT ngoại tuyến, vì bản thảo
# không khóa thuật toán/ngưỡng khớp offline riêng cho bước tạo nhãn.
#
# ĐÃ ĐO trên toàn bộ 16.712 UAV candidate (34 sequence) — phân bố khoảng
# cách tới GT gần nhất **lưỡng cực rõ rệt**, nên lựa chọn này gần như không
# ảnh hưởng tới kết quả:
#
#   p50 = 0,42 m · p90 = 1,29 m  ->  cụm khớp thật, rất chặt
#   p95 = 11,91 m · p99 = 38,78 m -> cụm không có GT tương ứng, rất xa
#
#   Tỉ lệ khớp được theo gate: 1 m -> 87,30% · 2 m -> 91,57% ·
#   3 m -> 91,91% · **5 m -> 92,19%** · 8 m -> 93,69% · 10 m -> 94,40%
#
# Giữa 2 m và 8 m đường cong gần như **nằm ngang** (chỉ +2,1 điểm phần trăm
# trên quãng 6 m), tức có một "thung lũng" giữa hai cụm. Chọn 5 m rơi đúng
# giữa thung lũng đó, nên kết luận không nhạy với con số cụ thể — đó mới là
# lý do mạnh nhất để yên tâm với một tham số bản thảo không khoá.
OFFLINE_GT_MATCH_GATE_METERS: Final[float] = 5.0

# feature_plan.md mục 2.2 — LỰA CHỌN KỸ THUẬT: tỉ lệ chia 25 sequence
# `data/v2u4real_dataset/train` thành utility_train/utility_calibration,
# xấp xỉ 2:1 theo tinh thần bản thảo mục 5.1 (không dùng OOB — xem lý do
# đầy đủ trong feature_plan.md mục 2.2).
UTILITY_TRAIN_SEQUENCE_COUNT: Final[int] = 17
UTILITY_CALIBRATION_SEQUENCE_COUNT: Final[int] = 8

# WI-2.1 — LỰA CHỌN KỸ THUẬT, ĐO TỪ CHÍNH DỮ LIỆU: độ lệch chuẩn gia tốc của
# mô hình white-acceleration (bản thảo eq. 3 nêu mô hình nhưng không cho số).
#
# Cách đo: lấy 40.033 hộp ground truth (141 object), tách các đoạn frame liên
# tiếp, làm trơn quỹ đạo bằng cửa sổ 5 frame (0,5 s) rồi mới lấy sai phân hai
# lần. Bước làm trơn là bắt buộc — sai phân trực tiếp trên vị trí có nhiễu cho
# gia tốc trung vị 12,9 m/s^2, tức gần như toàn nhiễu (xe thật chỉ 1-3 m/s^2).
# Sau khi làm trơn: trung vị 0,93 · phân vị 68% 1,50 · phân vị 90% 3,64 m/s^2.
# Chọn phân vị 68% (xấp xỉ 1 sigma của phân bố nửa chuẩn).
PROCESS_NOISE_ACCEL_STD: Final[float] = 1.5

# WI-2.1/WI-2.3 — LỰA CHỌN KỸ THUẬT: độ bất định khi khởi tạo một track mới,
# và cũng là "initial receiver uncertainty" mà bản thảo mục 4.1 nhắc tới khi
# UAV candidate không có track hợp lệ nào.
#
# Vị trí: 2,0 m — nằm giữa dải bất định vị trí mà chính bản thảo khai báo cho
# detector (sigma_p = max{0,25 · 2,5(1-c)}, tức 0,25 tới 2,5 m).
#
# Vận tốc: 15,0 m/s — lúc mới sinh track ta CHƯA biết gì về vận tốc (phải có
# ít nhất hai frame mới ước lượng được), nên đặt độ bất định lớn phản ánh đúng
# sự thiếu hiểu biết đó. Đo trên ground truth: tốc độ ở phân vị 99,9% là
# 33 m/s, nên +-2 sigma của 15 m/s phủ gần trọn dải tốc độ quan sát được.
INITIAL_POSITION_STD: Final[float] = 2.0
INITIAL_VELOCITY_STD: Final[float] = 15.0

# WI-2.2 — LỰA CHỌN KỸ THUẬT, ĐO TỪ DỮ LIỆU: bán kính ghép nối khi theo vết
# hình học cục bộ phía sender để suy ra vận tốc bằng sai phân hữu hạn (bản
# thảo mục 8 mô tả cách làm nhưng không cho ngưỡng).
#
# Đo trên ground truth: một xe dịch chuyển giữa 2 frame liên tiếp là 2,82 m ở
# phân vị 99% (4,36 m ở 99,9%); trong khi khoảng cách giữa hai xe KHÁC NHAU
# trong cùng frame chỉ 2,29 m ở phân vị 1%. Hai dải này CHỒNG LẤN nên không
# có ngưỡng hoàn hảo.
#
# Chọn 3,0 m — thiên về "thà bỏ sót còn hơn ghép nhầm": bỏ sót chỉ khiến vận
# tốc ở trạng thái "chưa biết" (đã có nhánh xử lý riêng, độ bất định được nới
# rộng), còn ghép nhầm sang xe khác sẽ tạo ra vận tốc rác mà lại gán cho nó
# độ tin cậy cao — sai lầm tệ hơn nhiều.
GEOMETRIC_ASSOCIATION_GATE_METERS: Final[float] = 3.0

# WI-2.3 — LỰA CHỌN KỸ THUẬT: bán kính ghép nối tối đa khi gán quan sát của
# XE vào track bằng Hungarian.
#
# ⚠️ ĐỌC KỸ: bản thảo mục 3.2 KHÔNG nêu ngưỡng nào cho bước này. Nguyên văn:
#     "...processes the vehicle observations through Hungarian association
#      using Euclidean center distance. Unmatched observations spawn tracks.
#      UAV candidates are evaluated sequentially and associated to the
#      nearest receiver track WITHIN A 5-M GATE."
# Con số 5 m được khoá cho ghép nối **UAV** (xem UAV_ASSOCIATION_GATE_METERS),
# KHÔNG phải cho ghép nối xe. Vì vậy đây là hằng số riêng, KHÔNG được trích
# dẫn là "theo bản thảo".
#
# Vì sao vẫn cần một ngưỡng: không có nó thì Hungarian sẽ gán bừa một track
# cách 200 m vào một quan sát, chỉ vì đó là phương án làm tổng chi phí nhỏ
# nhất. Chọn 5 m theo tiền lệ bản tham chiếu `src/rba_v2u` (dùng chung một
# `association_threshold_m = 5.0` cho cả hai loại ghép nối) và để nhất quán
# với ngưỡng mà bản thảo đã khoá cho UAV.
VEHICLE_ASSOCIATION_GATE_METERS: Final[float] = 5.0

# WI-2.2 — LỰA CHỌN KỸ THUẬT, ĐO TỪ DỮ LIỆU: số frame lùi lại khi lấy sai phân
# vị trí để ước lượng vận tốc.
#
# Đo sai số vận tốc so với ground truth trên detection thật:
#     lùi 1 frame : trung vị 1,60 m/s · 90% 4,27   (n=7.794)
#     lùi 3 frame : trung vị 0,66 m/s · 90% 1,79   (n=6.085)
#     lùi 5 frame : trung vị 0,51 m/s · 90% 1,34   (n=4.758)
#     trung tâm   : trung vị 0,91 m/s · 90% 2,47   (n=7.392)
#
# Chọn 3: tốt hơn 2,4 lần so với lùi 1 frame, và tốt hơn cả sai phân TRUNG TÂM
# (0,66 so với 0,91) — trong khi sai phân trung tâm phải dùng vị trí ở frame
# TƯƠNG LAI, điều mà một UAV đang bay không thể biết. Lùi 5 frame chính xác
# hơn chút nhưng độ trễ 0,5 s và mất 22% số mẫu ghép được.
VELOCITY_DIFFERENCE_FRAMES: Final[int] = 3

# WI-2.1/WI-3.5 — LỰA CHỌN KỸ THUẬT (học từ bản tham chiếu src/rba_v2u): giá
# trị đánh dấu "track này CHƯA BAO GIỜ nhận cập nhật từ UAV".
#
# Vì sao cần: nếu khởi tạo bộ đếm bằng 0 thì một track 200 frame chưa từng
# nhận tin UAV sẽ cho cùng giá trị với một track vừa nhận tin cách đây 200
# frame — hai tình huống khác hẳn nhau về ý nghĩa hợp tác lại không phân biệt
# được ở feature 5. Dùng một mốc lớn giúp Random Forest tách bạch hai nhóm
# (cây quyết định chỉ cần một ngưỡng, không bị ảnh hưởng bởi độ lớn giá trị).
NEVER_RECEIVED_EXTERNAL_UPDATE: Final[int] = 10_000

# WI-1.0 — LỰA CHỌN KỸ THUẬT: tỉ lệ frame dùng được tối thiểu để một sequence
# được nhận vào manifest. Lấy theo tiền lệ của công cụ audit cũ trong dự án
# (tools/audit_v2u4real.py, mặc định --minimum-pair-rate 0.95). Hướng dẫn tối
# ưu tài nguyên mục 6 nhấn mạnh: nếu pair rate thấp thì KHÔNG hạ ngưỡng để ép
# qua, mà phải truy nguyên nhân (thiếu archive, sai đường dẫn).
MINIMUM_PAIR_RATE: Final[float] = 0.95

# --- Chặn trên cho nhóm Innovation khi không có track hợp lệ (WI-3.7/3.8) ---
#
# Bản thảo mục 4.1: "If no valid track exists, the implementation assigns the
# initial receiver uncertainty and **a bounded large innovation**." Bản thảo
# yêu cầu giá trị bị CHẶN nhưng không cho con số — đây là LỰA CHỌN KỸ THUẬT.
#
# Đã đo trên toàn bộ 16.712 UAV candidate (34 sequence):
#   - 80,80% ghép được track trong gate 5 m: khoảng cách trung vị 0,48 m.
#   - 19,20% KHÔNG ghép được: khoảng cách tới track gần nhất có trung vị
#     17,89 m, p90 = 36,03 m, p99 = 55,24 m, max 67,28 m.
#   - Số candidate mà danh sách track HOÀN TOÀN RỖNG: 0. Nên nhánh "không có
#     track" trên thực tế luôn là "có track nhưng ngoài gate".
#
# Chọn 50,0 m vì: (a) trùng tiền lệ của bản tham chiếu `src/rba_v2u`
# (`tracker.py:132` dùng 50.0 khi innovation không hữu hạn); (b) nằm trên
# p90 của nhóm ngoài gate nên giữ nguyên được thông tin "lệch bao nhiêu" cho
# 97,7% nhóm đó; (c) vẫn thực sự là một chặn — nó cắt 2,3% nhóm ngoài gate
# (0,44% tổng số dòng), đúng những trường hợp xa tới mức con số chính xác
# không còn mang thông tin gì.
INNOVATION_NORM_BOUND: Final[float] = 50.0

# NIS_BOUND KHÔNG phải tham số tự do — nó là hệ quả số học của các hằng số
# trên, đúng như kế hoạch đã định (feature_plan.md mục 8, điểm 4).
#
# Feature 8 (bản thảo mục 4.1) = ||delta_p||^2 / (sigma_receiver_pos^2 +
# sigma_candidate_pos^2). Tử số bị chặn bởi INNOVATION_NORM_BOUND^2. Mẫu số
# nhỏ nhất có thể đạt được ở nhánh không có track là
# position_std(P0)^2 + sigma_p,min^2, trong đó position_std(P0) =
# sqrt((P0_xx + P0_yy)/2) = INITIAL_POSITION_STD và sigma_p,min = 0,25 m
# (sàn của công thức bản thảo). Vậy:
#
#     NIS_BOUND = 50^2 / (2,0^2 + 0,25^2) = 2500 / 4,0625 = 615,38...
#
# Đặt thành hằng số dẫn xuất để nếu ai đó đổi INNOVATION_NORM_BOUND thì chặn
# này tự đi theo, không bị bỏ quên. Đã kiểm: nhánh CÓ track cũng không vượt
# được giá trị này (tử số <= gate^2 = 25, mẫu số >= sigma_p,min^2 = 0,0625,
# nên tối đa 400 < 615,4), vì vậy đây là chặn toàn cục thật sự.
NIS_BOUND: Final[float] = INNOVATION_NORM_BOUND**2 / (
    INITIAL_POSITION_STD**2 + SENDER_POSITION_SIGMA_FLOOR**2
)


# ---------------------------------------------------------------------------
# C. Tham số CHƯA KHÓA — bản thảo không nêu số, chưa tự quyết định.
#    Truy cập các tên dưới đây sẽ raise NotImplementedError qua __getattr__
#    (PEP 562), để không có module nào âm thầm dùng một giá trị đoán mò.
# ---------------------------------------------------------------------------

_CHUA_KHOA: Final[dict[str, str]] = {}


def __getattr__(name: str) -> None:
    """Chặn truy cập tham số chưa khóa, raise lỗi rõ ràng thay vì đoán số.

    Cơ chế PEP 562 (module-level __getattr__): kích hoạt cả khi dùng
    `import constants; constants.TEN_THAM_SO` lẫn `from constants import
    TEN_THAM_SO` — không có cách nào lách qua để lấy giá trị mặc định ngầm.

    Tham số:
        name: Tên thuộc tính đang được truy cập nhưng không tìm thấy bằng
            cơ chế tra cứu module thông thường.

    Ngoại lệ:
        NotImplementedError: nếu `name` là một tham số đã biết là chưa khóa
            (nằm trong `_CHUA_KHOA`) — kèm lý do và tham chiếu feature_plan.md.
        AttributeError: nếu `name` không tồn tại trong module này dưới bất
            kỳ hình thức nào (hành vi chuẩn của Python khi attribute không
            tồn tại).
    """
    if name in _CHUA_KHOA:
        raise NotImplementedError(
            f"Tham số '{name}' CHƯA được khóa số cụ thể. {_CHUA_KHOA[name]}"
        )
    raise AttributeError(f"module 'constants' không có thuộc tính '{name}'")
