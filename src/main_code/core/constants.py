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
OFFLINE_GT_MATCH_GATE_METERS: Final[float] = 5.0

# feature_plan.md mục 2.2 — LỰA CHỌN KỸ THUẬT: tỉ lệ chia 25 sequence
# `data/v2u4real_dataset/train` thành utility_train/utility_calibration,
# xấp xỉ 2:1 theo tinh thần bản thảo mục 5.1 (không dùng OOB — xem lý do
# đầy đủ trong feature_plan.md mục 2.2).
UTILITY_TRAIN_SEQUENCE_COUNT: Final[int] = 17
UTILITY_CALIBRATION_SEQUENCE_COUNT: Final[int] = 8

# WI-1.0 — LỰA CHỌN KỸ THUẬT: tỉ lệ frame dùng được tối thiểu để một sequence
# được nhận vào manifest. Lấy theo tiền lệ của công cụ audit cũ trong dự án
# (tools/audit_v2u4real.py, mặc định --minimum-pair-rate 0.95). Hướng dẫn tối
# ưu tài nguyên mục 6 nhấn mạnh: nếu pair rate thấp thì KHÔNG hạ ngưỡng để ép
# qua, mà phải truy nguyên nhân (thiếu archive, sai đường dẫn).
MINIMUM_PAIR_RATE: Final[float] = 0.95


# ---------------------------------------------------------------------------
# C. Tham số CHƯA KHÓA — bản thảo không nêu số, chưa tự quyết định.
#    Truy cập các tên dưới đây sẽ raise NotImplementedError qua __getattr__
#    (PEP 562), để không có module nào âm thầm dùng một giá trị đoán mò.
# ---------------------------------------------------------------------------

_CHUA_KHOA: Final[dict[str, str]] = {
    "PROCESS_NOISE_ACCEL_VARIANCE": (
        "Phương sai nhiễu gia tốc (Q) trong mô hình white-acceleration của "
        "Kalman prediction — feature_plan.md mục 8, điểm 1. Bản thảo không "
        "cho số cụ thể; cần chọn trước khi hoàn thiện WI-2.1."
    ),
    "INITIAL_TRACK_COVARIANCE": (
        "Hiệp phương sai khởi tạo (P0) khi spawn track mới hoặc khi UAV "
        "candidate không có track hợp lệ — feature_plan.md mục 8, điểm 4. "
        "Cần chọn trước khi hoàn thiện WI-2.3/WI-3.17."
    ),
    "INNOVATION_NORM_BOUND": (
        "Giá trị chặn trên cho innovation_norm khi không có track hợp lệ "
        "(feature 7) — feature_plan.md mục 8, điểm 4. Cần chọn trước khi "
        "hoàn thiện WI-3.7."
    ),
    "NIS_BOUND": (
        "Giá trị chặn trên cho nis khi không có track hợp lệ (feature 8) — "
        "feature_plan.md mục 8, điểm 4. Cần chọn trước khi hoàn thiện WI-3.8."
    ),
}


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
