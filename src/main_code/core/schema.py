"""schema.py — Định nghĩa cột, kiểu dữ liệu và cấu trúc bảng candidate dùng chung.

Thuộc: Nhóm 0, WI-0.2 (work_breakdown.md).
Định nghĩa/công thức gốc: feature_plan.md mục 1 (một hàng dữ liệu huấn luyện
là gì), mục 5 (16 feature), mục 2 (các split).

Vai trò:
    Là nguồn sự thật duy nhất cho: tên 16 cột feature (đúng thứ tự và đúng 4
    nhóm A/B/C/D theo bản thảo), tên cột metadata/nhãn, danh sách split hợp
    lệ, danh sách cột bị cấm xuất hiện trong feature (ràng buộc G0), và các
    dataclass biểu diễn 1 vector feature (PolicyFeatures) / 1 hàng candidate
    (CandidateRow). Mọi module khác trong main_code phải import hằng số/kiểu
    dữ liệu từ đây, không tự định nghĩa lại tên cột ở nơi khác.

Phụ thuộc module nội bộ:
    Không có (module nền, không phụ thuộc module main_code nào khác).

Không được phụ thuộc ngược:
    Không module nào được sửa các hằng số trong file này khi runtime — đây
    là cấu hình cố định, chỉ sửa bằng cách chỉnh trực tiếp mã nguồn kèm cập
    nhật feature_plan.md tương ứng.

Ràng buộc dữ liệu:
    Không áp dụng (module không đọc/ghi dữ liệu thật, chỉ định nghĩa cấu
    trúc).

Tác dụng phụ:
    Không có — toàn bộ nội dung file là hằng số bất biến và dataclass
    `frozen=True`, cùng các hàm thuần kiểm tra/chuyển đổi.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Final, Literal

import numpy as np

# ---------------------------------------------------------------------------
# 1. Danh sách split hợp lệ (feature_plan.md mục 2)
# ---------------------------------------------------------------------------

# "utility_train"/"utility_calibration": 2 tập con của thư mục dataset gốc
# `train`, dùng để fit Random Forest và chọn ngưỡng tau (feature_plan.md
# mục 2.2). "val_eval": thư mục dataset gốc `val`, chỉ dùng đánh giá cuối,
# KHÔNG bao giờ đi vào utility_label.py / fit model (feature_plan.md mục 2.4).
SplitName = Literal["utility_train", "utility_calibration", "val_eval", "test"]

VALID_SPLITS: Final[tuple[SplitName, ...]] = (
    "utility_train",
    "utility_calibration",
    "val_eval",
    "test",
)

# Chỉ 2 split này được phép xuất hiện trong bảng candidate dùng để fit RF /
# chọn ngưỡng tau (feature_plan.md mục 2.3). "val_eval" và "test" tuyệt đối
# không được lẫn vào đây.
UTILITY_TRAINING_SPLITS: Final[tuple[SplitName, ...]] = (
    "utility_train",
    "utility_calibration",
)


# ---------------------------------------------------------------------------
# 2. 16 cột feature — đúng thứ tự Nhóm A (6) -> B (2) -> C (4) -> D (4)
#    (feature_plan.md mục 5; khớp thứ tự WI-3.1 .. WI-3.16 work_breakdown.md)
# ---------------------------------------------------------------------------

RECEIVER_BELIEF_COLUMNS: Final[tuple[str, ...]] = (
    "receiver_cov_trace",  # feature 1 — tr(P)
    "position_std",  # feature 2 — LỰA CHỌN KỸ THUẬT (mục 8-2)
    "velocity_std",  # feature 3 — LỰA CHỌN KỸ THUẬT (mục 8-2)
    "track_age",  # feature 4 — đơn vị: LỰA CHỌN (mục 8-3)
    "time_since_external_update",  # feature 5 — đơn vị: LỰA CHỌN (mục 8-3)
    "receiver_speed",  # feature 6 — LỰA CHỌN KỸ THUẬT
)

INNOVATION_COLUMNS: Final[tuple[str, ...]] = (
    "innovation_norm",  # feature 7 — khóa theo bản thảo (eq. 5, dạng center)
    "nis",  # feature 8 — dạng xấp xỉ khóa theo bản thảo mục 4.1
)

SENDER_COLUMNS: Final[tuple[str, ...]] = (
    "candidate_sigma_pos",  # feature 9  — khóa theo bản thảo
    "candidate_sigma_vel",  # feature 10 — khóa theo bản thảo
    "candidate_confidence",  # feature 11 — khóa theo bản thảo
    "sender_receiver_distance",  # feature 12 — LỰA CHỌN KỸ THUẬT (mục 8-5)
)

CHANNEL_COLUMNS: Final[tuple[str, ...]] = (
    "snr_db",  # feature 13 — metadata kịch bản kênh
    "p_loss",  # feature 14 — metadata kịch bản kênh
    "delay_ratio",  # feature 15 — LỰA CHỌN KỸ THUẬT (mục 8-6)
    "message_bits_ratio",  # feature 16 — gần như hằng số (codec fixed-length)
)

# Thứ tự này là HỢP ĐỒNG bắt buộc: feature_builder.py phải trả về vector theo
# đúng thứ tự này; RF (Nhóm 7) phải fit theo đúng thứ tự này.
FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    *RECEIVER_BELIEF_COLUMNS,
    *INNOVATION_COLUMNS,
    *SENDER_COLUMNS,
    *CHANNEL_COLUMNS,
)

FEATURE_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "receiver_belief": RECEIVER_BELIEF_COLUMNS,
    "innovation": INNOVATION_COLUMNS,
    "sender": SENDER_COLUMNS,
    "channel": CHANNEL_COLUMNS,
}


# ---------------------------------------------------------------------------
# 3. Cột metadata và cột nhãn/chẩn đoán (feature_plan.md mục 1)
# ---------------------------------------------------------------------------

METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "sequence_id",
    "frame_id",
    "candidate_id",
    "split",
)

# loss_before/loss_after/utility: xem feature_plan.md mục 6.2 (ℓ⁻, ℓ⁺, u).
# beneficial: cờ nhị phân CHỈ dùng báo AUROC trên utility_calibration
# (feature_plan.md mục 6.4) — không bao giờ dùng làm target regression.
LABEL_COLUMNS: Final[tuple[str, ...]] = (
    "loss_before",
    "loss_after",
    "utility",
    "beneficial",
)


# ---------------------------------------------------------------------------
# 4. Danh sách cột bị cấm xuất hiện trong 16 feature (ràng buộc G0)
# ---------------------------------------------------------------------------

# feature_plan.md mục 0: "Không đưa GT ID, GT state, oracle gain hay nhãn
# beneficial vào 16 feature online, vào association online, hoặc vào
# payload". Danh sách này dùng để tự kiểm tra (WI-6.2), KHÔNG áp dụng cho
# toàn bảng candidate (loss_before/loss_after/utility/beneficial vẫn được
# phép là cột chẩn đoán riêng, tách khỏi FEATURE_COLUMNS).
FORBIDDEN_FEATURE_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "ground_truth_id",
        "ground_truth_object_id",
        "ground_truth_x",
        "ground_truth_y",
        "ground_truth_z",
        "ground_truth_yaw",
        "oracle_gain",
        "beneficial",
        "loss_before",
        "loss_after",
        "utility",
    }
)


def validate_feature_columns(columns: tuple[str, ...]) -> None:
    """Kiểm tra một tập tên cột feature có đúng ràng buộc G0 và đúng hợp đồng.

    Dùng ở WI-6.2 (kiểm tra ràng buộc G0 tự động) và trong test của
    feature_builder.py — gọi hàm này ngay sau khi build xong vector feature
    cho 1 candidate, trước khi ghi vào bảng candidate huấn luyện.

    Tham số:
        columns: Tuple tên cột đang được dùng làm đầu vào X cho Random
            Forest (feature_plan.md mục 1).

    Trả về:
        None. Hàm không trả giá trị, chỉ raise khi phát hiện vi phạm.

    Ngoại lệ:
        ValueError: nếu `columns` khác đúng thứ tự/tập hợp `FEATURE_COLUMNS`,
            hoặc nếu có bất kỳ cột nào nằm trong `FORBIDDEN_FEATURE_COLUMNS`.

    Ràng buộc:
        Đây là hàm thực thi trực tiếp ràng buộc G0 (feature_plan.md mục 0)
        — không được nới lỏng hay bỏ qua trong bất kỳ hoàn cảnh nào.
    """
    leaked = FORBIDDEN_FEATURE_COLUMNS.intersection(columns)
    if leaked:
        raise ValueError(
            f"Vi phạm ràng buộc G0: các cột sau không được xuất hiện trong "
            f"feature online: {sorted(leaked)}"
        )
    if tuple(columns) != FEATURE_COLUMNS:
        raise ValueError(
            "Tập/thứ tự cột feature không khớp hợp đồng FEATURE_COLUMNS. "
            f"Kỳ vọng: {FEATURE_COLUMNS}. Nhận được: {tuple(columns)}."
        )


def validate_split_for_utility_training(split: SplitName) -> None:
    """Kiểm tra một split có được phép dùng để fit RF / chọn ngưỡng tau không.

    Tham số:
        split: Tên split cần kiểm tra (một giá trị trong VALID_SPLITS).

    Trả về:
        None.

    Ngoại lệ:
        ValueError: nếu `split` không thuộc UTILITY_TRAINING_SPLITS — tức
            đang cố dùng "val_eval" hoặc "test" để build bảng huấn luyện RF,
            vi phạm feature_plan.md mục 2.3.
    """
    if split not in UTILITY_TRAINING_SPLITS:
        raise ValueError(
            f"Split '{split}' không được dùng để fit/hiệu chỉnh RF. "
            f"Chỉ cho phép: {UTILITY_TRAINING_SPLITS} (feature_plan.md mục 2.3)."
        )


# ---------------------------------------------------------------------------
# 5. Dataclass biểu diễn 1 vector feature (phi_{t,j}) và 1 hàng candidate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyFeatures:
    """Vector 16 feature receiver-conditioned (phi_{t,j}) cho 1 UAV candidate.

    Định nghĩa gốc: feature_plan.md mục 1 (phi_{t,j} thuộc R^16), mục 5 (chi
    tiết từng feature). Đây là kiểu dữ liệu trả về của feature_builder.py
    (WI-3.17), là đầu vào X (sau khi flatten bằng to_array()) cho Random
    Forest (Nhóm 7).

    Ràng buộc:
        Bất biến (frozen) — một khi đã tạo xong không được sửa. Không được
        gán trực tiếp giá trị có nguồn gốc từ ground truth vào bất kỳ field
        nào (ràng buộc G0).
    """

    # Nhóm A — Receiver belief (6)
    receiver_cov_trace: float
    position_std: float
    velocity_std: float
    track_age: float
    time_since_external_update: float
    receiver_speed: float
    # Nhóm B — Innovation (2)
    innovation_norm: float
    nis: float
    # Nhóm C — Sender (4)
    candidate_sigma_pos: float
    candidate_sigma_vel: float
    candidate_confidence: float
    sender_receiver_distance: float
    # Nhóm D — Channel (4)
    snr_db: float
    p_loss: float
    delay_ratio: float
    message_bits_ratio: float

    def to_array(self) -> np.ndarray:
        """Chuyển vector feature thành mảng numpy đúng thứ tự FEATURE_COLUMNS.

        Trả về:
            Mảng numpy 1 chiều, shape (16,), dtype float64, thứ tự phần tử
            khớp chính xác với hằng số FEATURE_COLUMNS ở trên.
        """
        ordered_values = tuple(getattr(self, name) for name in FEATURE_COLUMNS)
        return np.asarray(ordered_values, dtype=np.float64)

    @staticmethod
    def column_names() -> tuple[str, ...]:
        """Trả về tên 16 cột theo đúng thứ tự dùng trong to_array().

        Trả về:
            Tuple 16 tên cột, đồng nhất với hằng số FEATURE_COLUMNS.
        """
        return tuple(field.name for field in fields(PolicyFeatures))


@dataclass(frozen=True)
class CandidateRow:
    """Một hàng của bảng candidate huấn luyện RF: metadata + feature + nhãn.

    Định nghĩa gốc: feature_plan.md mục 1 (bảng logic:
    sequence_id | frame_id | candidate_id | phi1..phi16 | loss_before |
    loss_after | utility).

    Tham số các field nhãn (`loss_before`, `loss_after`, `utility`,
    `beneficial`) là Optional vì: khi build feature cho suy luận online
    (split "val_eval"/"test", không cần GT — feature_plan.md mục 2.4), các
    field này không tồn tại và phải để None, KHÔNG được gán 0.0 mặc định
    (0.0 là giá trị hợp lệ thật của utility trong trường hợp (c) mục 6.1,
    dùng None mới phân biệt được "không tính" và "tính ra bằng 0").

    Ràng buộc:
        Nếu split thuộc VALID_SPLITS nhưng KHÔNG thuộc UTILITY_TRAINING_SPLITS
        (tức "val_eval"/"test"), 4 field nhãn phải là None khi ghi vào bảng
        dùng để fit RF — hàm dựng bảng (candidate_dataset.py, WI-6.1) chịu
        trách nhiệm đảm bảo điều này, không phải dataclass này tự kiểm tra.
    """

    sequence_id: str
    frame_id: int
    candidate_id: str
    split: SplitName
    features: PolicyFeatures
    loss_before: float | None = None
    loss_after: float | None = None
    utility: float | None = None
    beneficial: bool | None = None
