"""Đo **giá trị** của một tin nhắn từ UAV đối với xe, và mô tả tin đó bằng
các đặc trưng mà xe thật sự quan sát được.

Đây là trái tim của đề tài. Hai việc tách bạch:

1. :func:`counterfactual_utility` -- nhãn học máy, tính **ngoại tuyến**, được
   phép nhìn đáp án (ground truth). Nó trả lời: "nếu xe nhận tin này thì sai
   số vị trí giảm đi bao nhiêu mét?". Cách tính là phản thực: đo sai số hiện
   tại, nhân bản track, áp thử cập nhật, đo lại sai số, lấy hiệu.

2. :func:`candidate_features` -- đầu vào cho mô hình, tính **trực tuyến**,
   **tuyệt đối không** được nhìn ground truth. Chỉ gồm những gì xe biết tại
   thời điểm quyết định: độ bất định của track, độ lệch giữa tin nhận được và
   dự đoán, độ tin cậy phía gửi, và điều kiện kênh truyền.

Ranh giới giữa 2 nhóm là điều kiện sống còn của nghiên cứu (gate G0 trong bản
thảo: "no ground-truth field enters online features, association, or payload").
:func:`assert_no_leakage` kiểm tra ranh giới đó bằng code, và có test riêng.

Ý tưởng nền: một tin có ích **không** phải vì phía gửi tự tin, mà vì nó làm
thay đổi niềm tin của phía nhận. Detection rất chắc chắn về một vật thể mà xe
đang bám tốt thì gần như vô giá trị; detection tầm tầm về một vật thể xe vừa
mất dấu lại rất đáng gửi.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .tracking import NEVER_UPDATED_EXTERNALLY, KalmanTracker, Track

# Phạt khi xe hoàn toàn chưa có track nào cho vật thể: coi như đang sai 10 m.
# Nhờ vậy tin "phát hiện vật thể mới" cũng có utility dương, thay vì bị bỏ qua.
MISS_PENALTY_M = 10.0

# Kích thước gói tin ngữ nghĩa (bit), theo bản thảo: 203 bit trường dữ liệu
# được đệm lên 208 bit cho tròn byte.
PACKET_BITS = 208

# Mốc quy đổi số bit về thang [0, 1] cho mô hình. Chọn cố định để đặc trưng
# không đổi ý nghĩa giữa các lần chạy.
BITS_NORMALIZER = 1200.0

# Hạn chót gói tin (ms): tới muộn hơn mức này thì coi như mất.
DEADLINE_MS = 120.0

# Thứ tự cột đặc trưng, cố định để mô hình huấn luyện và lúc chạy khớp nhau.
FEATURE_COLUMNS = [
    # Niềm tin của xe về vật thể
    "receiver_cov_trace",
    "receiver_pos_std",
    "receiver_vel_std",
    "track_age",
    "time_since_external",
    "receiver_speed",
    # Mức "bất ngờ" của tin so với dự đoán
    "innovation_norm",
    "nis",
    # Thông tin phía gửi tự khai báo
    "sender_sigma_pos",
    "sender_sigma_vel",
    "sender_confidence",
    "agent_distance_m",
    # Điều kiện kênh truyền
    "snr_db",
    "p_loss",
    "delay_ratio",
    "message_bits_ratio",
]

# Những trường tuyệt đối không được xuất hiện trong đặc trưng: chúng chỉ tồn
# tại nhờ có đáp án, nên nếu lọt vào thì mô hình "học vẹt" và kết quả vô nghĩa.
FORBIDDEN_FEATURE_COLUMNS = frozenset(
    {
        "object_id",
        "source_object_id",
        "truth_x",
        "truth_y",
        "utility",
        "utility_target",
        "beneficial",
        "oracle_gain",
    }
)


@dataclass(frozen=True)
class ChannelState:
    """Điều kiện kênh truyền tại thời điểm cân nhắc gửi tin.

    Attributes:
        snr_db: Tỷ số tín hiệu trên nhiễu (dB).
        p_loss: Xác suất mất gói, trong [0, 1].
        delay_ms: Độ trễ dự kiến (ms).
        agent_distance_m: Khoảng cách giữa xe và UAV (m).
    """

    snr_db: float = 10.0
    p_loss: float = 0.0
    delay_ms: float = 20.0
    agent_distance_m: float = 0.0


def assert_no_leakage(feature_columns: list[str]) -> None:
    """Chặn cứng việc đưa thông tin từ đáp án vào đặc trưng.

    Raises:
        ValueError: Nếu có cột nào nằm trong :data:`FORBIDDEN_FEATURE_COLUMNS`.
    """
    leaked = sorted(set(feature_columns) & FORBIDDEN_FEATURE_COLUMNS)
    if leaked:
        raise ValueError(
            f"Đặc trưng chứa thông tin từ ground truth: {leaked}. "
            "Mô hình chỉ được dùng thứ xe quan sát được lúc chạy thật."
        )


def _innovation_and_nis(
    track: Track, detection: dict
) -> tuple[float, float]:
    """Độ lệch giữa tin nhận được và vị trí xe đang dự đoán.

    ``innovation_norm`` là khoảng cách (m). ``nis`` (normalized innovation
    squared) chuẩn hoá độ lệch đó theo mức bất định hiện có: cùng một độ lệch
    2 m sẽ rất đáng ngờ nếu xe đang rất chắc chắn, nhưng bình thường nếu xe
    đang mơ hồ.
    """
    measurement = np.array([float(detection["x"]), float(detection["y"])])
    innovation = measurement - track.position
    innovation_norm = float(np.linalg.norm(innovation))

    sigma_pos = float(detection.get("sigma_pos", 1.0))
    innovation_covariance = track.covariance[:2, :2] + np.eye(2) * sigma_pos**2
    nis = float(innovation @ np.linalg.solve(innovation_covariance, innovation))
    return innovation_norm, nis


def candidate_features(
    track: Track | None,
    detection: dict,
    channel: ChannelState,
    tracker: KalmanTracker,
) -> dict:
    """Mô tả một tin ứng viên bằng đúng những gì xe biết tại thời điểm đó.

    Args:
        track: Track mà tin này khớp vào, hoặc ``None`` nếu xe chưa từng thấy
            vật thể đó (tin sẽ tạo track mới).
        detection: Quan sát từ UAV; cần ``x``, ``y``; tuỳ chọn ``sigma_pos``,
            ``sigma_vel``, ``confidence``.
        channel: Điều kiện kênh truyền.
        tracker: Dùng để lấy tham số mặc định khi chưa có track.

    Returns:
        Dict có đúng các khoá trong :data:`FEATURE_COLUMNS`.
    """
    if track is None:
        # Chưa có track: xe hoàn toàn mù về vật thể này. Dùng mức bất định
        # khởi tạo của tracker, và một innovation lớn nhưng hữu hạn để mô hình
        # vẫn so sánh được giữa các ứng viên.
        cov_trace = 2.0 * tracker.initial_position_std**2 + (
            2.0 * tracker.initial_velocity_std**2
        )
        receiver_pos_std = tracker.initial_position_std
        receiver_vel_std = tracker.initial_velocity_std
        track_age = 0
        time_since_external = NEVER_UPDATED_EXTERNALLY
        receiver_speed = 0.0
        innovation_norm = MISS_PENALTY_M
        nis = MISS_PENALTY_M**2 / max(receiver_pos_std**2, 1e-6)
    else:
        cov_trace = float(np.trace(track.covariance))
        receiver_pos_std = track.position_std_m
        receiver_vel_std = float(
            np.sqrt(max(np.trace(track.covariance[2:, 2:]) / 2.0, 0.0))
        )
        track_age = track.age
        time_since_external = track.frames_since_external
        receiver_speed = float(np.linalg.norm(track.velocity))
        innovation_norm, nis = _innovation_and_nis(track, detection)

    features = {
        "receiver_cov_trace": float(cov_trace),
        "receiver_pos_std": float(receiver_pos_std),
        "receiver_vel_std": float(receiver_vel_std),
        "track_age": float(track_age),
        "time_since_external": float(time_since_external),
        "receiver_speed": float(receiver_speed),
        "innovation_norm": float(innovation_norm),
        # Chặn trên để một ngoại lệ không kéo lệch toàn bộ thang đặc trưng.
        "nis": float(min(nis, 1e6)),
        "sender_sigma_pos": float(detection.get("sigma_pos", 1.0)),
        "sender_sigma_vel": float(detection.get("sigma_vel", 1.0)),
        "sender_confidence": float(detection.get("confidence", 1.0)),
        "agent_distance_m": float(channel.agent_distance_m),
        "snr_db": float(channel.snr_db),
        "p_loss": float(channel.p_loss),
        "delay_ratio": float(channel.delay_ms) / DEADLINE_MS,
        "message_bits_ratio": PACKET_BITS / BITS_NORMALIZER,
    }
    assert_no_leakage(list(features))
    return features


def counterfactual_utility(
    track: Track | None,
    detection: dict,
    truth_xy: np.ndarray,
    tracker: KalmanTracker,
) -> float:
    """Sai số vị trí giảm được bao nhiêu mét nếu xe nhận tin này.

    Chỉ dùng khi **tạo dữ liệu huấn luyện**, vì cần biết vị trí thật. Cách
    tính là phản thực (counterfactual):

    1. ``before`` -- khoảng cách từ ước lượng hiện tại tới vị trí thật;
    2. nhân bản track rồi áp thử cập nhật Kalman với tin của UAV;
    3. ``after`` -- khoảng cách sau khi cập nhật;
    4. utility = ``before - after``. Dương nghĩa là tin có ích.

    Chỉ nhân bản **một track** thay vì cả tracker: cập nhật Kalman chỉ tác động
    tới track được khớp, nên kết quả tương đương mà rẻ hơn nhiều.

    Args:
        track: Track khớp với tin, hoặc ``None`` nếu xe chưa có track nào.
        detection: Quan sát từ UAV.
        truth_xy: Vị trí thật ``[x, y]`` của vật thể (chỉ dùng ngoại tuyến).
        tracker: Dùng để tạo track giả định khi ``track`` là ``None``.

    Returns:
        Mức giảm sai số, đơn vị mét. Có thể âm nếu tin làm xe lệch đi.
    """
    truth_xy = np.asarray(truth_xy, dtype=float)[:2]
    measurement = np.array([float(detection["x"]), float(detection["y"])])
    sigma_pos = float(detection.get("sigma_pos", 1.0))

    if track is None:
        # Xe chưa biết gì về vật thể này: coi như đang sai MISS_PENALTY_M.
        # Nhận tin sẽ tạo track mới, đặt ngay tại vị trí UAV báo.
        before = MISS_PENALTY_M
        after = float(np.linalg.norm(measurement - truth_xy))
        return before - after

    before = float(np.linalg.norm(track.position - truth_xy))
    hypothetical = copy.deepcopy(track.kalman_filter)
    hypothetical.update(measurement, R=np.eye(2) * sigma_pos**2)
    after = float(np.linalg.norm(np.asarray(hypothetical.x).reshape(-1)[:2] - truth_xy))
    return before - after


def is_beneficial(utility_m: float, threshold_m: float = 0.02) -> bool:
    """Tin có đáng gửi không, dạng nhãn nhị phân.

    Chỉ dùng để báo cáo AUROC trên tập validation; mô hình hồi quy vẫn học
    trực tiếp giá trị utility liên tục.
    """
    return bool(utility_m > threshold_m)
