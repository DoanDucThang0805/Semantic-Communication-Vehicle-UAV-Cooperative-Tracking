"""feature_builder.py — Gộp 16 feature thành vector phi_{t,j} cho một candidate.

Thuộc: Nhóm 3, WI-3.17 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 4.1 và Bảng 2; thứ tự cột do
`core.schema.FEATURE_COLUMNS` khoá (WI-0.2).

Vai trò:
    Đây là **cửa duy nhất** để phần còn lại của hệ thống lấy được vector đặc
    trưng. Nhóm 6 (build bảng), Nhóm 7 (huấn luyện) và Nhóm 8 (suy luận) đều
    phải gọi qua đây, không được tự ghép 16 số. Lý do: bản thảo yêu cầu
    chính sách lúc suy luận dùng **đúng** phân bố đặc trưng như lúc huấn
    luyện; hai đường ghép song song là cách chắc chắn nhất để chúng trôi
    lệch nhau mà mọi test đơn lẻ vẫn xanh.

    Hàm này KHÔNG tự chạy tracker, KHÔNG tự đọc cache, KHÔNG tự sinh kịch
    bản kênh — nó nhận sẵn mọi thứ và chỉ làm một việc: ghép đúng thứ tự.
    Giữ nó thuần như vậy để cập nhật giả định (WI-4.3) gọi lại được an toàn.

Ràng buộc G0 (bản thảo mục 4.1):
    *"The vector excludes ground-truth identity, ground-truth state, oracle
    gain, and the beneficial-update label."*

    Chữ ký hàm là lớp phòng vệ đầu tiên: nó **không có tham số nào** mang
    ground truth, nên không tồn tại đường để một giá trị như vậy lọt vào.

Xử lý tập trung ca biên "không có track hợp lệ":
    Kế hoạch WI-3.17 yêu cầu nhánh `track is None` được cài **một lần** ở
    đây thay vì rải ra 5 feature. Đã làm hơn thế: mỗi feature nhóm A vẫn tự
    nhận `track: Track | None` và cùng gọi `hiep_phuong_sai_hien_hanh`, nên
    ca biên được xử lý ở **đúng một hàm** (WI-3.1) chứ không phải năm chỗ.
    Hàm này chỉ cần truyền `None` xuống là mọi feature tự đúng — không có
    nhánh `if` nào ở đây cho nhóm A. Ít nhánh hơn thì ít chỗ sai hơn.

Phụ thuộc module nội bộ:
    main_code.core.schema, main_code.features.{receiver_belief, innovation,
    sender, channel}, main_code.tracking.{receiver_tracker, measurement},
    main_code.channel.channel_scenario.

Không được phụ thuộc ngược:
    TUYỆT ĐỐI không import main_code.labels (ràng buộc G0).

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Không có — hàm thuần, không sửa `track` hay `measurement` truyền vào.
"""

from __future__ import annotations

import numpy as np

from main_code.channel.channel_scenario import ChannelScenario
from main_code.core.constants import PACKET_TOTAL_BITS
from main_code.core.schema import PolicyFeatures
from main_code.features.channel import (
    feature_13_snr_db,
    feature_14_p_loss,
    feature_15_delay_ratio,
    feature_16_message_bits_ratio,
)
from main_code.features.innovation import feature_7_innovation_norm, feature_8_nis
from main_code.features.receiver_belief import (
    feature_1_receiver_cov_trace,
    feature_2_position_std,
    feature_3_velocity_std,
    feature_4_track_age,
    feature_5_time_since_external_update,
    feature_6_receiver_speed,
)
from main_code.features.sender import (
    feature_9_candidate_sigma_pos,
    feature_10_candidate_sigma_vel,
    feature_11_candidate_confidence,
    feature_12_sender_receiver_distance,
)
from main_code.tracking.measurement import Measurement
from main_code.tracking.receiver_tracker import Track


def build_features(
    track: Track | None,
    measurement: Measurement,
    khoang_cach_track_gan_nhat: float | None,
    scenario: ChannelScenario,
    ego_speed_kmh: float,
    receiver_pose: np.ndarray,
    sender_pose: np.ndarray,
    payload_bits: int = PACKET_TOTAL_BITS,
) -> PolicyFeatures:
    """Dựng vector 16 đặc trưng cho MỘT UAV candidate tại MỘT frame.

    Thứ tự tính có ràng buộc phụ thuộc thật, không tuỳ tiện: feature 8 cần
    kết quả của feature 7 (tử số), feature 2 (mẫu số) và feature 9 (mẫu số).
    Vì vậy ba cái đó được tính trước và **truyền lại** cho feature 8, thay
    vì feature 8 tự tính lại — để không tồn tại hai đường tính ra cùng một
    số.

    Tham số:
        track: Track receiver `i(j)` mà candidate được ghép vào (WI-2.4),
            hoặc **None** nếu không có track nào trong gate 5 m. `None` là
            tình huống thường gặp (19,20% candidate trên dữ liệu thật), mọi
            feature nhóm A và B đều xử lý được.
        measurement: Quan sát của candidate, dựng ở WI-2.2 — nguồn của cả 3
            feature 9, 10, 11.
        khoang_cach_track_gan_nhat: `KetQuaGhepUAV.khoang_cach` (WI-2.4),
            khoảng cách tới track gần nhất kể cả khi ngoài gate. None chỉ
            khi danh sách track hoàn toàn rỗng.
        scenario: Kịch bản kênh đang active (WI-5.1) — nguồn của feature
            13, 14, 15.
        ego_speed_kmh: `ego_speed` của agent 1 đọc từ YAML, đơn vị **km/h**
            (đã kiểm chứng đơn vị, xem feature 6).
        receiver_pose: `lidar_pose` của agent 1, cho feature 12.
        sender_pose: `lidar_pose` của agent 2, cho feature 12.
        payload_bits: Số bit gói tin, cho feature 16. Mặc định 208.

    Trả về:
        `PolicyFeatures` — 16 trường theo đúng thứ tự `FEATURE_COLUMNS`.

    Tác dụng phụ:
        Không có.
    """
    # --- Nhóm A: niềm tin bên nhận (đều nhận track có thể là None) ---
    receiver_cov_trace = feature_1_receiver_cov_trace(track)
    position_std = feature_2_position_std(track)
    velocity_std = feature_3_velocity_std(track)
    track_age = feature_4_track_age(track)
    time_since_external_update = feature_5_time_since_external_update(track)
    receiver_speed = feature_6_receiver_speed(ego_speed_kmh)

    # --- Nhóm C tính trước nhóm B: feature 8 cần feature 9 ở mẫu số ---
    candidate_sigma_pos = feature_9_candidate_sigma_pos(measurement)
    candidate_sigma_vel = feature_10_candidate_sigma_vel(measurement)
    candidate_confidence = feature_11_candidate_confidence(measurement)
    sender_receiver_distance = feature_12_sender_receiver_distance(
        receiver_pose, sender_pose
    )

    # --- Nhóm B: bất đồng giữa hai phía ---
    innovation_norm = feature_7_innovation_norm(
        track=track,
        khoang_cach_track_gan_nhat=khoang_cach_track_gan_nhat,
    )
    nis = feature_8_nis(
        innovation_norm=innovation_norm,
        position_std=position_std,
        candidate_sigma_pos=candidate_sigma_pos,
    )

    # --- Nhóm D: điều kiện kênh ---
    return PolicyFeatures(
        receiver_cov_trace=receiver_cov_trace,
        position_std=position_std,
        velocity_std=velocity_std,
        track_age=track_age,
        time_since_external_update=time_since_external_update,
        receiver_speed=receiver_speed,
        innovation_norm=innovation_norm,
        nis=nis,
        candidate_sigma_pos=candidate_sigma_pos,
        candidate_sigma_vel=candidate_sigma_vel,
        candidate_confidence=candidate_confidence,
        sender_receiver_distance=sender_receiver_distance,
        snr_db=feature_13_snr_db(scenario),
        p_loss=feature_14_p_loss(scenario),
        delay_ratio=feature_15_delay_ratio(scenario),
        message_bits_ratio=feature_16_message_bits_ratio(payload_bits),
    )
