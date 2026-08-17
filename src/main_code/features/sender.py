"""sender.py — Nhóm C: 4 feature mô tả phía GỬI (UAV) và hình học hai agent.

Thuộc: Nhóm 3, WI-3.9 .. WI-3.12 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 3.2 (công thức sigma) và Bảng 2 dòng "Sender":
    *"position/velocity uncertainty, confidence, agent distance"*.

Vai trò:
    Đây là nhóm đặc trưng mà **mọi phương pháp trong Bảng 1 của bản thảo đều
    đã có** — chất lượng của chính quan sát bên gửi. RBA-Update không bỏ
    chúng đi; luận điểm của bài là chúng **chưa đủ**, phải kết hợp với nhóm
    A và B. Vì vậy nhóm này phải được cài đúng và trung thực, để phép so
    sánh ablation ở mục 5.4 bản thảo có ý nghĩa.

Ba trong bốn feature ở đây là **đọc thẳng**, không tính toán gì thêm — đó là
chủ đích. Chỗ duy nhất cần cẩn thận là feature 10, xem docstring của nó.

Phụ thuộc module nội bộ:
    main_code.tracking.measurement (đọc `Measurement`, không sửa).

Không được phụ thuộc ngược:
    KHÔNG chạm ground truth (ràng buộc G0).

Ràng buộc dữ liệu:
    Không đọc đĩa — pose của hai agent do bên gọi cung cấp.

Tác dụng phụ:
    Không có — toàn hàm thuần.
"""

from __future__ import annotations

import numpy as np

from main_code.tracking.measurement import Measurement


def feature_9_candidate_sigma_pos(measurement: Measurement) -> float:
    """Feature 9 — `candidate_sigma_pos`: độ bất định VỊ TRÍ mà bên gửi khai báo.

    Công thức **KHOÁ theo bản thảo mục 3.2**: `sigma_p = max{0,25 ; 2,5(1-c)}`.
    Không tính lại ở đây — đọc thẳng `Measurement.sigma_pos` do WI-2.2 dựng,
    để chỉ tồn tại một nơi cài công thức này.

    An toàn tuyệt đối ở nhánh "chưa biết vận tốc": WI-2.2 chỉ nới rộng thành
    phần **vận tốc** của `R`, không đụng tới thành phần vị trí, nên
    `sigma_pos` luôn đúng bằng công thức bản thảo.

    Bản thảo mục 3.2 nói rõ đây là **proxy** suy từ điểm tin cậy, không phải
    hiệp phương sai đã hiệu chuẩn của detector. Đã đo mức độ bảo thủ của
    proxy này ở WI-2.6: `sigma_p` trung vị 1,565 m trong khi sai lệch thật
    giữa hai frame liên tiếp chỉ 0,155 m. Không sửa — bản thảo khoá.

    Tham số:
        measurement: Quan sát của candidate, dựng ở WI-2.2.

    Trả về:
        `sigma_p` (m), luôn >= 0,25.
    """
    return measurement.sigma_pos


def feature_10_candidate_sigma_vel(measurement: Measurement) -> float:
    """Feature 10 — `candidate_sigma_vel`: độ bất định VẬN TỐC bên gửi khai báo.

    Công thức **KHOÁ theo bản thảo mục 3.2**: `sigma_v = max{0,5 ; sigma_p}`.

    🔴 **Dùng `Measurement.sigma_vel_ban_thao`, TUYỆT ĐỐI KHÔNG dùng
    `Measurement.sigma_vel`.** Hai thuộc tính này khác nhau ở **9,44%** số
    UAV candidate (1.578/16.712 trên dữ liệu thật):

    - `sigma_vel` là con số đi vào `R` của **bộ lọc**. Khi chưa ước lượng
      được vận tốc, nó bị nới lên 15 m/s để bộ lọc không tin vào một vận tốc
      bịa ra — đúng cho bộ lọc.
    - `sigma_vel_ban_thao` là con số bên gửi thực sự **đóng gói và truyền
      đi** (bản thảo Bảng 3, trường 8 bit). Bên nhận chỉ quan sát được con
      số này.

    Lấy nhầm sẽ đẩy trung bình cột từ 1,40 lên 2,64 và chặn trên từ 2,0 lên
    15,0, khiến Random Forest học được một biến ẩn ("vật thể vừa mới xuất
    hiện") **không nằm trong** 16 đặc trưng của bản thảo. Không phải rò rỉ
    ground truth (G0 vẫn nguyên), nhưng kết quả sẽ không còn tái lập được
    từ bản thảo. Lỗi này đã từng suýt xảy ra — xem cảnh báo ở WI-2.2 trong
    `work_breakdown.md`.

    Tham số:
        measurement: Quan sát của candidate, dựng ở WI-2.2.

    Trả về:
        `sigma_v` (m/s), luôn >= 0,5 và <= 2,5.
    """
    return measurement.sigma_vel_ban_thao


def feature_11_candidate_confidence(measurement: Measurement) -> float:
    """Feature 11 — `candidate_confidence`: điểm tin cậy gốc của detector.

    Đọc thẳng, không hiệu chỉnh, không chuẩn hoá. Bản thảo Bảng 2 liệt kê
    "confidence" như một đặc trưng độc lập dù feature 9 và 10 đều suy ra từ
    chính nó — cố ý giữ nguyên cả ba, vì phép biến đổi `max{0,25; 2,5(1-c)}`
    có đoạn **bão hoà**: mọi `c >= 0,9` đều cho `sigma_p = 0,25`. Trong vùng
    đó feature 9 mất hết khả năng phân biệt, còn feature 11 thì không.

    Tham số:
        measurement: Quan sát của candidate.

    Trả về:
        Điểm tin cậy, thuộc [0, 1].
    """
    return measurement.confidence


def feature_12_sender_receiver_distance(
    receiver_pose: np.ndarray, sender_pose: np.ndarray
) -> float:
    """Feature 12 — `sender_receiver_distance`: UAV cách xe bao xa (m).

    ⚠️ **LỰA CHỌN KỸ THUẬT — bản thảo chỉ ghi "agent distance"** (Bảng 2),
    không cho công thức. Chọn **chuẩn Euclid 3 chiều** giữa phần tịnh tiến
    của hai `lidar_pose`.

    Vì sao 3D chứ không phải 2D (bỏ độ cao): UAV bay cao khoảng 40 m so với
    xe, nên độ cao là thành phần **chi phối** khoảng cách. Ở một frame mẫu
    đã kiểm: lệch ngang 15,8 m nhưng lệch cao 44,3 m, tổng 3D là 47,0 m.
    Bỏ trục z sẽ biến một đặc trưng "UAV ở xa hay gần" thành "UAV lệch ngang
    bao nhiêu" — mất đúng phần lớn nhất, và mất luôn khả năng phân biệt giữa
    UAV bay thấp bám sát và UAV bay cao quan sát rộng.

    Ý nghĩa: khoảng cách lớn thì phát hiện của UAV kém tin cậy hơn (đã đo ở
    WI-1.1: frame không có phát hiện nào có khoảng cách UAV trung bình 68 m
    so với 57 m ở frame có phát hiện) và hình học chiếu cũng xấu đi.

    Tham số:
        receiver_pose: `lidar_pose` của agent 1. Nhận cả vector 6 phần tử
            `[x, y, z, roll, pitch, yaw]` (dạng gốc trong YAML) lẫn 3 phần
            tử `[x, y, z]` — chỉ phần tịnh tiến được dùng.
        sender_pose: `lidar_pose` của agent 2, cùng quy ước.

    Trả về:
        Khoảng cách Euclid 3D (m), không âm.

    Ngoại lệ:
        ValueError: nếu pose không có ít nhất 3 phần tử.
    """
    r = np.asarray(receiver_pose, dtype=np.float64).ravel()
    s = np.asarray(sender_pose, dtype=np.float64).ravel()
    if r.size < 3 or s.size < 3:
        raise ValueError(
            f"pose phải có ít nhất 3 phần tử [x, y, z], nhận {r.size} và {s.size}."
        )
    return float(np.linalg.norm(r[:3] - s[:3]))
