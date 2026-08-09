"""Dựng tập "sự thật" của một frame bằng cách gộp nhãn của cả 2 agent.

Vì sao cần module riêng: nhãn của V2U4Real **không** đảm bảo cùng một vật thể
mang cùng ``object_id`` ở cả 2 agent. Đo trên official val, xét riêng các cặp
cách nhau dưới 1,5 m (gần như chắc chắn là cùng vật thể), tỷ lệ ID trùng khớp
dao động rất mạnh theo sequence::

    2025-07-17-16-12_7   100,0%
    2025-07-18-12-37_5   100,0%
    2025-07-17-17-07_1    97,9%
    2025-07-17-16-35_2    72,9%
    2025-07-18-12-10_4    70,8%
    2025-07-18-12-53_4    32,8%   <-- gần như không dùng được

Nếu gộp nhãn 2 agent theo ID, ở những sequence dưới sẽ:

* tính utility so với **sai** vật thể, làm hỏng nhãn huấn luyện;
* nhân đôi một vật thể trong tập sự thật, khiến tracker bị tính là bỏ sót dù
  thực ra đã theo dõi đúng.

Cách làm ở đây tách bạch hai loại định danh:

* **giữa 2 agent** -- không tin ID, chỉ dùng **hình học**: nhãn UAV chỉ được
  thêm vào khi nó nằm xa mọi nhãn của xe, tức đúng là thứ xe không nhìn thấy;
* **giữa các frame** -- vẫn dùng ID gốc của từng agent, vì trong phạm vi một
  agent thì ID nhất quán theo thời gian. Điều này bắt buộc, nếu không thì chỉ
  số ID switch của MOT mất ý nghĩa.

ID của UAV được dịch đi một khoảng (:data:`UAV_ID_OFFSET`) để không đụng ID
của xe.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Hai nhãn cách nhau dưới ngưỡng này được coi là cùng một vật thể. Chọn 3 m:
# lớn hơn sai số giữa 2 phép đo cùng vật thể (đo được ~0,5 m trung bình) nhưng
# nhỏ hơn khoảng cách giữa 2 xe khác nhau trong giao thông thực tế.
DEDUPE_GATE_M = 3.0

# Khoảng dịch để ID phía UAV không đụng ID phía xe.
UAV_ID_OFFSET = 1_000_000


@dataclass(frozen=True)
class TruthObject:
    """Một vật thể có thật trong frame, sau khi đã gộp nhãn 2 agent.

    Attributes:
        truth_id: Định danh dạng số, nhất quán qua các frame. Bắt buộc là số
            vì ``motmetrics`` yêu cầu vậy.
        x, y: Vị trí trong hệ tọa độ của xe (m).
        source: ``"ego"`` nếu xe nhìn thấy, ``"uav_only"`` nếu chỉ UAV thấy.
    """

    truth_id: int
    x: float
    y: float
    source: str

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


def _numeric_id(object_id: str) -> int:
    """Đổi ``object_id`` của nhãn thành số, giữ nguyên tính ổn định qua frame.

    ID trong V2U4Real thường là chuỗi số (``'1'``, ``'38'``). Trường hợp không
    phải số thì dùng hàm băm tất định, vẫn ổn định giữa các lần chạy.
    """
    try:
        return int(object_id)
    except (TypeError, ValueError):
        return abs(hash(str(object_id))) % UAV_ID_OFFSET


def merge_ground_truth(
    ego_objects,
    uav_objects,
    uav_centers_in_ego: np.ndarray,
    dedupe_gate_m: float = DEDUPE_GATE_M,
) -> list[TruthObject]:
    """Gộp nhãn 2 agent thành tập vật thể có thật, không dùng ID chéo agent.

    Args:
        ego_objects: Danh sách :class:`~thangcode.dataset.AnnotatedObject` của xe.
        uav_objects: Danh sách annotation của UAV (cùng thứ tự với
            ``uav_centers_in_ego``).
        uav_centers_in_ego: Tâm vật thể UAV **đã transform về hệ xe**, shape
            ``(n_uav, 2)`` hoặc ``(n_uav, 3)``.
        dedupe_gate_m: Nhãn UAV nằm trong bán kính này quanh một nhãn xe thì
            coi là cùng vật thể và bị bỏ qua (xe đã có rồi).

    Returns:
        Toàn bộ vật thể xe thấy, cộng thêm những vật thể chỉ UAV thấy.
    """
    truth = [
        TruthObject(
            truth_id=_numeric_id(obj.object_id),
            x=float(obj.center[0]),
            y=float(obj.center[1]),
            source="ego",
        )
        for obj in ego_objects
    ]

    centers = np.asarray(uav_centers_in_ego, dtype=float)
    if centers.size == 0:
        return truth
    centers = centers.reshape(len(uav_objects), -1)[:, :2]
    ego_xy = (
        np.array([[obj.center[0], obj.center[1]] for obj in ego_objects], dtype=float)
        if ego_objects
        else np.zeros((0, 2))
    )

    for obj, point in zip(uav_objects, centers):
        if len(ego_xy) and np.min(np.linalg.norm(ego_xy - point, axis=1)) <= dedupe_gate_m:
            continue  # Xe đã thấy vật thể này rồi.
        truth.append(
            TruthObject(
                truth_id=UAV_ID_OFFSET + _numeric_id(obj.object_id),
                x=float(point[0]),
                y=float(point[1]),
                source="uav_only",
            )
        )
    return truth


def nearest_truth(
    truth: list[TruthObject], point_xy: np.ndarray, gate_m: float = DEDUPE_GATE_M
) -> TruthObject | None:
    """Vật thể thật gần nhất với một vị trí, nếu nằm trong ngưỡng.

    Dùng để tra vị trí thật cho một tin ứng viên **theo hình học** thay vì theo
    ``object_id`` -- tránh phụ thuộc vào tính nhất quán của ID giữa 2 agent.
    """
    if not truth:
        return None
    point = np.asarray(point_xy, dtype=float)[:2]
    positions = np.array([obj.position for obj in truth])
    distances = np.linalg.norm(positions - point, axis=1)
    index = int(np.argmin(distances))
    return truth[index] if distances[index] <= gate_m else None
