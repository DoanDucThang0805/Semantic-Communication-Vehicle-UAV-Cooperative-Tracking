"""Ghép cặp object giữa 2 agent: object nào của UAV là cùng một vật thể với
object nào của xe.

Bài toán: sau khi transform về chung hệ tọa độ (xem ``thangcode.core.geometry``),
ta có 2 danh sách object rời rạc -- một do xe tự phát hiện, một do UAV gửi
sang. Máy chưa biết chúng có phải cùng một chiếc xe/người ngoài đời hay không.
Module này quyết định điều đó **chỉ dựa vào khoảng cách hình học**, không dùng
ID nhãn -- vì detector thật không xuất ID, chỉ xuất box.

Cách làm: dựng ma trận khoảng cách giữa mọi cặp (ego, uav), rồi dùng thuật
toán Hungarian (``scipy.optimize.linear_sum_assignment``) tìm cách ghép sao
cho **tổng khoảng cách nhỏ nhất trên toàn cục**. Cặp nào xa hơn ngưỡng
``gate_m`` thì bị loại, coi như 2 vật thể khác nhau.

Vì sao dùng Hungarian thay vì "mỗi object tìm object gần nhất": cách gần nhất
có thể cho kết quả mâu thuẫn (2 object UAV cùng chọn 1 object ego). Hungarian
bảo đảm ghép 1-1 và tối ưu tổng thể, đúng cách bản thảo paper mô tả cho
receiver-side association ("Hungarian association using Euclidean center
distance", gate 5 m).

Module này cũng được ``thangcode.core.tracking`` dùng lại để ghép quan sát mới
với các track đang có -- cùng một bài toán ghép 1-1 dưới ngưỡng khoảng cách.

Cách dùng::

    result = associate_objects(ego_centers, uav_centers, gate_m=5.0)
    for ego_idx, uav_idx, distance in result.matches:
        ...  # ego_centers[ego_idx] và uav_centers[uav_idx] là cùng vật thể
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

# Ngưỡng mặc định 5 m, theo mô tả association gate trong bản thảo RBA-Update.
DEFAULT_GATE_M = 5.0


@dataclass
class AssociationResult:
    """Kết quả ghép cặp giữa 2 tập object.

    Attributes:
        matches: Các cặp đã ghép ``(ego_index, uav_index, distance_m)``.
        unmatched_ego: Chỉ số object chỉ xe thấy (UAV không có object tương ứng).
        unmatched_uav: Chỉ số object chỉ UAV thấy -- đây chính là phần thông
            tin UAV bổ sung được cho xe, giá trị cốt lõi của hợp tác.
        gate_m: Ngưỡng khoảng cách đã dùng, giữ lại để truy vết kết quả.
    """

    matches: list[tuple[int, int, float]] = field(default_factory=list)
    unmatched_ego: list[int] = field(default_factory=list)
    unmatched_uav: list[int] = field(default_factory=list)
    gate_m: float = DEFAULT_GATE_M

    @property
    def n_matched(self) -> int:
        return len(self.matches)

    @property
    def mean_distance_m(self) -> float:
        """Khoảng cách trung bình của các cặp đã ghép; ``nan`` nếu chưa ghép được cặp nào."""
        if not self.matches:
            return float("nan")
        return float(np.mean([distance for _, _, distance in self.matches]))


def center_distance_matrix(
    ego_centers: np.ndarray, uav_centers: np.ndarray, use_2d: bool = True
) -> np.ndarray:
    """Dựng ma trận khoảng cách ``(n_ego, n_uav)`` giữa tâm các object.

    Args:
        ego_centers: Tâm object phía xe, shape ``(n_ego, 3)``, hệ tọa độ xe.
        uav_centers: Tâm object phía UAV **đã transform về hệ xe**, shape
            ``(n_uav, 3)``.
        use_2d: Nếu True chỉ tính khoảng cách trên mặt phẳng xy, bỏ qua z.
            Mặc định True vì sai số độ cao giữa 2 agent lớn hơn hẳn sai số
            ngang (UAV nhìn từ trên cao), dễ làm hỏng phép ghép nếu tính cả z.

    Returns:
        Ma trận khoảng cách, đơn vị mét.
    """
    ego = np.asarray(ego_centers, dtype=float).reshape(-1, 3)
    uav = np.asarray(uav_centers, dtype=float).reshape(-1, 3)
    dims = 2 if use_2d else 3
    if len(ego) == 0 or len(uav) == 0:
        return np.zeros((len(ego), len(uav)), dtype=float)
    return np.linalg.norm(ego[:, None, :dims] - uav[None, :, :dims], axis=2)


def associate_objects(
    ego_centers: np.ndarray,
    uav_centers: np.ndarray,
    gate_m: float = DEFAULT_GATE_M,
    use_2d: bool = True,
) -> AssociationResult:
    """Ghép 1-1 object của UAV với object của xe bằng thuật toán Hungarian.

    Args:
        ego_centers: Tâm object phía xe, shape ``(n_ego, 3)``.
        uav_centers: Tâm object phía UAV, **đã transform về hệ xe**, shape
            ``(n_uav, 3)``.
        gate_m: Ngưỡng khoảng cách tối đa để coi 2 object là cùng vật thể.
        use_2d: Bỏ qua trục z khi tính khoảng cách (xem
            :func:`center_distance_matrix`).

    Returns:
        :class:`AssociationResult` gồm các cặp đã ghép và các object lẻ 2 phía.
    """
    ego = np.asarray(ego_centers, dtype=float).reshape(-1, 3)
    uav = np.asarray(uav_centers, dtype=float).reshape(-1, 3)
    result = AssociationResult(gate_m=float(gate_m))

    if len(ego) == 0 or len(uav) == 0:
        result.unmatched_ego = list(range(len(ego)))
        result.unmatched_uav = list(range(len(uav)))
        return result

    cost = center_distance_matrix(ego, uav, use_2d=use_2d)
    ego_indices, uav_indices = linear_sum_assignment(cost)

    matched_ego: set[int] = set()
    matched_uav: set[int] = set()
    for ego_index, uav_index in zip(ego_indices, uav_indices):
        distance = float(cost[ego_index, uav_index])
        # Hungarian luôn ghép hết mức có thể; gate loại các cặp quá xa để
        # không ghép nhầm 2 vật thể khác nhau chỉ vì không còn lựa chọn khác.
        if distance <= gate_m:
            result.matches.append((int(ego_index), int(uav_index), distance))
            matched_ego.add(int(ego_index))
            matched_uav.add(int(uav_index))

    result.unmatched_ego = [i for i in range(len(ego)) if i not in matched_ego]
    result.unmatched_uav = [i for i in range(len(uav)) if i not in matched_uav]
    return result
