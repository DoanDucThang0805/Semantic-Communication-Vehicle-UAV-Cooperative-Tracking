"""association.py — Ghép quan sát của xe với track bằng thuật toán Hungarian.

Thuộc: Nhóm 2, WI-2.3 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 3.2 — "the receiver first predicts all tracks and
processes the vehicle observations through Hungarian association using
Euclidean center distance. Unmatched observations spawn tracks."

Vai trò:
    Trả lời đúng một câu hỏi: **quan sát nào thuộc về track nào**. Cố ý
    KHÔNG thực hiện phép cập nhật Kalman — việc đó thuộc WI-2.6.

    **Vì sao tách rời** (khác bản tham chiếu `src/rba_v2u`, nơi gộp cả hai
    vào một vòng lặp): bản thảo mục 4.2 mô tả cập nhật giả định là "a deep
    copy of the receiver tracker then applies a hypothetical UAV update
    U(b, z)" — cùng ký hiệu U với cập nhật thật. Bản thảo KHÔNG nói tường
    minh "phải là cùng một hàm"; đây là **suy luận của ta**, nhưng là suy
    luận bắt buộc: nhãn utility đo chênh lệch sai số TRƯỚC và SAU một cập
    nhật giả định, nên nếu phép giả định khác phép thật thì nhãn sẽ mô tả
    một thứ không bao giờ xảy ra. Nếu công thức Kalman nằm lẫn trong vòng
    lặp ghép nối thì nhánh giả định (WI-4.3) buộc phải chép lại — hai bản
    chép rất dễ trôi lệch theo thời gian, và sai lệch đó làm hỏng **chính
    nhãn huấn luyện**.

    **Vì sao dùng Hungarian cho xe mà không dùng cho UAV:** quan sát của xe
    được xử lý theo lô (tất cả cùng lúc, cần gán tối ưu toàn cục), còn UAV
    candidate được bản thảo xét **tuần tự** từng cái một (mục 3.2) — vì mỗi
    candidate là một quyết định truyền tin độc lập. Phần UAV thuộc WI-2.4.

Phụ thuộc module nội bộ:
    main_code.core.constants, main_code.tracking.receiver_tracker.

Không được phụ thuộc ngược:
    Không biết gì về ground truth hay chính sách truyền tin (ràng buộc G0).

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Không có — hàm thuần, không sửa danh sách track truyền vào.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from main_code.core.constants import VEHICLE_ASSOCIATION_GATE_METERS
from main_code.tracking.receiver_tracker import Track


@dataclass(frozen=True)
class KetQuaGhepNoi:
    """Kết quả ghép nối một lô quan sát với các track hiện có.

    Ràng buộc:
        Ba trường phủ kín và không chồng lấn: mỗi chỉ số track xuất hiện
        đúng một lần (trong `cap_ghep` hoặc `track_khong_ghep`), tương tự
        với quan sát. Có test khẳng định bất biến này.
    """

    cap_ghep: list[tuple[int, int]]
    """Danh sách `(chỉ_số_track, chỉ_số_quan_sát)` đã ghép được, sắp theo
    chỉ số track tăng dần cho kết quả tái lập."""

    track_khong_ghep: list[int]
    """Chỉ số các track không nhận được quan sát nào frame này — chúng chỉ
    được dự đoán tiến lên và tăng `missed_frames` (WI-2.5)."""

    quan_sat_khong_ghep: list[int]
    """Chỉ số các quan sát không khớp track nào — theo bản thảo mục 3.2,
    mỗi cái sẽ **sinh một track mới**."""

    def __len__(self) -> int:
        """Số cặp ghép được."""
        return len(self.cap_ghep)


def ma_tran_chi_phi(tracks: list[Track], positions: np.ndarray) -> np.ndarray:
    """Dựng ma trận chi phí = khoảng cách Euclid tâm giữa track và quan sát.

    Bản thảo mục 3.2 chỉ định rõ "Euclidean center distance" — chỉ dùng
    thành phần vị trí `[x, y]`, KHÔNG đưa vận tốc vào chi phí (vận tốc có
    đơn vị khác và độ tin cậy thấp hơn nhiều, xem WI-2.2).

    Tham số:
        tracks: Danh sách track **đã dự đoán tới frame hiện tại**. Dùng
            track chưa dự đoán sẽ ghép lệch đúng bằng quãng đường xe đi
            trong một frame.
        positions: `(n_quan_sat, 2)` vị trí tâm các quan sát.

    Trả về:
        Ma trận `(n_track, n_quan_sat)` khoảng cách, đơn vị mét.
    """
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    if not tracks or positions.shape[0] == 0:
        return np.zeros((len(tracks), positions.shape[0]), dtype=np.float64)

    tam_track = np.array([t.position for t in tracks], dtype=np.float64)
    return np.linalg.norm(tam_track[:, None, :] - positions[None, :, :], axis=2)


def ghep_hungarian(
    tracks: list[Track],
    positions: np.ndarray,
    gate_metres: float = VEHICLE_ASSOCIATION_GATE_METERS,
) -> KetQuaGhepNoi:
    """Ghép tối ưu toàn cục giữa track và quan sát, rồi loại cặp vượt ngưỡng.

    Thứ tự hai bước là có chủ đích và giống bản tham chiếu:

    1. **Hungarian trên toàn ma trận chi phí** — tìm phép gán làm tổng
       khoảng cách nhỏ nhất. Đây là điểm mạnh so với ghép tham lam: tránh
       trường hợp một track "cướp" mất quan sát mà lẽ ra thuộc về track khác.
    2. **Áp ngưỡng SAU khi gán** — cặp nào xa hơn `gate_metres` thì huỷ,
       track và quan sát của cặp đó chuyển sang nhóm "không ghép".

    Làm ngược lại (đặt chi phí = vô cực trước khi chạy Hungarian) khiến
    `scipy` không xử lý được khi bài toán không có phép gán hợp lệ nào.

    Tham số:
        tracks: Danh sách track **đã dự đoán tới frame hiện tại**.
        positions: `(n_quan_sat, 2)` vị trí tâm các quan sát của xe.
        gate_metres: Bán kính ghép tối đa. Mặc định
            `VEHICLE_ASSOCIATION_GATE_METERS` = 5 m — ⚠️ đây là **LỰA CHỌN
            KỸ THUẬT**, KHÔNG phải số bản thảo khoá. Bản thảo mục 3.2 chỉ
            khoá ngưỡng 5 m cho ghép nối **UAV**, còn ghép nối xe thì không
            nêu ngưỡng nào (xem lý do đầy đủ trong constants.py).

    Trả về:
        `KetQuaGhepNoi` phân loại đầy đủ mọi track và mọi quan sát.

    Ngoại lệ:
        ValueError: nếu `positions` không phải mảng `(n, 2)`.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.size == 0:
        positions = positions.reshape(0, 2)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(
            f"positions phải có shape (n_quan_sat, 2), nhận {positions.shape}."
        )

    so_track = len(tracks)
    so_quan_sat = positions.shape[0]

    if so_track == 0 or so_quan_sat == 0:
        return KetQuaGhepNoi(
            cap_ghep=[],
            track_khong_ghep=list(range(so_track)),
            quan_sat_khong_ghep=list(range(so_quan_sat)),
        )

    chi_phi = ma_tran_chi_phi(tracks, positions)
    chi_so_track, chi_so_quan_sat = linear_sum_assignment(chi_phi)

    cap_ghep: list[tuple[int, int]] = []
    track_da_ghep: set[int] = set()
    quan_sat_da_ghep: set[int] = set()

    for i_track, i_quan_sat in zip(chi_so_track, chi_so_quan_sat, strict=True):
        if chi_phi[i_track, i_quan_sat] > gate_metres:
            continue
        cap_ghep.append((int(i_track), int(i_quan_sat)))
        track_da_ghep.add(int(i_track))
        quan_sat_da_ghep.add(int(i_quan_sat))

    return KetQuaGhepNoi(
        cap_ghep=sorted(cap_ghep),
        track_khong_ghep=[i for i in range(so_track) if i not in track_da_ghep],
        quan_sat_khong_ghep=[
            i for i in range(so_quan_sat) if i not in quan_sat_da_ghep
        ],
    )
