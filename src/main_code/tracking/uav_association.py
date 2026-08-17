"""uav_association.py — Ghép UAV candidate với track gần nhất, xét tuần tự.

Thuộc: Nhóm 2, WI-2.4 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 3.2 — "UAV candidates are evaluated sequentially
and associated to the nearest receiver track within a 5-m gate."

Vai trò:
    Với **mỗi** UAV candidate, tìm track receiver gần nhất trong bán kính
    5 m. Đây là hàm tra cứu thuần: nó KHÔNG cập nhật track, KHÔNG đánh dấu
    track là "đã dùng".

    **Vì sao tuần tự chứ không Hungarian như quan sát của xe:** hai bài toán
    khác hẳn nhau về bản chất.

    - Quan sát của xe (WI-2.3): xe **chắc chắn** nhận hết mọi quan sát của
      chính nó, nên cần phép gán tối ưu toàn cục — một quan sát chỉ thuộc về
      một track.
    - UAV candidate: mỗi cái là **một quyết định truyền tin độc lập**. Tại
      thời điểm tính đặc trưng, ta chưa biết cái nào sẽ được gửi. Vì vậy
      không thể (và không nên) gán loại trừ lẫn nhau — phải trả lời riêng
      cho từng candidate câu hỏi "nếu gửi cái này thì nó rơi vào track nào".

    Hệ quả: hai candidate KHÁC NHAU hoàn toàn có thể cùng trỏ về một track.
    Đó là hành vi đúng, không phải lỗi.

    **Luôn trả về khoảng cách tới track gần nhất, kể cả khi ngoài gate.**
    Bản thảo mục 4.1 nói khi không có track hợp lệ thì gán "a bounded large
    innovation" — muốn tính được giá trị đó, bước sau (WI-3.7) cần biết
    khoảng cách thật rồi mới chặn. Việc chặn cố ý KHÔNG làm ở đây để module
    này giữ đúng một trách nhiệm.

    ⚠️ **KHÔNG dùng lại kết quả này để cập nhật tracker khi tin được giao.**
    Bản thảo mục 4.4 quy định rõ một bước ghép nối RIÊNG ở thời điểm giao
    tin: "When D_{t,j} = 1, the receiver decodes the object state,
    **reassociates it geometrically**, and applies a Kalman update."

    Nghĩa là có **hai lần ghép nối khác nhau**, đừng nhầm:

    | Lúc nào | Dùng để làm gì | Ai lo |
    |---|---|---|
    | Trước khi quyết định gửi | Tính đặc trưng `i(j)` cho Random Forest | Module này (WI-2.4) |
    | Sau khi tin được giao | Chọn track để cập nhật thật | WI-8.3 |

    Hai kết quả **có thể khác nhau**, và đó là chủ ý: giữa hai thời điểm,
    trạng thái tracker đã đổi (các candidate khác được giao trước đó trong
    cùng frame, hoặc gói tin bị trễ nên tới ở frame sau). Dùng lại `i(j)`
    cũ lúc giao tin là bỏ qua đúng những thay đổi mà bản thảo muốn mô hình
    hoá.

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

from main_code.core.constants import UAV_ASSOCIATION_GATE_METERS
from main_code.tracking.receiver_tracker import Track


@dataclass(frozen=True)
class KetQuaGhepUAV:
    """Kết quả tra cứu track gần nhất cho MỘT UAV candidate.

    Ràng buộc:
        Bất biến. Ba trường luôn nhất quán với nhau: `chi_so_track` khác
        None khi và chỉ khi `khoang_cach` không None và <= gate.
    """

    chi_so_track: int | None
    """Chỉ số track gần nhất **nằm trong gate**, hoặc None nếu không có.
    Đây chính là `i(j)` trong ký hiệu của bản thảo (mục 4.1)."""

    khoang_cach: float | None
    """Khoảng cách tới track gần nhất, **kể cả khi track đó ngoài gate**.
    None chỉ khi danh sách track hoàn toàn rỗng — lúc đó không tồn tại
    khoảng cách nào để nói tới, và bước sau phải dùng giá trị chặn thay thế.

    Cố ý KHÔNG dùng `inf` cho trường hợp rỗng: `inf` lan vào phép tính NIS
    sẽ sinh ra `inf`/`NaN` trong vector đặc trưng, thứ mà Random Forest
    không xử lý được và rất khó truy vết ngược."""

    chi_so_track_gan_nhat: int | None
    """Chỉ số track gần nhất **bất kể gate** — hữu ích để chẩn đoán (ví dụ
    xem candidate trượt gate vì lệch bao nhiêu). None khi không có track."""

    @property
    def co_track_hop_le(self) -> bool:
        """True nếu tìm được track trong gate (tình huống thường gặp)."""
        return self.chi_so_track is not None


def ghep_uav_candidate(
    tracks: list[Track],
    position: np.ndarray,
    gate_metres: float = UAV_ASSOCIATION_GATE_METERS,
) -> KetQuaGhepUAV:
    """Tìm track receiver gần nhất cho một UAV candidate.

    Tham số:
        tracks: Danh sách track **đã dự đoán và đã cập nhật bằng quan sát
            của xe** ở frame hiện tại. Thứ tự này do bản thảo mục 3.2 quy
            định: "the receiver first predicts all tracks and processes the
            vehicle observations ... UAV candidates are evaluated
            sequentially". Đưa vào track chưa cập nhật sẽ làm sai cả
            association lẫn giá trị innovation.
        position: `[x, y]` vị trí tâm của candidate, hệ toạ độ agent 1.
        gate_metres: Bán kính gate. Mặc định 5 m — **bản thảo mục 3.2 khoá
            cứng con số này cho ghép nối UAV** (khác với ghép nối xe, nơi
            bản thảo không nêu ngưỡng nào).

    Trả về:
        `KetQuaGhepUAV`. Khi không có track nào trong gate, `chi_so_track`
        là None nhưng `khoang_cach` vẫn cho biết track gần nhất cách bao xa
        (nếu tồn tại track).

    Ngoại lệ:
        ValueError: nếu `position` không có đúng 2 phần tử.
    """
    position = np.asarray(position, dtype=np.float64).ravel()
    if position.size != 2:
        raise ValueError(f"position phải có 2 phần tử, nhận {position.size}.")

    if not tracks:
        return KetQuaGhepUAV(
            chi_so_track=None, khoang_cach=None, chi_so_track_gan_nhat=None
        )

    tam_track = np.array([t.position for t in tracks], dtype=np.float64)
    khoang_cach = np.linalg.norm(tam_track - position[None, :], axis=1)
    chi_so_gan_nhat = int(np.argmin(khoang_cach))
    khoang_cach_gan_nhat = float(khoang_cach[chi_so_gan_nhat])

    trong_gate = khoang_cach_gan_nhat <= gate_metres
    return KetQuaGhepUAV(
        chi_so_track=chi_so_gan_nhat if trong_gate else None,
        khoang_cach=khoang_cach_gan_nhat,
        chi_so_track_gan_nhat=chi_so_gan_nhat,
    )


def ghep_nhieu_uav_candidate(
    tracks: list[Track],
    positions: np.ndarray,
    gate_metres: float = UAV_ASSOCIATION_GATE_METERS,
) -> list[KetQuaGhepUAV]:
    """Tra cứu cho toàn bộ UAV candidate của một frame.

    Chỉ là vòng lặp gọi `ghep_uav_candidate` cho từng cái — **cố ý không**
    thêm ràng buộc loại trừ giữa các candidate. Xem docstring module để
    hiểu vì sao: mỗi candidate là một quyết định truyền tin độc lập, nên
    hai candidate có thể cùng trỏ về một track và đó là hành vi đúng.

    Tham số:
        tracks: Danh sách track đã dự đoán + cập nhật bằng quan sát xe.
        positions: `(n_candidate, 2)` vị trí tâm các candidate.
        gate_metres: Bán kính gate.

    Trả về:
        Danh sách kết quả, cùng thứ tự với `positions`.

    Ngoại lệ:
        ValueError: nếu `positions` không phải mảng `(n, 2)`.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.size == 0:
        return []
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(
            f"positions phải có shape (n_candidate, 2), nhận {positions.shape}."
        )
    return [
        ghep_uav_candidate(tracks, positions[i], gate_metres)
        for i in range(positions.shape[0])
    ]
