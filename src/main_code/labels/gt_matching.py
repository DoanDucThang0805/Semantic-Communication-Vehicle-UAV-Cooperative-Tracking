"""gt_matching.py — Khớp UAV candidate với ground truth, NGOẠI TUYẾN.

Thuộc: Nhóm 4, WI-4.1 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 4.2 — *"During utility-model construction only,
a sender candidate is matched to ground truth for supervision."*

Vai trò:
    Đây là **module đầu tiên và duy nhất của Nhóm 3-4 được phép đọc ground
    truth**. Ranh giới đó là ràng buộc G0 của bản thảo (mục 4.1): 16 đặc
    trưng, phép ghép nối online và payload tuyệt đối không được biết gì về
    ground truth. Ba câu chữ khoá ranh giới này:

    - Mục 3.2: *"Ground-truth identities are not used in this online tracker."*
    - Mục 4.1: *"The vector excludes ground-truth identity, ground-truth
      state, oracle gain, and the beneficial-update label."*
    - Mục 4.2: *"During utility-model construction **only**..."*

    Vì vậy module này nằm trong `main_code.labels`, và `main_code.features`
    tuyệt đối không được import nó.

⚠️ **Vì sao KHÔNG khớp theo `object_id` như bản tham chiếu `src/rba_v2u`:**

    Bản tham chiếu tra cứu bằng khoá `(sequence, frame, source_object_id)`
    (`experiment.py:82`), tức nó **biết sẵn** candidate ứng với object GT
    nào. Làm được vì bảng quan sát của nó có mang `source_object_id`.

    Bảng cache của ta **cố ý không có cột đó** (WI-1.1 chỉ đọc `lidar_pose`,
    không đọc `vehicles`), nên ở đây phải khớp **theo hình học**. Đây là điểm
    lệch **mạnh hơn** chứ không phải yếu hơn: khớp theo ID giả định detector
    đã biết mình đang nhìn object nào, một thông tin không tồn tại trong
    thực tế triển khai. Khớp hình học đúng với tình huống thật, và loại bỏ
    hoàn toàn nguy cơ `object_id` rò rỉ ngược vào luồng online.

Ngưỡng khớp (LỰA CHỌN KỸ THUẬT):
    Bản thảo không khoá thuật toán lẫn ngưỡng cho bước này. Dùng 5 m, xem
    `constants.OFFLINE_GT_MATCH_GATE_METERS` để biết số đo biện minh — tóm
    tắt: phân bố khoảng cách lưỡng cực (p90 = 1,29 m rồi nhảy lên p95 =
    11,91 m), nên mọi giá trị trong khoảng 2-8 m cho kết quả gần như nhau.

Phụ thuộc module nội bộ:
    main_code.core.constants.

Ràng buộc dữ liệu:
    Không đọc đĩa — bảng ground truth do bên gọi nạp sẵn (WI-1.3).

Tác dụng phụ:
    Không có — toàn hàm thuần.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from main_code.core.constants import OFFLINE_GT_MATCH_GATE_METERS


@dataclass(frozen=True)
class KetQuaKhopGT:
    """Kết quả khớp MỘT candidate với ground truth của frame đó.

    Ràng buộc:
        Bất biến. `vi_tri_gt` khác None khi và chỉ khi `chi_so_gt` khác None.
    """

    chi_so_gt: int | None
    """Chỉ số object GT khớp được, hoặc None nếu không có cái nào trong gate."""

    vi_tri_gt: np.ndarray | None
    """`[x, y]` vị trí GT đã khớp (m), hoặc None."""

    khoang_cach: float | None
    """Khoảng cách tới object GT **gần nhất**, kể cả khi ngoài gate. None chỉ
    khi frame không có object GT nào. Giữ lại để chẩn đoán: nếu giá trị này
    hay rơi vào khoảng 3-8 m thì ngưỡng đang đặt sai chỗ."""

    @property
    def co_khop(self) -> bool:
        """True nếu khớp được — điều kiện để tính `ell^-`/`ell^+`."""
        return self.chi_so_gt is not None


def khop_candidate_voi_gt(
    candidate_position: np.ndarray,
    gt_positions: np.ndarray,
    gate_metres: float = OFFLINE_GT_MATCH_GATE_METERS,
) -> KetQuaKhopGT:
    """Tìm object ground truth gần nhất trong gate cho một candidate.

    Dùng **nearest-in-gate**, KHÔNG dùng gán một-một (Hungarian). Lý do
    giống hệt lý do đã dùng ở WI-2.4 cho ghép nối UAV: mỗi candidate là một
    quyết định truyền tin **độc lập**, nên câu hỏi cần trả lời là "candidate
    này nói về vật thể thật nào", chứ không phải "phân chia các vật thể thật
    cho các candidate sao cho tối ưu toàn cục". Hai candidate cùng trỏ về một
    object GT là hành vi đúng — đó là khi detector sinh ra hai hộp trùng cho
    cùng một xe, và cả hai đều thật sự nói về xe đó.

    Tham số:
        candidate_position: `[x, y]` tâm hộp candidate, hệ toạ độ agent 1.
        gt_positions: `(n_gt, 2)` vị trí các object GT **của đúng frame đó**.
            Có thể rỗng — frame không có xe nào trong miền là hợp lệ.
        gate_metres: Bán kính khớp tối đa. Mặc định 5 m (LỰA CHỌN KỸ THUẬT).

    Trả về:
        `KetQuaKhopGT`. Không khớp được thì `chi_so_gt is None`, và bên gọi
        phải gán `u = 0` theo bản thảo mục 4.2 (*"Candidates without an
        offline ground-truth match receive zero utility"*).

    Ngoại lệ:
        ValueError: nếu `candidate_position` không có đúng 2 phần tử, hoặc
            `gt_positions` không phải mảng `(n, 2)`.
    """
    vi_tri = np.asarray(candidate_position, dtype=np.float64).ravel()
    if vi_tri.size != 2:
        raise ValueError(f"candidate_position phải có 2 phần tử, nhận {vi_tri.size}.")

    gt = np.asarray(gt_positions, dtype=np.float64)
    if gt.size == 0:
        return KetQuaKhopGT(chi_so_gt=None, vi_tri_gt=None, khoang_cach=None)
    gt = gt.reshape(-1, 2) if gt.ndim == 1 and gt.size == 2 else gt
    if gt.ndim != 2 or gt.shape[1] != 2:
        raise ValueError(f"gt_positions phải có shape (n_gt, 2), nhận {gt.shape}.")

    khoang_cach = np.linalg.norm(gt - vi_tri[None, :], axis=1)
    i_gan_nhat = int(np.argmin(khoang_cach))
    d = float(khoang_cach[i_gan_nhat])

    if d > gate_metres:
        return KetQuaKhopGT(chi_so_gt=None, vi_tri_gt=None, khoang_cach=d)

    return KetQuaKhopGT(
        chi_so_gt=i_gan_nhat,
        vi_tri_gt=gt[i_gan_nhat].copy(),
        khoang_cach=d,
    )
