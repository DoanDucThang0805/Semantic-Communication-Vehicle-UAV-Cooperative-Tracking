"""innovation.py — Nhóm B: 2 feature đo ĐỘ BẤT ĐỒNG giữa bên gửi và bên nhận.

Thuộc: Nhóm 3, WI-3.7 và WI-3.8 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 4.1, eq. 5 và Bảng 2 dòng "Innovation":
    *"center innovation norm and NIS"*.

Vai trò:
    Nhóm A trả lời "bên nhận đang mơ hồ đến mức nào". Nhóm B trả lời một câu
    khác hẳn và bổ sung cho nó: **"bên gửi đang thấy thứ gì khác với điều
    bên nhận đang tin?"**. Bản thảo mục 7.1 nói rõ vì sao cần cả hai:
    *"innovation measures disagreement between..."* — một track có thể rất
    chắc chắn (nhóm A nhỏ) nhưng chắc chắn **sai**, và chỉ nhóm B phát hiện
    được điều đó.

    Bản thảo eq. 5 định nghĩa innovation đầy đủ `nu = z - x_du_doan` trên cả
    4 chiều, nhưng Bảng 2 gọi feature 7 là **"center innovation norm"** —
    tức chỉ phần tâm hộp (x, y). Ta theo Bảng 2, vì đó mới là tên cột.

Ca biên "không có track hợp lệ":
    Bản thảo mục 4.1: *"If no valid track exists, the implementation assigns
    the initial receiver uncertainty and **a bounded large innovation**."*

    Đã đo trên dữ liệu thật: ca này chiếm **19,20%** UAV candidate, và
    **chưa một lần nào** danh sách track hoàn toàn rỗng — luôn là "có track
    nhưng nằm ngoài gate 5 m", với khoảng cách trung vị 17,89 m, p90
    36,03 m, max 67,28 m.

    Vì vậy ta **kẹp** (clip) khoảng cách thật vào `INNOVATION_NORM_BOUND`
    thay vì thay nó bằng một hằng số. Cách này thoả đúng chữ của bản thảo
    ("large" — vì luôn > gate 5 m; "bounded" — vì bị kẹp), đồng thời giữ
    được thông tin "lệch bao nhiêu" cho 97,7% nhóm ngoài gate. Thay tất cả
    bằng một hằng số sẽ vứt bỏ chênh lệch giữa một candidate lệch 6 m và
    một candidate lệch 60 m — hai tình huống rất khác nhau.

Phụ thuộc module nội bộ:
    main_code.core.constants, main_code.tracking.receiver_tracker.

Không được phụ thuộc ngược:
    KHÔNG chạm ground truth (ràng buộc G0).

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Không có — toàn hàm thuần.
"""

from __future__ import annotations

import numpy as np

from main_code.core.constants import INNOVATION_NORM_BOUND, NIS_BOUND
from main_code.tracking.receiver_tracker import Track


def feature_7_innovation_norm(
    track: Track | None,
    khoang_cach_track_gan_nhat: float | None,
    candidate_position: np.ndarray | None = None,
    bound: float = INNOVATION_NORM_BOUND,
) -> float:
    """Feature 7 — `innovation_norm`: `||nu_xy||` giữa candidate và track.

    Bản thảo eq. 5 cho `nu = z - x_du_doan`; Bảng 2 lấy **phần tâm**, nên
    đây là chuẩn Euclid của hai thành phần `[dx, dy]` — chính là khoảng cách
    giữa tâm hộp candidate và vị trí dự đoán của track.

    Hàm nhận sẵn `khoang_cach_track_gan_nhat` (do WI-2.4 đã tính) thay vì
    tự tính lại từ hai vị trí, để **không tồn tại hai đường tính ra cùng
    một số**. Nếu hai đường trôi lệch nhau thì association và feature sẽ nói
    về hai thứ khác nhau mà không có gì báo lỗi. Tham số `candidate_position`
    chỉ dùng khi có `track` và muốn tính trực tiếp (đường kiểm chứng chéo).

    Tham số:
        track: Track đã ghép, hoặc None nếu không có track trong gate.
        khoang_cach_track_gan_nhat: `KetQuaGhepUAV.khoang_cach` từ WI-2.4 —
            khoảng cách tới track gần nhất **kể cả khi ngoài gate**. None
            chỉ khi danh sách track hoàn toàn rỗng.
        candidate_position: `[x, y]` tâm candidate. Nếu truyền vào cùng với
            `track`, hàm tính trực tiếp từ hai vị trí thay vì dùng khoảng
            cách có sẵn — dùng để kiểm chứng chéo, kết quả phải trùng.
        bound: Chặn trên. Mặc định `INNOVATION_NORM_BOUND` = 50,0 m.

    Trả về:
        Chuẩn innovation phần tâm (m), luôn thuộc `[0, bound]`.

        - Có track: khoảng cách thật (luôn <= gate 5 m nên chặn không bao
          giờ ràng buộc ở nhánh này).
        - Không có track nhưng có track gần nhất: khoảng cách thật **bị kẹp**
          vào `bound`.
        - Danh sách track rỗng hoàn toàn: trả về thẳng `bound` — không tồn
          tại khoảng cách nào để nói tới.
    """
    if track is not None and candidate_position is not None:
        vi_tri = np.asarray(candidate_position, dtype=np.float64).ravel()
        if vi_tri.size != 2:
            raise ValueError(
                f"candidate_position phải có 2 phần tử, nhận {vi_tri.size}."
            )
        return float(min(np.linalg.norm(vi_tri - track.position), bound))

    if khoang_cach_track_gan_nhat is None:
        return float(bound)

    return float(min(khoang_cach_track_gan_nhat, bound))


def feature_8_nis(
    innovation_norm: float,
    position_std: float,
    candidate_sigma_pos: float,
    bound: float = NIS_BOUND,
) -> float:
    """Feature 8 — `nis`: innovation đã chuẩn hoá theo độ bất định hai phía.

    ⚠️ **Dùng ĐÚNG dạng xấp xỉ của bản thảo, KHÔNG dùng NIS chuẩn.** Bản
    thảo mục 4.1 viết: *"its normalized score is **approximated by** the
    squared center innovation divided by receiver and candidate position
    variance"*, tức:

        NIS ~= ||delta_p||^2 / (sigma_receiver_pos^2 + sigma_candidate_pos^2)

    Dạng đầy đủ `nu^T S^-1 nu` (đã cài ở `tracking.kalman_update.nis_day_du`)
    dùng cả 4 chiều và ma trận `S` thật — **khác hẳn** và chỉ dùng để chẩn
    đoán bộ lọc. Trộn hai thứ này là một trong những cách hỏng âm thầm nhất
    của cả bài, vì cả hai đều cho ra "một số dương trông hợp lý".

    Vì sao feature 8 cần thiết khi đã có feature 7: feature 7 là số mét thô.
    Lệch 2 m có thể là bình thường với một track vừa mất dấu 8 frame, nhưng
    là bất thường nghiêm trọng với một track vừa được cập nhật. Feature 8
    chia cho độ bất định nên đo đúng cái "bất ngờ" đó.

    Mẫu số **không bao giờ bằng 0**: `candidate_sigma_pos` có sàn 0,25 m do
    công thức bản thảo, nên `sigma_candidate_pos^2 >= 0,0625`. Không cần
    epsilon nhân tạo như bản tham chiếu (`max(..., 1e-6)`) — sàn ở đây là
    hệ quả của bản thảo, không phải một lớp vá.

    Tham số:
        innovation_norm: Kết quả feature 7 (m).
        position_std: Kết quả feature 2 (m) — `sigma_receiver_pos`.
        candidate_sigma_pos: Kết quả feature 9 (m) — `sigma_candidate_pos`.
        bound: Chặn trên. Mặc định `NIS_BOUND` = 615,38, **dẫn xuất** từ
            `INNOVATION_NORM_BOUND` và `INITIAL_POSITION_STD` chứ không phải
            tham số tự do (xem constants.py).

    Trả về:
        NIS xấp xỉ, không thứ nguyên, thuộc `[0, bound]`.

    Ngoại lệ:
        ValueError: nếu `candidate_sigma_pos <= 0` — vi phạm sàn của công
            thức bản thảo, nghĩa là dữ liệu vào đã hỏng.
    """
    if candidate_sigma_pos <= 0.0:
        raise ValueError(
            "candidate_sigma_pos phải dương (công thức bản thảo có sàn 0,25 m), "
            f"nhận {candidate_sigma_pos}."
        )

    mau_so = position_std**2 + candidate_sigma_pos**2
    return float(min(innovation_norm**2 / mau_so, bound))
