"""utility_label.py — Nhãn utility counterfactual `u = ell^- - ell^+`.

Thuộc: Nhóm 4, WI-4.2 .. WI-4.6 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 4.2, eq. 6-7.

Vai trò:
    Sinh **biến mục tiêu** mà Random Forest sẽ học. Toàn bộ giá trị khoa học
    của bài báo nằm ở chỗ nhãn này đo đúng thứ nó tuyên bố: *"nếu tin nhắn
    này được gửi và tới nơi, sai số bám của bên nhận giảm được bao nhiêu
    mét"*. Nhãn sai thì mọi thứ phía sau — mô hình, ngưỡng, AMOTA, ablation
    — đều vô nghĩa mà không có phép kiểm nào ở tầng trên phát hiện được.

Công thức (bản thảo eq. 6-7):

    ell^-_{t,j} = || p_hat^-_{t,i(j)} - p^gt_{t,j} ||_2      (eq. 6)
    b^+ = U( b^-_{t,i(j)}, z_{t,j} )                         (cập nhật giả định)
    ell^+_{t,j} = || p_hat^+_{t,i(j)} - p^gt_{t,j} ||_2
    u_{t,j} = ell^-_{t,j} - ell^+_{t,j}                      (eq. 7)

    **Chuẩn Euclid, đơn vị mét, KHÔNG bình phương.** Tài liệu diễn giải phụ
    từng viết `ell = ||.||^2` và tự nghi ngờ chính nó; bản thảo dùng ký hiệu
    `||.||_2`, và ngưỡng beneficial `u > 0,02 m` chỉ có nghĩa khi `ell` cùng
    đơn vị mét. Xem lập luận đầy đủ ở `feature_plan.md` mục 6.2.

Ba tình huống biên (feature_plan.md mục 6.1) — **không được gộp**:

    | Tình huống | Xử lý |
    |---|---|
    | Không khớp được GT | `u = 0`, KHÔNG tính `ell^-`/`ell^+` |
    | Không có track receiver | `ell^-` = miss penalty **10 m** |
    | Có đủ cả hai | Công thức đầy đủ |

    ⚠️ Miss penalty 10 m (nhãn) **khác** `INNOVATION_NORM_BOUND` 50 m
    (đặc trưng). Cùng một điều kiện gốc "thiếu track" nhưng hai đại lượng
    khác nhau với hai hằng số khác nhau — dùng nhầm là lỗi âm thầm.

Phụ thuộc module nội bộ:
    main_code.core.constants, main_code.labels.gt_matching,
    main_code.tracking.{receiver_tracker, measurement, kalman_update}.

Không được phụ thuộc ngược:
    KHÔNG được import bởi main_code.features hay main_code.policy (G0).
    Chỉ `main_code.dataset` (Nhóm 6) được gọi, và chỉ khi split thuộc
    `UTILITY_TRAINING_SPLITS`.

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Không có. **Đây là ràng buộc sống còn**: cập nhật giả định chạy trên
    `Track` mới, không đụng tới tracker thật đang sinh các candidate tiếp
    theo trong cùng frame. `Track` là dataclass bất biến và
    `cap_nhat_kalman` là hàm thuần (WI-2.6), nên tính chất này có sẵn —
    không cần `deepcopy` như bản tham chiếu, và vì thế không thể quên.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from main_code.core.constants import (
    BENEFICIAL_THRESHOLD_METERS,
    MISS_PENALTY_METERS,
    OFFLINE_GT_MATCH_GATE_METERS,
)
from main_code.labels.gt_matching import khop_candidate_voi_gt
from main_code.tracking.kalman_update import cap_nhat_kalman
from main_code.tracking.measurement import Measurement
from main_code.tracking.receiver_tracker import Track, khoi_tao_track


@dataclass(frozen=True)
class NhanUtility:
    """Nhãn của MỘT UAV candidate, kèm đủ số liệu trung gian để truy vết.

    Ràng buộc:
        Bất biến. Khi `khop_duoc_gt is False` thì `loss_before` và
        `loss_after` đều là None — cố ý KHÔNG dùng 0.0, vì 0.0 là một giá
        trị loss hợp lệ (track trùng khít ground truth), nên dùng nó làm
        "không có" sẽ trộn lẫn hai chuyện khác hẳn nhau.
    """

    utility: float
    """Nhãn hồi quy `u = ell^- - ell^+` (m). Bằng 0,0 khi không khớp GT."""

    loss_before: float | None
    """`ell^-` (m), hoặc None nếu không khớp GT."""

    loss_after: float | None
    """`ell^+` (m), hoặc None nếu không khớp GT."""

    khop_duoc_gt: bool
    """True nếu tìm được object GT trong gate."""

    co_track_receiver: bool
    """False nghĩa là `ell^-` đã dùng miss penalty 10 m."""

    khoang_cach_gt: float | None
    """Khoảng cách tới GT gần nhất (m) — chẩn đoán, không đưa vào đặc trưng."""

    @property
    def beneficial(self) -> int:
        """Nhãn nhị phân `1[u > 0,02 m]` (bản thảo mục 4.2).

        ⚠️ **CHỈ để báo AUROC trên validation.** Random Forest học **hồi quy**
        trên `u` liên tục, không học phân loại trên cột này. Đưa nó vào làm
        target là hiểu sai bản thảo.
        """
        return int(self.utility > BENEFICIAL_THRESHOLD_METERS)


def ton_that_truoc_cap_nhat(
    track: Track | None, vi_tri_gt: np.ndarray
) -> tuple[float, bool]:
    """Tính `ell^-` — sai số bám TRƯỚC khi giả định nhận tin (eq. 6).

    Tham số:
        track: Track receiver `i(j)`, hoặc None nếu không có track trong gate.
        vi_tri_gt: `[x, y]` vị trí ground truth đã khớp.

    Trả về:
        Cặp `(ell^-, co_track)`. Khi `track is None` thì `ell^-` =
        `MISS_PENALTY_METERS` = 10,0 m — bản thảo mục 4.2 khoá con số này
        (*"the implementation uses a 10-m miss penalty"*).

    Ngoại lệ:
        ValueError: nếu `vi_tri_gt` không có đúng 2 phần tử.
    """
    gt = np.asarray(vi_tri_gt, dtype=np.float64).ravel()
    if gt.size != 2:
        raise ValueError(f"vi_tri_gt phải có 2 phần tử, nhận {gt.size}.")

    if track is None:
        return float(MISS_PENALTY_METERS), False
    return float(np.linalg.norm(track.position - gt)), True


def cap_nhat_gia_dinh(track: Track | None, measurement: Measurement) -> Track:
    """Áp cập nhật Kalman GIẢ ĐỊNH `U(b, z)` (bản thảo mục 4.2).

    Gọi lại **đúng hàm** `cap_nhat_kalman` của WI-2.6, không viết phép cập
    nhật thứ hai. Đây là ràng buộc quan trọng nhất của Nhóm 4: nhãn đo chênh
    lệch trước/sau **một cập nhật**, nên nếu phép giả định khác phép thật dù
    một chi tiết, nhãn sẽ mô tả một thứ không bao giờ xảy ra.

    **Khi không có track, tin nhắn SINH RA một track mới** thay vì không làm
    gì. Đây là cách đọc đúng của bản thảo mục 3.2 (*"Unmatched observations
    spawn tracks"*) áp vào tình huống giả định, và trùng bản tham chiếu
    `src/rba_v2u` (`experiment.py:88` dùng `allow_spawn=True`). Nếu thay
    bằng "không làm gì" thì `ell^+ = ell^- = 10 m` và `u = 0` cho toàn bộ
    19,2% candidate không có track — xoá sạch đúng nhóm mà một tin nhắn có
    giá trị cao nhất.

    Tham số:
        track: Track receiver `i(j)`, hoặc None.
        measurement: Quan sát của candidate (WI-2.2), gồm `z` và `R`.

    Trả về:
        `Track` MỚI sau cập nhật. Track truyền vào **không bị sửa** — điều
        kiện bắt buộc để tracker thật không hỏng (feature_plan.md mục 6.4).

        `tu_external=True` ở cả hai nhánh, vì đây là mô phỏng việc nhận tin
        từ UAV.
    """
    if track is None:
        return khoi_tao_track(
            track_id=-1,  # track giả định, không bao giờ vào tracker thật
            position=measurement.z[:2],
            velocity=measurement.z[2:] if measurement.velocity_known else None,
            measurement_covariance=measurement.R,
            tu_external=True,
        )
    return cap_nhat_kalman(track, measurement, tu_external=True)


def ton_that_sau_cap_nhat(track_sau: Track, vi_tri_gt: np.ndarray) -> float:
    """Tính `ell^+` — sai số bám SAU cập nhật giả định.

    Tham số:
        track_sau: Track trả về từ `cap_nhat_gia_dinh`.
        vi_tri_gt: `[x, y]` vị trí ground truth đã khớp.

    Trả về:
        `ell^+` (m), chuẩn Euclid.
    """
    gt = np.asarray(vi_tri_gt, dtype=np.float64).ravel()
    if gt.size != 2:
        raise ValueError(f"vi_tri_gt phải có 2 phần tử, nhận {gt.size}.")
    return float(np.linalg.norm(track_sau.position - gt))


def tinh_utility(
    track: Track | None,
    measurement: Measurement,
    gt_positions: np.ndarray,
    gate_metres: float = OFFLINE_GT_MATCH_GATE_METERS,
) -> NhanUtility:
    """Tính nhãn utility đầy đủ cho MỘT UAV candidate (WI-4.6).

    Trình tự đúng theo bản thảo mục 4.2:

    1. Khớp candidate với ground truth (WI-4.1). **Không khớp được thì dừng
       ngay, trả `u = 0`** — cố ý không tính `ell^-`/`ell^+`, vì không có
       `p^gt` thì hai đại lượng đó không tồn tại chứ không phải bằng 0.
    2. `ell^-` từ track hiện tại, hoặc miss penalty 10 m (WI-4.2).
    3. Cập nhật giả định trên bản mới (WI-4.3).
    4. `ell^+` từ track sau cập nhật (WI-4.4).
    5. `u = ell^- - ell^+` (WI-4.5).

    Tham số:
        track: Track receiver `i(j)` từ WI-2.4, hoặc None.
        measurement: Quan sát của candidate (WI-2.2). Phải là **cùng một**
            `Measurement` đã dùng để dựng đặc trưng, nếu không nhãn và đặc
            trưng sẽ nói về hai thứ khác nhau.
        gt_positions: `(n_gt, 2)` vị trí GT của **đúng frame đó** (WI-1.3).
        gate_metres: Gate khớp GT. Mặc định 5 m (LỰA CHỌN KỸ THUẬT).

    Trả về:
        `NhanUtility`. `utility` có thể **âm** — nghĩa là tin nhắn này làm
        bên nhận bám **tệ đi**, một kết quả hoàn toàn hợp lệ và chính là thứ
        RBA-Update cần học để tránh gửi.

    Tác dụng phụ:
        Không có — `track` truyền vào không bị sửa.
    """
    khop = khop_candidate_voi_gt(measurement.z[:2], gt_positions, gate_metres)

    if not khop.co_khop:
        return NhanUtility(
            utility=0.0,
            loss_before=None,
            loss_after=None,
            khop_duoc_gt=False,
            co_track_receiver=track is not None,
            khoang_cach_gt=khop.khoang_cach,
        )

    assert khop.vi_tri_gt is not None  # đảm bảo bởi bất biến của KetQuaKhopGT
    loss_before, co_track = ton_that_truoc_cap_nhat(track, khop.vi_tri_gt)
    track_sau = cap_nhat_gia_dinh(track, measurement)
    loss_after = ton_that_sau_cap_nhat(track_sau, khop.vi_tri_gt)

    return NhanUtility(
        utility=loss_before - loss_after,
        loss_before=loss_before,
        loss_after=loss_after,
        khop_duoc_gt=True,
        co_track_receiver=co_track,
        khoang_cach_gt=khop.khoang_cach,
    )
