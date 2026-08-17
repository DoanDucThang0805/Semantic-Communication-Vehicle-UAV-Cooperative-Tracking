"""kalman_update.py — Phép cập nhật Kalman, dùng chung cho thật và giả định.

Thuộc: Nhóm 2, WI-2.6 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 3.2 (mô hình đo), mục 4.2 (cập nhật giả định
`U(b, z)`), mục 4.4 (cập nhật thật khi tin được giao).

Vai trò:
    Đây là **hàm cập nhật DUY NHẤT** của toàn dự án. Cả ba nơi dưới đây đều
    phải gọi đúng nó, không được viết lại công thức:

    | Nơi gọi | Mục đích |
    |---|---|
    | WI-6.1 | Cập nhật thật bằng quan sát của xe |
    | WI-4.3 | Cập nhật **giả định** trên bản sao, để tính nhãn utility |
    | WI-8.3 | Cập nhật thật khi tin UAV được giao |

    Lý do phải dùng chung: nhãn utility là `u = ell^- - ell^+`, tức chênh
    lệch sai số TRƯỚC và SAU một cập nhật giả định. Nếu phép giả định khác
    phép thật dù chỉ một chi tiết, nhãn sẽ mô tả một thứ **không bao giờ xảy
    ra**, và mô hình học được sẽ vô nghĩa dù mọi test khác đều xanh.

    **Ma trận quan sát H là ma trận đơn vị** vì bản thảo mục 3.2 định nghĩa
    `z = [x, y, vx, vy]` — đúng bằng vector trạng thái. Nhờ vậy công thức
    gọn lại: `S = P + R`, `K = P S^-1`.

Hai điểm làm khác bản tham chiếu `src/rba_v2u`, đều vì lý do số học:

    1. **Dùng `solve` thay cho `inv`.** Bản tham chiếu tính
       `K = P @ np.linalg.inv(P + R)`. Nghịch đảo tường minh kém ổn định hơn
       và tốn hơn giải hệ; ở đây dùng `np.linalg.solve` (giải `Sᵀ Kᵀ = Pᵀ`).

    2. **Dùng dạng Joseph cho hiệp phương sai** thay vì `P = (I - K) P`.
       Dạng rút gọn `(I-K)P` đúng về đại số nhưng qua hàng trăm frame sẽ
       tích luỹ sai số dấu phẩy động, làm `P` mất đối xứng và có thể mất tính
       nửa xác định dương — khi đó `tr(P)` (feature 1) và `position_std`
       (feature 2) sẽ ra giá trị vô nghĩa. Dạng Joseph
       `P = (I-K)P(I-K)ᵀ + K R Kᵀ` là tổng của hai dạng toàn phương nên
       **luôn** đối xứng và nửa xác định dương, bất kể sai số làm tròn.
       Với bài này `P` trực tiếp sinh ra 3 trong 16 đặc trưng nên độ tin cậy
       của nó đáng giá hơn chút chi phí tính toán.

Phụ thuộc module nội bộ:
    main_code.tracking.receiver_tracker, main_code.tracking.measurement,
    main_code.tracking.lifecycle.

Không được phụ thuộc ngược:
    Không biết gì về ground truth hay chính sách truyền tin (ràng buộc G0).

Ràng buộc dữ liệu:
    Không đọc đĩa.

Tác dụng phụ:
    Không có — hàm thuần, trả về `Track` mới. Đây là điều kiện để cập nhật
    giả định (WI-4.3) không làm hỏng tracker thật.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from main_code.tracking.lifecycle import danh_dau_da_cap_nhat
from main_code.tracking.measurement import Measurement
from main_code.tracking.receiver_tracker import SO_CHIEU_TRANG_THAI, Track


def _doi_xung_hoa(P: np.ndarray) -> np.ndarray:
    """Ép ma trận về đối xứng để triệt tiêu lệch do sai số làm tròn.

    Tham số:
        P: Ma trận vuông, về mặt toán học phải đối xứng.

    Trả về:
        `(P + P^T) / 2` — bằng chính P nếu P đã đối xứng, và là phép chiếu
        gần nhất về không gian ma trận đối xứng nếu chưa.
    """
    return (P + P.T) / 2.0


def do_moi_quan_sat(track: Track, measurement: Measurement) -> np.ndarray:
    """Tính innovation `nu = z - x_du_doan` (bản thảo eq. 5).

    Tham số:
        track: Track **đã dự đoán tới frame hiện tại**.
        measurement: Quan sát đã dựng ở WI-2.2.

    Trả về:
        Vector `(4,)` chênh lệch giữa quan sát và dự đoán, thứ tự
        `[dx, dy, dvx, dvy]`.
    """
    return measurement.z - track.mean


def nis_day_du(track: Track, measurement: Measurement) -> float:
    """Tính NIS đầy đủ `nu^T S^-1 nu` — **chỉ dùng để CHẨN ĐOÁN bộ lọc**.

    ⚠️ Đây KHÔNG phải feature 8. Bản thảo mục 4.1 định nghĩa feature 8 là
    một **dạng xấp xỉ**: "the squared center innovation divided by receiver
    and candidate position variance" — chỉ dùng thành phần vị trí. Hàm này
    dùng đầy đủ 4 chiều và ma trận `S` thật, phục vụ kiểm tra tính nhất quán
    của bộ lọc (NIS trung bình phải xấp xỉ số chiều đo, tức 4, nếu `P0`,
    `Q`, `R` được hiệu chuẩn đúng).

    Tham số:
        track: Track đã dự đoán.
        measurement: Quan sát.

    Trả về:
        Giá trị NIS không âm.
    """
    nu = do_moi_quan_sat(track, measurement)
    S = _doi_xung_hoa(track.covariance + measurement.R)
    return float(nu @ np.linalg.solve(S, nu))


def cap_nhat_kalman(
    track: Track, measurement: Measurement, tu_external: bool = False
) -> Track:
    """Cập nhật niềm tin của một track bằng một quan sát.

    Công thức Kalman với `H = I` (xem docstring module):

        nu = z - x                      (innovation)
        S  = P + R                      (hiệp phương sai innovation)
        K  = P S^-1                     (Kalman gain, giải bằng `solve`)
        x' = x + K nu
        P' = (I-K) P (I-K)^T + K R K^T  (dạng Joseph)

    Đồng thời đặt lại bộ đếm qua `lifecycle.danh_dau_da_cap_nhat` — cố ý gộp
    vào đây để không thể quên: một lần cập nhật vừa đổi niềm tin vừa là một
    sự kiện trong vòng đời track, tách ra sẽ tạo khe hở cho lỗi "cập nhật
    xong mà bộ đếm vẫn tưởng là đang mất dấu".

    Tham số:
        track: Track **đã dự đoán tới frame hiện tại**. Cập nhật một track
            chưa dự đoán sẽ trộn lẫn hai thời điểm khác nhau.
        measurement: Quan sát đã dựng ở WI-2.2 (gồm `z` và `R`).
        tu_external: True nếu nguồn là **tin từ UAV** — khi đó
            `frames_since_external_update` về 0. False nếu là quan sát của
            chính xe, khi đó bộ đếm hợp tác **giữ nguyên** (xem WI-2.5).

    Trả về:
        `Track` MỚI với niềm tin đã cập nhật và bộ đếm đã đặt lại. Track
        truyền vào không bị sửa.

    Ngoại lệ:
        ValueError: nếu `measurement.z` hoặc `measurement.R` sai kích thước.
        numpy.linalg.LinAlgError: nếu `S` suy biến — chỉ xảy ra khi cả `P`
            lẫn `R` cùng bằng 0 ở một chiều nào đó, tức dữ liệu vào đã hỏng.
    """
    if measurement.z.shape != (SO_CHIEU_TRANG_THAI,):
        raise ValueError(
            f"measurement.z phải có shape ({SO_CHIEU_TRANG_THAI},), "
            f"nhận {measurement.z.shape}."
        )
    if measurement.R.shape != (SO_CHIEU_TRANG_THAI, SO_CHIEU_TRANG_THAI):
        raise ValueError(
            f"measurement.R phải có shape "
            f"({SO_CHIEU_TRANG_THAI}, {SO_CHIEU_TRANG_THAI}), "
            f"nhận {measurement.R.shape}."
        )

    P = track.covariance
    R = measurement.R
    nu = do_moi_quan_sat(track, measurement)

    S = _doi_xung_hoa(P + R)
    # K = P @ S^-1, giải dưới dạng hệ tuyến tính cho ổn định số học:
    # S^T K^T = P^T, mà S đối xứng nên S K^T = P^T.
    K = np.linalg.solve(S, P.T).T

    mean_moi = track.mean + K @ nu

    I_tru_K = np.eye(SO_CHIEU_TRANG_THAI) - K
    P_moi = _doi_xung_hoa(I_tru_K @ P @ I_tru_K.T + K @ R @ K.T)

    da_cap_nhat = replace(track, mean=mean_moi, covariance=P_moi)
    return danh_dau_da_cap_nhat(da_cap_nhat, tu_external=tu_external)
