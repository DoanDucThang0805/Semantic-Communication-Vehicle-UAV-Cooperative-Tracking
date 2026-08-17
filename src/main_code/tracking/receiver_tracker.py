"""receiver_tracker.py — Bộ bám phía nhận: trạng thái track và bước dự đoán.

Thuộc: Nhóm 2, WI-2.1 (work_breakdown.md).
Định nghĩa/công thức gốc: feature_plan.md mục 4; bản thảo mục 3.2, eq. 2-3.

Vai trò:
    Định nghĩa trạng thái một track của bộ bám phía xe (receiver) và bước
    **dự đoán** theo mô hình vận tốc không đổi (constant velocity). Đây là
    nền cho mọi thứ phía sau: 6 trong 16 đặc trưng lấy trực tiếp từ trạng
    thái này (nhóm Receiver belief), và nhãn utility được tính bằng cách so
    sai số của track trước/sau một cập nhật giả định.

    Trạng thái theo bản thảo eq. 2: `x = [x, y, vx, vy]^T` với niềm tin
    `b = N(x_mu, P)`. Chuyển trạng thái theo eq. 3 với `dt = 0,1 s`.

Phụ thuộc module nội bộ:
    main_code.core.constants.

Không được phụ thuộc ngược:
    Module này KHÔNG biết gì về ground truth, nhãn utility hay chính sách
    truyền tin — chỉ thao tác trên trạng thái track (ràng buộc G0).

Ràng buộc dữ liệu:
    Không đọc dữ liệu từ đĩa; mọi thứ do bên gọi truyền vào.

Tác dụng phụ:
    Không có — mọi hàm là hàm thuần, trả về đối tượng MỚI thay vì sửa đối
    tượng đầu vào. Đây là điều kiện bắt buộc để bước cập nhật giả định ở
    WI-4.3 không vô tình làm hỏng tracker thật.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final

import numpy as np

from main_code.core.constants import (
    FRAME_DT_SECONDS,
    INITIAL_POSITION_STD,
    INITIAL_VELOCITY_STD,
    NEVER_RECEIVED_EXTERNAL_UPDATE,
    PROCESS_NOISE_ACCEL_STD,
)

# Chỉ số các thành phần trong vector trạng thái [x, y, vx, vy].
CHI_SO_X: Final[int] = 0
CHI_SO_Y: Final[int] = 1
CHI_SO_VX: Final[int] = 2
CHI_SO_VY: Final[int] = 3
SO_CHIEU_TRANG_THAI: Final[int] = 4


def ma_tran_chuyen_trang_thai(dt: float = FRAME_DT_SECONDS) -> np.ndarray:
    """Ma trận chuyển trạng thái F của mô hình vận tốc không đổi.

    Theo bản thảo eq. 3, với thứ tự trạng thái `[x, y, vx, vy]`:

        F = [[1, 0, dt,  0],
             [0, 1,  0, dt],
             [0, 0,  1,  0],
             [0, 0,  0,  1]]

    Tham số:
        dt: Chu kỳ giữa hai frame, đơn vị giây. Mặc định 0,1 s (bản thảo).

    Trả về:
        Ma trận 4x4 float64.
    """
    F = np.eye(SO_CHIEU_TRANG_THAI, dtype=np.float64)
    F[CHI_SO_X, CHI_SO_VX] = dt
    F[CHI_SO_Y, CHI_SO_VY] = dt
    return F


def ma_tran_nhieu_qua_trinh(
    dt: float = FRAME_DT_SECONDS, accel_std: float = PROCESS_NOISE_ACCEL_STD
) -> np.ndarray:
    """Ma trận hiệp phương sai nhiễu quá trình Q, mô hình white-acceleration.

    Bản thảo (eq. 3) nêu "the process covariance follows a white-acceleration
    model" nhưng không cho số. Mô hình này coi gia tốc là nhiễu trắng có độ
    lệch chuẩn `accel_std`; tích phân qua một chu kỳ `dt` cho ra, với mỗi
    trục độc lập:

        Q_truc = accel_std^2 * [[dt^4/4, dt^3/2],
                                [dt^3/2, dt^2  ]]

    Số hạng chéo `dt^3/2` là tương quan giữa vị trí và vận tốc — bỏ nó đi
    (dùng Q chéo) sẽ khiến bộ lọc đánh giá sai độ bất định, nên giữ đầy đủ.

    Tham số:
        dt: Chu kỳ giữa hai frame (giây).
        accel_std: Độ lệch chuẩn gia tốc (m/s^2). Mặc định
            `PROCESS_NOISE_ACCEL_STD` = 1,5 — **đo từ ground truth của chính
            bộ dữ liệu này**, không phải số phỏng đoán (xem constants.py).

    Trả về:
        Ma trận 4x4 đối xứng, nửa xác định dương.
    """
    q = float(accel_std) ** 2
    Q = np.zeros((SO_CHIEU_TRANG_THAI, SO_CHIEU_TRANG_THAI), dtype=np.float64)
    var_vi_tri = q * dt**4 / 4.0
    cheo = q * dt**3 / 2.0
    var_van_toc = q * dt**2

    for i_vi_tri, i_van_toc in ((CHI_SO_X, CHI_SO_VX), (CHI_SO_Y, CHI_SO_VY)):
        Q[i_vi_tri, i_vi_tri] = var_vi_tri
        Q[i_van_toc, i_van_toc] = var_van_toc
        Q[i_vi_tri, i_van_toc] = cheo
        Q[i_van_toc, i_vi_tri] = cheo
    return Q


def hiep_phuong_sai_khoi_tao(
    position_std: float = INITIAL_POSITION_STD,
    velocity_std: float = INITIAL_VELOCITY_STD,
) -> np.ndarray:
    """Hiệp phương sai P0 khi khởi tạo một track mới.

    Cũng chính là "initial receiver uncertainty" mà bản thảo mục 4.1 nhắc
    tới để dùng làm giá trị thay thế khi một UAV candidate không tìm được
    track hợp lệ nào.

    Độ bất định vận tốc lớn hơn hẳn vị trí là có chủ đích: lúc mới sinh
    track từ một lần phát hiện duy nhất, ta biết vị trí khá rõ nhưng **chưa
    biết gì về vận tốc** (cần ít nhất hai frame mới ước lượng được).

    Tham số:
        position_std: Độ lệch chuẩn vị trí ban đầu (m).
        velocity_std: Độ lệch chuẩn vận tốc ban đầu (m/s).

    Trả về:
        Ma trận chéo 4x4.
    """
    return np.diag(
        [
            position_std**2,
            position_std**2,
            velocity_std**2,
            velocity_std**2,
        ]
    ).astype(np.float64)


@dataclass(frozen=True)
class Track:
    """Một track của bộ bám phía nhận: niềm tin về trạng thái + lịch sử.

    Ràng buộc:
        Bất biến (frozen). Mọi thao tác trả về `Track` mới — điều kiện bắt
        buộc để cập nhật giả định (WI-4.3) không làm hỏng tracker thật.
    """

    track_id: int
    """Định danh nội bộ của track. KHÔNG liên quan gì tới `object_id` của
    ground truth — bộ bám online không được biết ground truth (ràng buộc G0)."""

    mean: np.ndarray
    """Vector trạng thái `[x, y, vx, vy]`, shape (4,), đơn vị m và m/s."""

    covariance: np.ndarray
    """Ma trận hiệp phương sai P, shape (4, 4)."""

    age: int = 0
    """Số frame kể từ khi track được sinh. Đơn vị **frame** (không phải
    giây) — thống nhất toàn hệ thống, là feature 4."""

    frames_since_external_update: int = NEVER_RECEIVED_EXTERNAL_UPDATE
    """Số frame kể từ lần track này nhận cập nhật từ **UAV**. Cập nhật bằng
    quan sát của chính xe KHÔNG làm bộ đếm này về 0 — đó là điểm mấu chốt
    của feature 5, vì nó đo độ 'cũ' của thông tin hợp tác.

    Mặc định là `NEVER_RECEIVED_EXTERNAL_UPDATE` (10.000) chứ KHÔNG phải 0:
    track vừa sinh ra từ quan sát của xe thì **chưa bao giờ** nhận tin UAV,
    khác hẳn với "vừa nhận tin xong". Khởi tạo bằng 0 sẽ khiến track 200
    frame chưa từng hợp tác cho cùng giá trị với track nhận tin cách đây 200
    frame — mất trắng một thông tin mà feature 5 lẽ ra phải mang. Cách này
    học từ bản tham chiếu `src/rba_v2u`."""

    missed_frames: int = 0
    """Số frame liên tiếp không được cập nhật bởi bất kỳ nguồn nào. Track bị
    xoá khi vượt `TRACK_MAX_MISSED_FRAMES` (WI-2.5)."""

    @property
    def position(self) -> np.ndarray:
        """Vị trí `[x, y]` hiện tại, shape (2,)."""
        return self.mean[:2]

    @property
    def velocity(self) -> np.ndarray:
        """Vận tốc `[vx, vy]` hiện tại, shape (2,)."""
        return self.mean[2:]

    @property
    def speed(self) -> float:
        """Tốc độ (độ lớn vận tốc), đơn vị m/s."""
        return float(np.hypot(self.mean[CHI_SO_VX], self.mean[CHI_SO_VY]))


def khoi_tao_track(
    track_id: int,
    position: np.ndarray,
    velocity: np.ndarray | None = None,
    covariance: np.ndarray | None = None,
    measurement_covariance: np.ndarray | None = None,
    tu_external: bool = False,
) -> Track:
    """Sinh một track mới từ một lần phát hiện.

    Tham số:
        track_id: Định danh nội bộ cho track mới.
        position: `[x, y]` vị trí quan sát được.
        velocity: `[vx, vy]` nếu đã ước lượng được, None thì đặt bằng 0 —
            hợp lý vì độ bất định vận tốc ban đầu vốn rất lớn (15 m/s), nên
            bộ lọc sẽ nhanh chóng học vận tốc thật từ các frame sau.
        covariance: P0 truyền tay. None thì dùng `hiep_phuong_sai_khoi_tao()`.
        measurement_covariance: `R` của lần đo sinh ra track này. Nếu có,
            P0 lấy **max theo từng phần tử đường chéo** giữa P0 mặc định và
            R — để không bao giờ tự tin hơn chính phép đo đã tạo ra nó. Cách
            này học từ bản tham chiếu `src/rba_v2u`.
        tu_external: True nếu track được sinh từ một quan sát của **UAV**.
            Khi đó bộ đếm `frames_since_external_update` bắt đầu từ 0 (vừa
            nhận tin hợp tác); ngược lại bắt đầu từ
            `NEVER_RECEIVED_EXTERNAL_UPDATE`.

    Trả về:
        `Track` mới với `age = 0`.

    Ngoại lệ:
        ValueError: nếu `position`/`velocity`/`covariance` sai kích thước.
    """
    position = np.asarray(position, dtype=np.float64).ravel()
    if position.size != 2:
        raise ValueError(f"position phải có 2 phần tử, nhận {position.size}.")

    if velocity is None:
        velocity = np.zeros(2, dtype=np.float64)
    else:
        velocity = np.asarray(velocity, dtype=np.float64).ravel()
        if velocity.size != 2:
            raise ValueError(f"velocity phải có 2 phần tử, nhận {velocity.size}.")

    mean = np.concatenate([position, velocity])
    P = (
        hiep_phuong_sai_khoi_tao()
        if covariance is None
        else np.asarray(covariance, dtype=np.float64)
    )
    if P.shape != (SO_CHIEU_TRANG_THAI, SO_CHIEU_TRANG_THAI):
        raise ValueError(f"covariance phải là ma trận 4x4, nhận {P.shape}.")
    P = P.copy()

    if measurement_covariance is not None:
        R = np.asarray(measurement_covariance, dtype=np.float64)
        if R.shape != (SO_CHIEU_TRANG_THAI, SO_CHIEU_TRANG_THAI):
            raise ValueError(
                f"measurement_covariance phải là ma trận 4x4, nhận {R.shape}."
            )
        # Không bao giờ tự tin hơn phép đo đã sinh ra track này: lấy max trên
        # đường chéo. Ví dụ detection điểm tin cậy thấp có sigma_p = 2,5 m
        # trong khi P0 chỉ 2,0 m — khi đó phải theo detection.
        cheo = np.maximum(np.diag(P), np.diag(R))
        np.fill_diagonal(P, cheo)

    return Track(
        track_id=track_id,
        mean=mean,
        covariance=P,
        frames_since_external_update=(
            0 if tu_external else NEVER_RECEIVED_EXTERNAL_UPDATE
        ),
    )


def du_doan(
    track: Track,
    dt: float = FRAME_DT_SECONDS,
    accel_std: float = PROCESS_NOISE_ACCEL_STD,
) -> Track:
    """Dự đoán track tiến lên một frame theo mô hình vận tốc không đổi.

    Bước dự đoán Kalman chuẩn. Bản thảo eq. 3 cho phần trạng thái
    (`x_du_doan = F @ x`); phần hiệp phương sai (`P_du_doan = F @ P @ F^T + Q`)
    là dạng chuẩn đi kèm, bản thảo không viết ra nhưng nó là hệ quả trực
    tiếp của mô hình tuyến tính-Gauss mà bản thảo đã nêu.

    Đồng thời tăng ba bộ đếm thời gian: `age`, `frames_since_external_update`
    và `missed_frames`. Bộ đếm cuối sẽ được đặt lại về 0 nếu track được cập
    nhật ở bước sau trong cùng frame — việc đó thuộc WI-2.3/WI-2.5.

    Tham số:
        track: Track cần dự đoán.
        dt: Chu kỳ giữa hai frame (giây).
        accel_std: Độ lệch chuẩn gia tốc của nhiễu quá trình.

    Trả về:
        `Track` MỚI đã dự đoán. Track truyền vào **không bị sửa**.
    """
    F = ma_tran_chuyen_trang_thai(dt)
    Q = ma_tran_nhieu_qua_trinh(dt, accel_std)

    mean_moi = F @ track.mean
    P_moi = F @ track.covariance @ F.T + Q

    return replace(
        track,
        mean=mean_moi,
        covariance=P_moi,
        age=track.age + 1,
        frames_since_external_update=track.frames_since_external_update + 1,
        missed_frames=track.missed_frames + 1,
    )


def du_doan_tat_ca(
    tracks: list[Track],
    dt: float = FRAME_DT_SECONDS,
    accel_std: float = PROCESS_NOISE_ACCEL_STD,
) -> list[Track]:
    """Dự đoán toàn bộ track tiến lên một frame.

    Tham số:
        tracks: Danh sách track hiện có.
        dt: Chu kỳ giữa hai frame (giây).
        accel_std: Độ lệch chuẩn gia tốc.

    Trả về:
        Danh sách track MỚI, cùng thứ tự. Danh sách và các track đầu vào
        đều không bị sửa.
    """
    return [du_doan(track, dt, accel_std) for track in tracks]
