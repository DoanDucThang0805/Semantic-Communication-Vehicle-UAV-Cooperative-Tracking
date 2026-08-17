"""measurement.py — Dựng vector đo `z` và hiệp phương sai đo `R`.

Thuộc: Nhóm 2, WI-2.2 (work_breakdown.md).
Định nghĩa/công thức gốc: bản thảo mục 3.2 (công thức sigma_p, sigma_v) và
mục 8 (vận tốc sender là sai phân hữu hạn của track hình học cục bộ).

Vai trò:
    Biến một hộp phát hiện của detector thành đầu vào mà bộ lọc Kalman dùng
    được. Có hai phần:

    1. **Hiệp phương sai đo R** — theo đúng công thức đã khóa của bản thảo:
       `sigma_p = max{0,25 · 2,5(1-c)}`, `sigma_v = max{0,5 · sigma_p}`,
       với `c` là điểm tin cậy của detector. Bản thảo nói rõ đây là **proxy**
       chứ không phải hiệp phương sai đã hiệu chuẩn (mục 8, hạn chế thứ tư).

    2. **Ước lượng vận tốc** — detector CHỈ xuất hộp (x, y, z, dài, rộng,
       cao, yaw, điểm tin cậy), **không có vận tốc**. Nhưng bộ bám cần
       `z = [x, y, vx, vy]`. Bản thảo giải quyết bằng cách theo vết hình học
       cục bộ ở phía sender rồi lấy sai phân hữu hạn — chính là những gì
       `GeometricVelocityTracker` ở đây làm.

    **Điểm bản thảo bỏ ngỏ và cách lấp:** công thức `sigma_v` giả định vận
    tốc LUÔN có. Nhưng lần đầu một xe xuất hiện thì chưa có gì để lấy sai
    phân. Khi đó module này đặt `vx = vy = 0` nhưng nới `sigma_v` lên
    `INITIAL_VELOCITY_STD` (15 m/s) — tức khai báo trung thực "tôi chưa biết
    vận tốc", thay vì tuyên bố sai số 0,5 m/s quanh một giá trị bịa ra.

Phụ thuộc module nội bộ:
    main_code.core.constants.

Không được phụ thuộc ngược:
    Không biết gì về ground truth hay chính sách truyền tin (ràng buộc G0).

Ràng buộc dữ liệu:
    Chỉ nhận thông tin có trong cache detector. Không đọc đĩa.

Tác dụng phụ:
    Các hàm dựng đo lường là hàm thuần. `GeometricVelocityTracker` CÓ trạng
    thái (nhớ frame trước) — đó là bản chất của việc lấy sai phân, và mỗi
    agent phải dùng một thể hiện riêng.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from main_code.core.constants import (
    FRAME_DT_SECONDS,
    GEOMETRIC_ASSOCIATION_GATE_METERS,
    INITIAL_VELOCITY_STD,
    SENDER_POSITION_SIGMA_FLOOR,
    SENDER_POSITION_SIGMA_SCALE,
    SENDER_VELOCITY_SIGMA_FLOOR,
    VELOCITY_DIFFERENCE_FRAMES,
)


def do_bat_dinh_sender(confidence: float) -> tuple[float, float]:
    """Suy độ bất định vị trí và vận tốc từ điểm tin cậy của detector.

    Công thức KHÓA theo bản thảo mục 3.2:

        sigma_p = max{0,25 ; 2,5 * (1 - c)}
        sigma_v = max{0,5  ; sigma_p}

    Bản thảo nói rõ (mục 8, hạn chế thứ tư) đây là **proxy** chứ không phải
    hiệp phương sai đã hiệu chuẩn của detector — detector official chỉ xuất
    điểm tin cậy, không xuất hiệp phương sai.

    Tham số:
        confidence: Điểm tin cậy của hộp, thuộc [0, 1]. Càng cao thì độ bất
            định càng nhỏ.

    Trả về:
        Cặp `(sigma_p, sigma_v)`, đơn vị mét và m/s.

    Ngoại lệ:
        ValueError: nếu `confidence` nằm ngoài [0, 1] — biên hệ thống, báo
            sớm còn hơn để một điểm tin cậy hỏng lan vào bộ lọc.
    """
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence phải thuộc [0, 1], nhận {confidence}.")

    sigma_p = max(
        SENDER_POSITION_SIGMA_FLOOR,
        SENDER_POSITION_SIGMA_SCALE * (1.0 - confidence),
    )
    sigma_v = max(SENDER_VELOCITY_SIGMA_FLOOR, sigma_p)
    return sigma_p, sigma_v


@dataclass(frozen=True)
class Measurement:
    """Một quan sát đã sẵn sàng đưa vào bước cập nhật Kalman.

    Ràng buộc:
        Bất biến. `z` và `R` luôn cùng thứ tự trạng thái `[x, y, vx, vy]`
        như `receiver_tracker.Track.mean`.
    """

    z: np.ndarray
    """Vector đo `[x, y, vx, vy]`, shape (4,)."""

    R: np.ndarray
    """Hiệp phương sai đo, ma trận chéo 4x4."""

    velocity_known: bool
    """True nếu `vx, vy` được ước lượng từ sai phân thật; False nghĩa là
    lần đầu thấy vật thể này nên vận tốc chỉ là giá trị 0 tạm, và `R` đã
    được nới rộng tương ứng."""

    confidence: float
    """Điểm tin cậy gốc của detector — giữ lại để dựng feature 11."""

    @property
    def sigma_pos(self) -> float:
        """Độ lệch chuẩn vị trí (m) mà `R` khai báo.

        Luôn bằng đúng công thức bản thảo `max{0,25 ; 2,5(1-c)}` vì nhánh
        "chưa biết vận tốc" không đụng tới thành phần vị trí. Dùng được cho
        cả bộ lọc lẫn **feature 9** (`candidate_sigma_pos`).
        """
        return float(np.sqrt(self.R[0, 0]))

    @property
    def sigma_vel(self) -> float:
        """Độ lệch chuẩn vận tốc (m/s) mà `R` khai báo — **CHỈ dùng cho BỘ LỌC**.

        ⚠️ **KHÔNG dùng làm feature 10.** Khi `velocity_known is False`, giá
        trị này bị nới lên `INITIAL_VELOCITY_STD` = 15 m/s để bộ lọc không
        tin vào một vận tốc bịa ra — đúng cho phép cập nhật Kalman, nhưng
        **sai** cho đặc trưng, vì bản thảo mục 3.2 khoá cứng
        `sigma_v = max{0,5 ; sigma_p}`, tức không quá 2,5 m/s về lý thuyết
        (và không quá 2,0 m/s trên dữ liệu thật, do detector đã lọc ở ngưỡng
        tin cậy 0,2).

        Đã đo trên dữ liệu thật: **9,44% UAV candidate** (1.578/16.712) rơi
        vào nhánh này. Nếu Nhóm 3 lấy nhầm thuộc tính này, gần 1/10 số dòng
        huấn luyện sẽ mang giá trị 15,0 thay vì ~1,35 — Random Forest sẽ học
        được một biến ẩn ("vật thể vừa mới xuất hiện") mà bản thảo không hề
        đưa vào feature 10.

        Dùng `sigma_vel_ban_thao` cho feature 10 và cho trường 8 bit
        "velocity uncertainty" của gói tin (bản thảo Bảng 3).
        """
        return float(np.sqrt(self.R[2, 2]))

    @property
    def sigma_vel_ban_thao(self) -> float:
        """Độ lệch chuẩn vận tốc theo **đúng công thức bản thảo** — dùng cho feature 10.

        Trả về `max{0,5 ; sigma_p}` tính lại từ `confidence` gốc, không phụ
        thuộc việc đã ước lượng được vận tốc hay chưa. Đây là đại lượng mà
        bên gửi thực sự đóng gói và truyền đi (bản thảo Bảng 3), nên nó mới
        là thứ bên nhận quan sát được.
        """
        return do_bat_dinh_sender(self.confidence)[1]


def tao_do_luong(
    x: float,
    y: float,
    confidence: float,
    velocity: np.ndarray | None = None,
) -> Measurement:
    """Dựng vector đo và hiệp phương sai đo từ một hộp phát hiện.

    Tham số:
        x, y: Vị trí tâm hộp trong hệ toạ độ agent 1 (m).
        confidence: Điểm tin cậy detector, thuộc [0, 1].
        velocity: `[vx, vy]` nếu đã ước lượng được (m/s), None nếu đây là
            lần đầu thấy vật thể nên chưa lấy được sai phân.

    Trả về:
        `Measurement`. Khi `velocity is None`, vận tốc đặt bằng 0 nhưng độ
        bất định vận tốc được nới lên `INITIAL_VELOCITY_STD` — bản thảo
        không nói tới trường hợp này, và khai báo "chưa biết" trung thực hơn
        nhiều so với việc tuyên bố sai số 0,5 m/s quanh một số bịa ra.

    Ngoại lệ:
        ValueError: nếu `confidence` ngoài [0, 1] hoặc `velocity` sai kích
            thước.
    """
    sigma_p, sigma_v = do_bat_dinh_sender(confidence)

    if velocity is None:
        vx, vy = 0.0, 0.0
        sigma_v = INITIAL_VELOCITY_STD
        velocity_known = False
    else:
        van_toc = np.asarray(velocity, dtype=np.float64).ravel()
        if van_toc.size != 2:
            raise ValueError(f"velocity phải có 2 phần tử, nhận {van_toc.size}.")
        vx, vy = float(van_toc[0]), float(van_toc[1])
        velocity_known = True

    return Measurement(
        z=np.array([x, y, vx, vy], dtype=np.float64),
        R=np.diag([sigma_p**2, sigma_p**2, sigma_v**2, sigma_v**2]).astype(np.float64),
        velocity_known=velocity_known,
        confidence=float(confidence),
    )


@dataclass
class _VetHinhHoc:
    """Một vệt hình học cục bộ: nhớ LỊCH SỬ vị trí để lấy sai phân nhiều frame.

    Giữ cả lịch sử (không chỉ vị trí gần nhất) vì sai phân trên khoảng dài
    hơn cho vận tốc chính xác hơn nhiều — xem docstring của
    `GeometricVelocityTracker`.
    """

    lich_su: list[tuple[int, np.ndarray]]
    """Danh sách `(frame_id, vị trí)` theo thứ tự thời gian, mới nhất ở cuối."""

    @property
    def moi_nhat(self) -> np.ndarray:
        """Vị trí ở frame gần nhất."""
        return self.lich_su[-1][1]

    def diem_lui(self, so_frame: int) -> tuple[int, np.ndarray] | None:
        """Lấy mốc cách đây `so_frame` frame để làm gốc sai phân.

        Dùng **tối đa lịch sử đang có**: khi vật thể mới được thấy vài lần,
        khoảng sai phân ngắn hơn mong muốn nhưng vẫn tốt hơn là không có
        vận tốc. Khoảng sẽ tự dài dần lên tới `so_frame` khi vệt sống lâu.

        Tham số:
            so_frame: Số frame muốn lùi lại (tối đa).

        Trả về:
            Cặp `(frame_id, vị trí)` của mốc lùi xa nhất còn trong lịch sử,
            hoặc None nếu chưa có mốc nào.
        """
        if not self.lich_su:
            return None
        chi_so = max(0, len(self.lich_su) - 1 - so_frame)
        return self.lich_su[chi_so]


@dataclass
class GeometricVelocityTracker:
    """Theo vết hình học cục bộ của MỘT agent để suy ra vận tốc.

    Bản thảo mục 8 mô tả: "sender velocities are finite differences of
    sender-local geometric tracks". Lớp này hiện thực đúng ý đó — ghép các
    hộp phát hiện qua các frame rồi lấy sai phân vị trí.

    **Sai phân LÙI nhiều frame (mặc định 3), không phải 1 frame và cũng
    không phải sai phân trung tâm.** Đo trên detection thật, sai số so với
    ground truth:

        lùi 1 frame : trung vị 1,60 m/s
        lùi 3 frame : trung vị 0,66 m/s   <- đang dùng
        lùi 5 frame : trung vị 0,51 m/s
        trung tâm   : trung vị 0,91 m/s

    Sai phân **trung tâm** mượt hơn lùi-1-frame nhưng phải dùng vị trí ở
    frame **tương lai** — một UAV đang bay không thể biết trước, nên dùng nó
    là lạc quan hoá kết quả. Lùi 3 frame vừa **nhân quả** vừa chính xác hơn
    cả trung tâm, nên là lựa chọn tốt nhất trong ba cách.

    **Ghép nối dùng "láng giềng gần nhất TƯƠNG HỖ"**: hai hộp chỉ được ghép
    nếu chúng là láng giềng gần nhất của NHAU. Chặt hơn kiểu tham lam thông
    thường và giảm hẳn nguy cơ ghép nhầm khi hai xe đi sát nhau — vốn là rủi
    ro chính, vì ghép nhầm tạo ra vận tốc rác mà lại được gán độ tin cậy cao.

    Ràng buộc:
        Mỗi agent phải dùng **một thể hiện riêng**; dùng chung sẽ ghép nhầm
        hộp của xe với hộp của UAV. Mỗi sequence cũng phải tạo mới (gọi
        `reset()`), vì hai sequence khác nhau không liên tục về thời gian.
    """

    gate_metres: float = GEOMETRIC_ASSOCIATION_GATE_METERS
    dt: float = FRAME_DT_SECONDS
    so_frame_sai_phan: int = VELOCITY_DIFFERENCE_FRAMES
    _vet_truoc: list[_VetHinhHoc] = field(default_factory=list)

    def reset(self) -> None:
        """Xoá toàn bộ trạng thái — bắt buộc gọi khi sang sequence mới."""
        self._vet_truoc = []

    def _ghep_tuong_ho(self, vi_tri_moi: np.ndarray) -> dict[int, int]:
        """Ghép hộp mới với vệt cũ theo láng giềng gần nhất tương hỗ.

        Tham số:
            vi_tri_moi: `(n_moi, 2)` vị trí các hộp của frame hiện tại.

        Trả về:
            Dict `chi_so_hop_moi -> chi_so_vet_cu`. Hộp không ghép được thì
            không xuất hiện trong dict.
        """
        if not self._vet_truoc or vi_tri_moi.shape[0] == 0:
            return {}

        vi_tri_cu = np.array([v.moi_nhat for v in self._vet_truoc])
        khoang_cach = np.linalg.norm(
            vi_tri_moi[:, None, :] - vi_tri_cu[None, :, :], axis=-1
        )

        gan_nhat_cua_moi = np.argmin(khoang_cach, axis=1)
        gan_nhat_cua_cu = np.argmin(khoang_cach, axis=0)

        ket_qua: dict[int, int] = {}
        for i_moi, i_cu in enumerate(gan_nhat_cua_moi):
            # Điều kiện tương hỗ: vệt cũ cũng phải coi hộp mới này là gần nhất.
            if gan_nhat_cua_cu[i_cu] != i_moi:
                continue
            if khoang_cach[i_moi, i_cu] > self.gate_metres:
                continue
            ket_qua[i_moi] = int(i_cu)
        return ket_qua

    def cap_nhat_frame(
        self, positions: np.ndarray, frame_id: int
    ) -> list[np.ndarray | None]:
        """Nạp các hộp của một frame, trả về vận tốc ước lượng cho từng hộp.

        Tham số:
            positions: `(n_hop, 2)` vị trí tâm các hộp của frame này, hệ toạ
                độ agent 1. Có thể rỗng.
            frame_id: Số thứ tự frame trong sequence — dùng để tính đúng
                khoảng thời gian khi có frame bị nhảy cách.

        Trả về:
            Danh sách dài `n_hop`, mỗi phần tử là mảng `[vx, vy]` nếu ghép
            được với frame trước, hoặc `None` nếu đây là lần đầu thấy vật
            thể (chưa lấy được sai phân).

        Tác dụng phụ:
            Cập nhật trạng thái nội bộ để lần gọi sau lấy sai phân được.
        """
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        ghep = self._ghep_tuong_ho(positions)

        van_toc: list[np.ndarray | None] = []
        vet_moi: list[_VetHinhHoc] = []

        for i_moi in range(positions.shape[0]):
            i_cu = ghep.get(i_moi)
            vi_tri = positions[i_moi].copy()

            if i_cu is None:
                # Lần đầu thấy vật thể này: bắt đầu một vệt mới, chưa có gì
                # để lấy sai phân.
                van_toc.append(None)
                vet_moi.append(_VetHinhHoc(lich_su=[(frame_id, vi_tri)]))
                continue

            vet = self._vet_truoc[i_cu]
            moc = vet.diem_lui(self.so_frame_sai_phan - 1)
            lich_su = [*vet.lich_su, (frame_id, vi_tri)]
            # Chỉ giữ đúng số mốc cần thiết để lấy sai phân, tránh phình bộ nhớ.
            vet_moi.append(
                _VetHinhHoc(lich_su=lich_su[-(self.so_frame_sai_phan + 1) :])
            )

            if moc is None:
                van_toc.append(None)
                continue
            frame_goc, vi_tri_goc = moc
            khoang_thoi_gian = (frame_id - frame_goc) * self.dt
            if khoang_thoi_gian <= 0:
                van_toc.append(None)
                continue
            van_toc.append((vi_tri - vi_tri_goc) / khoang_thoi_gian)

        self._vet_truoc = vet_moi
        return van_toc

    def do_luong_cho_frame(
        self, positions: np.ndarray, confidences: np.ndarray, frame_id: int
    ) -> list[Measurement]:
        """Tiện ích: ước lượng vận tốc rồi dựng luôn `Measurement` cho cả frame.

        Tham số:
            positions: `(n_hop, 2)` vị trí tâm các hộp.
            confidences: `(n_hop,)` điểm tin cậy tương ứng.
            frame_id: Số thứ tự frame trong sequence.

        Trả về:
            Danh sách `Measurement` cùng thứ tự với `positions`.

        Ngoại lệ:
            ValueError: nếu `positions` và `confidences` lệch số lượng.
        """
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        confidences = np.asarray(confidences, dtype=np.float64).ravel()
        if positions.shape[0] != confidences.shape[0]:
            raise ValueError(
                f"Lệch số lượng: {positions.shape[0]} vị trí nhưng "
                f"{confidences.shape[0]} điểm tin cậy."
            )

        van_toc = self.cap_nhat_frame(positions, frame_id)
        return [
            tao_do_luong(
                x=float(positions[i, 0]),
                y=float(positions[i, 1]),
                confidence=float(confidences[i]),
                velocity=van_toc[i],
            )
            for i in range(positions.shape[0])
        ]
