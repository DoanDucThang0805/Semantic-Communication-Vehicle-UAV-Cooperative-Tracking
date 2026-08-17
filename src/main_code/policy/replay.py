"""replay.py — Chạy lại toàn bộ pipeline với từng chính sách, cập nhật tracker THẬT.

Thuộc: Nhóm 8, WI-8.3 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 4.4 và Bảng 4 (quy trình online).

Vai trò:
    Đây là nơi RBA-Update thực sự **chạy như một hệ thống**, khác hẳn Nhóm 6
    (chỉ dựng bảng dữ liệu). Với mỗi chính sách, chạy một vòng bám **độc
    lập**: quyết định gửi -> mô phỏng kênh -> nếu tới nơi thì cập nhật tracker
    thật. Kết quả là một quỹ đạo track riêng cho từng chính sách, để Nhóm 9
    đo AMOTA/MOTA/RMSE.

⚠️ **Mỗi chính sách phải có tracker RIÊNG.** Không được dùng chung một
tracker rồi ghi lại quyết định của từng chính sách: quyết định khác nhau làm
trạng thái track phân kỳ ngay từ frame đầu tiên có tin được giao, và từ đó
trở đi hai chính sách nhìn thấy hai thế giới khác nhau. Đây chính là lý do
bản thảo mục 5.5 dùng **paired bootstrap trên sequence** chứ không so sánh
từng frame.

⚠️ **Bản thảo mục 4.4 yêu cầu GHÉP NỐI LẠI ở thời điểm giao tin:**
    *"When D_{t,j} = 1, the receiver decodes the object state,
    **reassociates it geometrically**, and applies a Kalman update."*

    Nghĩa là **không** được dùng lại kết quả ghép nối đã tính lúc dựng đặc
    trưng. Hai thời điểm khác nhau và trạng thái tracker đã đổi giữa chúng —
    các candidate khác trong cùng frame có thể đã được giao trước đó. Module
    này ghép lại đúng như bản thảo yêu cầu (`uav_association` gọi lần thứ
    hai), và `tracking/uav_association.py` đã ghi cảnh báo này từ WI-2.4.

Điều gì bên nhận thực sự biết khi giải mã (bản thảo Bảng 3):
    Gói tin chở `[x, y, z]`, kích thước, yaw, `[vx, vy]`, confidence và
    `[sigma_p, sigma_v]`. Bên nhận **không** biết trạng thái nội bộ của bên
    gửi. Vì vậy `R` dùng cho cập nhật thật phải dựng từ **độ bất định đã giải
    mã**, không phải từ giá trị nội bộ của bên gửi — xem tham số
    `nguon_sigma_vel` và ghi chú quyết định ở WI-8.3 trong work_breakdown.md.

Phụ thuộc module nội bộ:
    main_code.{core, data, tracking, features, channel, model, policy}.

Không được phụ thuộc ngược:
    KHÔNG import main_code.labels — replay online tuyệt đối không dùng
    ground truth (ràng buộc G0). Ground truth chỉ vào ở Nhóm 9, khi ĐO kết
    quả của module này.

Ràng buộc dữ liệu:
    Đọc detector cache và YAML pose; ghi quỹ đạo ra `work/policy_tracks.parquet`.

Tác dụng phụ:
    Đọc đĩa; ghi Parquet.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from main_code.channel.channel_scenario import ChannelScenario, kich_ban_mac_dinh
from main_code.core.constants import PACKET_TOTAL_BITS
from main_code.core.paths import WORK_DIR, split_dir_for_role
from main_code.data.agent_state import AgentStateReader
from main_code.data.data_loader import DetectionCache
from main_code.features.feature_builder import build_features
from main_code.model.utility_model import UtilityModel
from main_code.policy.packet_channel import bien_ngau_nhien_dong_bo, goi_tin_toi_noi
from main_code.policy.policies import POLICY_NAMES, BoiCanhQuyetDinh, get_policy
from main_code.tracking.association import ghep_hungarian
from main_code.tracking.kalman_update import cap_nhat_kalman
from main_code.tracking.lifecycle import BoCapPhatIdTrack, loai_track_qua_han
from main_code.tracking.measurement import (
    GeometricVelocityTracker,
    Measurement,
    do_bat_dinh_sender,
)
from main_code.tracking.receiver_tracker import Track, du_doan_tat_ca, khoi_tao_track
from main_code.tracking.uav_association import ghep_uav_candidate

logger = logging.getLogger(__name__)

TRACKS_FILENAME = "policy_tracks.parquet"
COMMS_FILENAME = "policy_comms.parquet"

NGUON_SIGMA_VEL = ("ban_thao", "bo_loc")
"""Hai cách dựng `sigma_v` cho gói tin đã giải mã — xem `giai_ma_goi_tin`."""


@dataclass(frozen=True)
class ThongKeTruyenTin:
    """Thống kê truyền tin của MỘT chính sách trên MỘT sequence.

    Ràng buộc:
        Bất biến. `so_gui >= so_toi_noi` luôn đúng (không thể tới nơi mà
        không gửi).
    """

    sequence_id: str
    policy: str
    so_candidate: int
    so_gui: int
    so_toi_noi: int
    so_frame: int

    @property
    def ty_le_gui(self) -> float:
        """Tỉ lệ candidate được chọn gửi — cột `Send%` của bản thảo Bảng 6."""
        return self.so_gui / self.so_candidate if self.so_candidate else 0.0

    @property
    def tong_bit(self) -> int:
        """Tổng số bit đã phát (mỗi gói 208 bit, codec fixed-length Bảng 3)."""
        return self.so_gui * PACKET_TOTAL_BITS

    @property
    def ty_le_toi_noi(self) -> float:
        """Tỉ lệ gói tới nơi trên số gói đã gửi — `on-time delivery rate`."""
        return self.so_toi_noi / self.so_gui if self.so_gui else 0.0


def giai_ma_goi_tin(goc: Measurement, nguon_sigma_vel: str = "ban_thao") -> Measurement:
    """Dựng quan sát mà **bên nhận** có được sau khi giải mã gói tin.

    Bên nhận chỉ biết những trường trong Bảng 3, nên `R` phải dựng lại từ
    `sigma_p`/`sigma_v` **đã truyền đi**, không phải từ trạng thái nội bộ của
    bên gửi.

    Tham số:
        goc: `Measurement` phía bên gửi (WI-2.2).
        nguon_sigma_vel: Cách lấy `sigma_v`, xem bảng dưới. Đây là **LỰA
            CHỌN KỸ THUẬT** — bản thảo không có cờ "vận tốc chưa biết" trong
            codec, nên 9,44% candidate chưa ước lượng được vận tốc buộc phải
            được diễn đạt bằng một trong hai cách:

            | Giá trị | `sigma_v` dùng | Ý nghĩa |
            |---|---|---|
            | `"ban_thao"` | `max{0,5; sigma_p}` | Trung thành công thức mục 3.2 và trường 8 bit của Bảng 3. Nhưng khi vận tốc chưa biết thì gói chở `v = 0` kèm sai số nhỏ — tức **tuyên bố sai**, bên nhận sẽ tin vật thể đứng yên |
            | `"bo_loc"` | `sigma_vel` nội bộ (15 m/s khi chưa biết) | Trung thực về mặt bộ lọc, nhưng lệch công thức khoá và vượt dải giá trị mà trường 8 bit định mô tả |

    Trả về:
        `Measurement` mới với `R` đã dựng lại. `z` giữ nguyên (gói tin chở
        đúng vị trí và vận tốc mà bên gửi có).

    Ngoại lệ:
        ValueError: nếu `nguon_sigma_vel` không hợp lệ.
    """
    if nguon_sigma_vel not in NGUON_SIGMA_VEL:
        raise ValueError(
            f"nguon_sigma_vel phải thuộc {NGUON_SIGMA_VEL}, nhận '{nguon_sigma_vel}'."
        )

    sigma_p, _ = do_bat_dinh_sender(goc.confidence)
    sigma_v = goc.sigma_vel_ban_thao if nguon_sigma_vel == "ban_thao" else goc.sigma_vel

    return Measurement(
        z=goc.z.copy(),
        R=np.diag([sigma_p**2, sigma_p**2, sigma_v**2, sigma_v**2]).astype(np.float64),
        velocity_known=goc.velocity_known,
        confidence=goc.confidence,
    )


def _ap_tin_da_giao(
    tracks: list[Track],
    do_luong: Measurement,
    bo_id: BoCapPhatIdTrack,
    conf_theo_track: dict[int, float] | None = None,
) -> list[Track]:
    """Áp cập nhật THẬT khi một gói tin tới nơi (bản thảo mục 4.4).

    Ba bước đúng thứ tự bản thảo: giải mã (đã làm ở bên gọi) -> **ghép nối
    lại theo hình học** -> cập nhật Kalman.

    Tham số:
        tracks: Trạng thái tracker **tại thời điểm giao tin** — có thể đã
            khác lúc dựng đặc trưng, vì candidate khác trong cùng frame có
            thể đã được giao trước.
        do_luong: Quan sát đã giải mã.
        bo_id: Bộ cấp phát ID, dùng khi phải sinh track mới.

    Trả về:
        Danh sách track mới. Nếu không có track nào trong gate 5 m thì
        **sinh track mới** — đúng bản thảo mục 3.2 (*"Unmatched observations
        spawn tracks"*), và nhất quán với nhánh cập nhật giả định ở WI-4.3.
    """
    ket_qua = ghep_uav_candidate(tracks, do_luong.z[:2])

    if not ket_qua.co_track_hop_le:
        track_id = bo_id.cap_phat()
        if conf_theo_track is not None:
            conf_theo_track[track_id] = do_luong.confidence
        return [
            *tracks,
            khoi_tao_track(
                track_id=track_id,
                position=do_luong.z[:2],
                velocity=do_luong.z[2:] if do_luong.velocity_known else None,
                measurement_covariance=do_luong.R,
                tu_external=True,
            ),
        ]

    moi = list(tracks)
    i = ket_qua.chi_so_track
    assert i is not None  # bảo đảm bởi co_track_hop_le
    moi[i] = cap_nhat_kalman(tracks[i], do_luong, tu_external=True)
    if conf_theo_track is not None:
        conf_theo_track[tracks[i].track_id] = do_luong.confidence
    return moi


def chay_mot_policy(
    sequence_id: str,
    role: str,
    policy: str,
    cache: DetectionCache,
    doc_trang_thai: AgentStateReader,
    scenario: ChannelScenario,
    model: UtilityModel | None = None,
    nguon_sigma_vel: str = "ban_thao",
) -> tuple[list[dict], ThongKeTruyenTin]:
    """Chạy trọn một sequence với MỘT chính sách.

    Tham số:
        sequence_id: Tên sequence.
        role: Vai trò split (chỉ dùng để tra đường dẫn).
        policy: Tên chính sách trong `POLICY_NAMES`.
        cache: Nguồn detection.
        doc_trang_thai: Bộ đọc pose/ego_speed.
        scenario: Kịch bản kênh.
        model: Artefact WI-7.4, bắt buộc khi `policy == "learned"`.
        nguon_sigma_vel: Xem `giai_ma_goi_tin`.

    Trả về:
        Cặp `(ban_ghi_quy_dao, thong_ke)`. Mỗi bản ghi là trạng thái một
        track ở một frame, ghi **sau khi** đã xử lý xong mọi candidate của
        frame đó — đúng bản thảo Bảng 4 bước 7 (*"Evaluate the receiver
        snapshot after all candidates in the frame"*).
    """
    quyet_dinh_fn = get_policy(policy, model)
    thu_muc = split_dir_for_role(role) / sequence_id

    bo_id = BoCapPhatIdTrack()
    van_toc_xe = GeometricVelocityTracker()
    van_toc_uav = GeometricVelocityTracker()
    tracks: list[Track] = []

    # track_id -> điểm tin cậy của quan sát GẦN NHẤT đã cập nhật track đó.
    # Cần cho AMOTA: quét ngưỡng recall đòi hỏi một điểm xếp hạng cho từng
    # track, và AB3DMOT dùng đúng điểm tin cậy của detection đã ghép. Track
    # chỉ được dự đoán (không có quan sát nào ở frame này) giữ nguyên điểm
    # cũ — nó vẫn là bằng chứng gần nhất ta có về track đó.
    conf_theo_track: dict[int, float] = {}

    ban_ghi: list[dict] = []
    so_candidate = so_gui = so_toi_noi = so_frame = 0

    for frame in cache.iter_frames(sequence_id, role):
        so_frame += 1
        tracks = du_doan_tat_ca(tracks)

        # --- Bước 1: cập nhật bằng quan sát của xe ---
        vi_tri_xe = frame.vehicle[["x", "y"]].to_numpy(dtype=np.float64).reshape(-1, 2)
        do_luong_xe = van_toc_xe.do_luong_cho_frame(
            vi_tri_xe,
            frame.vehicle["confidence"].to_numpy(dtype=np.float64),
            frame.frame_id,
        )
        ghep = ghep_hungarian(tracks, vi_tri_xe)
        moi = list(tracks)
        for i_track, i_qs in ghep.cap_ghep:
            d = do_luong_xe[i_qs]
            moi[i_track] = cap_nhat_kalman(tracks[i_track], d, tu_external=False)
            conf_theo_track[tracks[i_track].track_id] = d.confidence
        for i_qs in ghep.quan_sat_khong_ghep:
            d = do_luong_xe[i_qs]
            track_id_moi = bo_id.cap_phat()
            moi.append(
                khoi_tao_track(
                    track_id=track_id_moi,
                    position=d.z[:2],
                    velocity=d.z[2:] if d.velocity_known else None,
                    measurement_covariance=d.R,
                )
            )
            conf_theo_track[track_id_moi] = d.confidence
        tracks, _ = loai_track_qua_han(moi)

        # --- Bước 2-6: từng UAV candidate ---
        vi_tri_uav = frame.uav[["x", "y"]].to_numpy(dtype=np.float64).reshape(-1, 2)
        do_luong_uav = van_toc_uav.do_luong_cho_frame(
            vi_tri_uav,
            frame.uav["confidence"].to_numpy(dtype=np.float64),
            frame.frame_id,
        )

        if len(do_luong_uav):
            trang_thai = doc_trang_thai.lay(thu_muc, frame.frame_id)

        for j, do_luong in enumerate(do_luong_uav):
            so_candidate += 1
            candidate_id = f"{frame.frame_id}_{j}"

            # Đặc trưng tính trên trạng thái tracker HIỆN TẠI — đã gồm mọi
            # tin được giao trước đó trong cùng frame.
            ket_qua_ghep = ghep_uav_candidate(tracks, do_luong.z[:2])
            track = (
                tracks[ket_qua_ghep.chi_so_track]
                if ket_qua_ghep.co_track_hop_le
                else None
            )
            dac_trung = build_features(
                track=track,
                measurement=do_luong,
                khoang_cach_track_gan_nhat=ket_qua_ghep.khoang_cach,
                scenario=scenario,
                ego_speed_kmh=trang_thai.ego_speed_kmh,
                receiver_pose=trang_thai.receiver_pose,
                sender_pose=trang_thai.sender_pose,
            )

            gui = quyet_dinh_fn(
                BoiCanhQuyetDinh(
                    sequence_id=sequence_id,
                    frame_id=frame.frame_id,
                    candidate_id=candidate_id,
                    features=dac_trung,
                )
            )
            if not gui:
                continue
            so_gui += 1

            u = bien_ngau_nhien_dong_bo(
                sequence_id, frame.frame_id, candidate_id, khoa="channel"
            )
            if not goi_tin_toi_noi(gui, scenario, u):
                continue
            so_toi_noi += 1

            tracks = _ap_tin_da_giao(
                tracks,
                giai_ma_goi_tin(do_luong, nguon_sigma_vel),
                bo_id,
                conf_theo_track,
            )

        # --- Bước 7: chụp ảnh tracker SAU khi xử lý hết candidate ---
        for t in tracks:
            ban_ghi.append(
                {
                    "sequence_id": sequence_id,
                    "role": role,
                    "policy": policy,
                    "frame_id": frame.frame_id,
                    "track_id": t.track_id,
                    "x": float(t.mean[0]),
                    "y": float(t.mean[1]),
                    "vx": float(t.mean[2]),
                    "vy": float(t.mean[3]),
                    "cov_trace": float(np.trace(t.covariance)),
                    "confidence": float(conf_theo_track.get(t.track_id, 0.0)),
                    "age": t.age,
                    "frames_since_external_update": t.frames_since_external_update,
                }
            )

    return ban_ghi, ThongKeTruyenTin(
        sequence_id=sequence_id,
        policy=policy,
        so_candidate=so_candidate,
        so_gui=so_gui,
        so_toi_noi=so_toi_noi,
        so_frame=so_frame,
    )


def chay_toan_bo(
    roles: tuple[str, ...] = ("val_eval",),
    policies: tuple[str, ...] = POLICY_NAMES,
    scenario: ChannelScenario | None = None,
    model: UtilityModel | None = None,
    nguon_sigma_vel: str = "ban_thao",
    ghi_dia: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay toàn bộ chính sách trên các sequence được chọn (WI-8.3).

    Mặc định chỉ chạy `val_eval` — đó là tập đánh giá cuối theo quyết định ở
    `feature_plan.md` mục 2.2, và là tập duy nhất chưa hề tham gia fit hay
    hiệu chỉnh ngưỡng.

    Tham số:
        roles: Các vai trò split cần chạy.
        policies: Danh sách chính sách.
        scenario: Kịch bản kênh. None = mặc định bản thảo mục 5.4.
        model: Artefact WI-7.4. None thì tự nạp nếu có chính sách `learned`.
        nguon_sigma_vel: Xem `giai_ma_goi_tin`.
        ghi_dia: False thì chỉ trả về, không ghi file (dùng khi quét thử
            nhiều cấu hình).

    Trả về:
        Cặp `(quy_dao, thong_ke_truyen_tin)`.
    """
    scenario = scenario if scenario is not None else kich_ban_mac_dinh()
    if model is None and "learned" in policies:
        from main_code.model.utility_model import load_model

        model = load_model()

    cache = DetectionCache()
    doc_trang_thai = AgentStateReader()

    quy_dao: list[dict] = []
    thong_ke: list[dict] = []

    danh_sach = [
        (sid, role) for sid, role in cache.danh_sach_sequence() if role in roles
    ]
    for thu_tu, (sequence_id, role) in enumerate(danh_sach, start=1):
        for policy in policies:
            ban_ghi, tk = chay_mot_policy(
                sequence_id=sequence_id,
                role=role,
                policy=policy,
                cache=cache,
                doc_trang_thai=doc_trang_thai,
                scenario=scenario,
                model=model,
                nguon_sigma_vel=nguon_sigma_vel,
            )
            quy_dao.extend(ban_ghi)
            thong_ke.append(
                {
                    "sequence_id": tk.sequence_id,
                    "policy": tk.policy,
                    "so_candidate": tk.so_candidate,
                    "so_gui": tk.so_gui,
                    "so_toi_noi": tk.so_toi_noi,
                    "so_frame": tk.so_frame,
                    "ty_le_gui": tk.ty_le_gui,
                    "ty_le_toi_noi": tk.ty_le_toi_noi,
                    "tong_bit": tk.tong_bit,
                }
            )
        logger.info("[%d/%d] %s", thu_tu, len(danh_sach), sequence_id)

    bang_quy_dao = pd.DataFrame(quy_dao)
    bang_thong_ke = pd.DataFrame(thong_ke)

    if ghi_dia:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        bang_quy_dao.to_parquet(WORK_DIR / TRACKS_FILENAME, index=False)
        bang_thong_ke.to_parquet(WORK_DIR / COMMS_FILENAME, index=False)
        logger.info(
            "Đã ghi %d bản ghi quỹ đạo và %d dòng thống kê.",
            len(bang_quy_dao),
            len(bang_thong_ke),
        )

    return bang_quy_dao, bang_thong_ke


def load_policy_tracks(path: Path | None = None) -> pd.DataFrame:
    """Đọc lại quỹ đạo đã replay.

    Tham số:
        path: Đường dẫn Parquet. None = `work/policy_tracks.parquet`.

    Trả về:
        Bảng quỹ đạo.

    Ngoại lệ:
        FileNotFoundError: nếu chưa chạy replay.
    """
    duong_dan = path if path is not None else WORK_DIR / TRACKS_FILENAME
    if not duong_dan.is_file():
        raise FileNotFoundError(
            f"Chưa có quỹ đạo tại {duong_dan}. "
            "Chạy `python -m main_code.policy.replay` (WI-8.3) trước."
        )
    return pd.read_parquet(duong_dan)


def main() -> None:
    """Điểm vào dòng lệnh cho WI-8.3."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    _, thong_ke = chay_toan_bo()
    gop = thong_ke.groupby("policy", sort=False).agg(
        candidate=("so_candidate", "sum"),
        gui=("so_gui", "sum"),
        toi_noi=("so_toi_noi", "sum"),
        bit=("tong_bit", "sum"),
    )
    gop["send_pct"] = 100 * gop["gui"] / gop["candidate"]
    print("\n" + gop.to_string())


if __name__ == "__main__":
    main()
