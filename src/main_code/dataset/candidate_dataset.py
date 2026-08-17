"""candidate_dataset.py — Vòng lặp chính dựng bảng candidate huấn luyện RF.

Thuộc: Nhóm 6, WI-6.1 (work_breakdown.md).
Định nghĩa gốc: feature_plan.md mục 7 (quy trình tạo một hàng dữ liệu) và
bản thảo Bảng 4 (thứ tự các bước trong một frame).

Vai trò:
    Gộp toàn bộ Nhóm 1-5 thành **một** vòng lặp, sinh ra bảng mà Random
    Forest sẽ học. Đây là subpackage duy nhất được phép import cả
    `main_code.features` lẫn `main_code.labels`, và vì thế cũng là nơi duy
    nhất phải tự canh giữ ranh giới G0 giữa hai bên.

Thứ tự bắt buộc trong một frame (bản thảo Bảng 4, feature_plan.md mục 7):

    1. Dự đoán toàn bộ track hiện có.
    2. Ghép Hungarian + cập nhật bằng quan sát của **xe**.
    3. Sinh track mới từ quan sát xe không ghép được; xoá track quá hạn.
    4. Với **mỗi** UAV candidate: ghép tới track gần nhất trong gate 5 m,
       dựng 16 đặc trưng, rồi (chỉ khi split hợp lệ) tính nhãn utility.
    5. Sang frame tiếp theo với tracker **thật**, không phải bản sao.

    Thứ tự 1-2-3 trước 4 là bắt buộc: bản thảo Bảng 4 xếp *"Predict receiver
    tracks and update them with vehicle observations"* là bước 1, còn ghép
    UAV là bước 2. Làm ngược lại sẽ khiến đặc trưng mô tả một niềm tin đã
    lỗi thời một frame.

Ba bất biến mà module này chịu trách nhiệm — không nơi nào khác cưỡng chế được:

    **(1) Cùng một `Measurement` cho cả đặc trưng lẫn nhãn.** Nếu đặc trưng
    dùng một `Measurement` còn nhãn dựng lại một cái khác, hai thứ sẽ nói về
    hai vật thể hơi khác nhau và mô hình học một ánh xạ không tồn tại. Ở đây
    bảo đảm bằng cấu trúc: dựng đúng một lần rồi truyền **cùng đối tượng**
    cho cả hai nhánh.

    **(2) Nhãn không bao giờ sửa tracker thật.** `Track` bất biến và
    `cap_nhat_kalman` là hàm thuần (WI-2.6), nên tính chất này có sẵn — vòng
    lặp không cần `deepcopy` và vì thế không thể quên.

    **(3) Nhãn chỉ được tính khi split hợp lệ.** Kiểm bằng
    `run_signature.kiem_tra_split_hop_le_de_tinh_nhan` trước mỗi sequence.
    Với `val_eval`, bốn trường nhãn để **None** — không phải 0,0, vì 0,0 là
    một giá trị utility hợp lệ thật (candidate không khớp GT).

Hai bộ ước lượng vận tốc RIÊNG BIỆT:
    Xe và UAV là hai luồng phát hiện độc lập, mỗi bên tự bám vệt hình học
    của mình. Dùng chung một `GeometricVelocityTracker` sẽ khiến hộp của xe
    ghép nhầm với hộp của UAV ở frame trước và sinh ra vận tốc vô nghĩa.

Phụ thuộc module nội bộ:
    main_code.{core, data, tracking, features, labels, channel, dataset}.

Ràng buộc dữ liệu:
    Đọc detector cache (WI-1.1), ground truth (WI-1.3), YAML pose (WI-1.4).
    Ghi bảng candidate ra `work/candidate_dataset.parquet`.

Tác dụng phụ:
    Đọc đĩa và ghi một file Parquet.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from main_code.channel.channel_scenario import ChannelScenario, kich_ban_mac_dinh
from main_code.core.paths import WORK_DIR, split_dir_for_role
from main_code.core.schema import FEATURE_COLUMNS, CandidateRow
from main_code.data.agent_state import AgentStateReader
from main_code.data.data_loader import DetectionCache
from main_code.data.gt_extractor import load_ground_truth
from main_code.dataset.run_signature import (
    khoa_protocol,
    kiem_tra_split_hop_le_de_tinh_nhan,
)
from main_code.features.feature_builder import build_features
from main_code.labels.utility_label import tinh_utility
from main_code.tracking.association import ghep_hungarian
from main_code.tracking.kalman_update import cap_nhat_kalman
from main_code.tracking.lifecycle import BoCapPhatIdTrack, loai_track_qua_han
from main_code.tracking.measurement import GeometricVelocityTracker
from main_code.tracking.receiver_tracker import Track, du_doan_tat_ca, khoi_tao_track
from main_code.tracking.uav_association import ghep_nhieu_uav_candidate

logger = logging.getLogger(__name__)

DATASET_FILENAME = "candidate_dataset.parquet"

METADATA_COLUMNS: tuple[str, ...] = (
    "sequence_id",
    "frame_id",
    "candidate_id",
    "split",
)
LABEL_COLUMNS: tuple[str, ...] = (
    "loss_before",
    "loss_after",
    "utility",
    "beneficial",
)
DATASET_COLUMNS: tuple[str, ...] = METADATA_COLUMNS + FEATURE_COLUMNS + LABEL_COLUMNS


def _cap_nhat_bang_quan_sat_xe(
    tracks: list[Track],
    bang_xe: pd.DataFrame,
    bo_van_toc: GeometricVelocityTracker,
    bo_id: BoCapPhatIdTrack,
    frame_id: int,
) -> list[Track]:
    """Chạy bước 2-3 của một frame: ghép, cập nhật, sinh mới, xoá quá hạn.

    Tham số:
        tracks: Danh sách track **đã dự đoán** tới frame này.
        bang_xe: Các hộp phát hiện của agent 1 tại frame này. Có thể rỗng.
        bo_van_toc: Bộ ước lượng vận tốc **của riêng luồng xe**.
        bo_id: Bộ cấp phát ID track của sequence hiện tại.
        frame_id: Số thứ tự frame.

    Trả về:
        Danh sách track mới sau khi đã cập nhật và dọn dẹp.
    """
    vi_tri = bang_xe[["x", "y"]].to_numpy(dtype=np.float64).reshape(-1, 2)
    do_luongs = bo_van_toc.do_luong_cho_frame(
        vi_tri, bang_xe["confidence"].to_numpy(dtype=np.float64), frame_id
    )

    ket_qua = ghep_hungarian(tracks, vi_tri)
    moi = list(tracks)
    for i_track, i_quan_sat in ket_qua.cap_ghep:
        moi[i_track] = cap_nhat_kalman(
            tracks[i_track], do_luongs[i_quan_sat], tu_external=False
        )

    for i_quan_sat in ket_qua.quan_sat_khong_ghep:
        do = do_luongs[i_quan_sat]
        moi.append(
            khoi_tao_track(
                track_id=bo_id.cap_phat(),
                position=do.z[:2],
                velocity=do.z[2:] if do.velocity_known else None,
                measurement_covariance=do.R,
            )
        )

    giu_lai, _ = loai_track_qua_han(moi)
    return giu_lai


def duyet_mot_sequence(
    sequence_id: str,
    role: str,
    cache: DetectionCache,
    gt_theo_frame: dict[int, np.ndarray],
    doc_trang_thai: AgentStateReader,
    scenario: ChannelScenario,
    tinh_nhan_de_DANH_GIA: bool = False,
) -> Iterator[CandidateRow]:
    """Sinh từng hàng candidate của MỘT sequence, theo đúng thứ tự thời gian.

    Tham số:
        sequence_id: Tên sequence.
        role: Vai trò split — quyết định có tính nhãn hay không.
        cache: Nguồn detection (WI-1.2).
        gt_theo_frame: Ánh xạ `frame_id -> (n_gt, 2)` vị trí ground truth.
            Rỗng khi split không được phép tính nhãn.
        doc_trang_thai: Bộ đọc `ego_speed`/`lidar_pose` (WI-1.4).
        scenario: Kịch bản kênh áp cho toàn bộ sequence.
        tinh_nhan_de_DANH_GIA: Ép tính nhãn utility kể cả với vai trò không
            thuộc `UTILITY_TRAINING_SPLITS`.

            ⚠️ **CHỈ dùng để ĐO, tuyệt đối không để FIT.** Bản thảo mục 6.3
            đặt RQ1 là *"whether the counterfactual utility is predictable on
            **held-out validation sequences**"* — muốn trả lời thì buộc phải
            có nhãn trên tập held-out. Tính nhãn ngoại tuyến ở đó không vi
            phạm G0, vì G0 cấm ground truth đi vào **đặc trưng online, ghép
            nối online và payload**, chứ không cấm dùng nó để chấm điểm.

            Bên gọi phải ghi kết quả ra **file riêng**, không trộn vào
            `candidate_dataset.parquet` — nhờ vậy `g0_audit` vẫn kiểm được
            rằng bảng huấn luyện không có nhãn ở vai trò đánh giá.

    Trả về:
        Bộ lặp `CandidateRow`, mỗi UAV candidate một hàng.
    """
    thu_muc = split_dir_for_role(role) / sequence_id
    duoc_tinh_nhan = tinh_nhan_de_DANH_GIA or kiem_tra_split_hop_le_de_tinh_nhan(
        role
    )

    bo_id = BoCapPhatIdTrack()
    van_toc_xe = GeometricVelocityTracker()
    van_toc_uav = GeometricVelocityTracker()
    tracks: list[Track] = []

    for frame in cache.iter_frames(sequence_id, role):
        # Bước 1-3: đưa niềm tin của bên nhận tới frame hiện tại.
        tracks = du_doan_tat_ca(tracks)
        tracks = _cap_nhat_bang_quan_sat_xe(
            tracks, frame.vehicle, van_toc_xe, bo_id, frame.frame_id
        )

        # Bước 4: mỗi UAV candidate là một quyết định truyền tin độc lập.
        vi_tri_uav = frame.uav[["x", "y"]].to_numpy(dtype=np.float64).reshape(-1, 2)
        do_luongs = van_toc_uav.do_luong_cho_frame(
            vi_tri_uav,
            frame.uav["confidence"].to_numpy(dtype=np.float64),
            frame.frame_id,
        )
        if len(do_luongs) == 0:
            continue

        trang_thai = doc_trang_thai.lay(thu_muc, frame.frame_id)
        gt_frame = gt_theo_frame.get(frame.frame_id, np.zeros((0, 2)))

        for j, ket_qua_ghep in enumerate(ghep_nhieu_uav_candidate(tracks, vi_tri_uav)):
            track = (
                tracks[ket_qua_ghep.chi_so_track]
                if ket_qua_ghep.co_track_hop_le
                else None
            )
            do_luong = do_luongs[j]  # BẤT BIẾN (1): dùng chung cho feature và nhãn.

            dac_trung = build_features(
                track=track,
                measurement=do_luong,
                khoang_cach_track_gan_nhat=ket_qua_ghep.khoang_cach,
                scenario=scenario,
                ego_speed_kmh=trang_thai.ego_speed_kmh,
                receiver_pose=trang_thai.receiver_pose,
                sender_pose=trang_thai.sender_pose,
            )

            if duoc_tinh_nhan:
                nhan = tinh_utility(track, do_luong, gt_frame)
                loss_before, loss_after = nhan.loss_before, nhan.loss_after
                utility, beneficial = nhan.utility, bool(nhan.beneficial)
            else:
                # BẤT BIẾN (3): None, KHÔNG phải 0.0.
                loss_before = loss_after = utility = None
                beneficial = None

            yield CandidateRow(
                sequence_id=sequence_id,
                frame_id=frame.frame_id,
                candidate_id=f"{frame.frame_id}_{j}",
                split=role,  # type: ignore[arg-type]
                features=dac_trung,
                loss_before=loss_before,
                loss_after=loss_after,
                utility=utility,
                beneficial=beneficial,
            )


def _hang_thanh_dict(hang: CandidateRow) -> dict:
    """Trải phẳng một `CandidateRow` thành dict đúng thứ tự `DATASET_COLUMNS`."""
    ban_ghi: dict[str, object] = {
        "sequence_id": hang.sequence_id,
        "frame_id": hang.frame_id,
        "candidate_id": hang.candidate_id,
        "split": hang.split,
    }
    for ten in FEATURE_COLUMNS:
        ban_ghi[ten] = getattr(hang.features, ten)
    ban_ghi["loss_before"] = hang.loss_before
    ban_ghi["loss_after"] = hang.loss_after
    ban_ghi["utility"] = hang.utility
    ban_ghi["beneficial"] = hang.beneficial
    return ban_ghi


def build_candidate_dataset(
    roles: tuple[str, ...] | None = None,
    scenario: ChannelScenario | None = None,
    output_path: Path | None = None,
    bo_qua_khoa_protocol: bool = False,
) -> pd.DataFrame:
    """Dựng toàn bộ bảng candidate (WI-6.1).

    Tham số:
        roles: Các vai trò split cần duyệt. None = tất cả vai trò có trong
            manifest. Nhãn chỉ được tính cho `utility_train` và
            `utility_calibration`; các vai trò khác vẫn sinh đủ 16 đặc trưng
            nhưng để trống 4 cột nhãn.
        scenario: Kịch bản kênh. None thì dùng kịch bản mặc định của bản
            thảo mục 5.4 (SNR 10 dB, p_loss 0, trễ 20 ms).
        output_path: Nơi ghi Parquet. None = `work/candidate_dataset.parquet`.
        bo_qua_khoa_protocol: True thì bỏ qua WI-6.0. **Chỉ dùng trong
            test** — chạy thật mà bỏ qua thì mất luôn lớp chặn rò rỉ split.

    Trả về:
        Bảng candidate đầy đủ.

    Tác dụng phụ:
        Đọc đĩa; ghi `run_signature.json` và file Parquet đầu ra.
    """
    if not bo_qua_khoa_protocol:
        chu_ky, resume_duoc = khoa_protocol()
        logger.info(
            "Chữ ký lần chạy: %s (manifest %s). Bảng cũ dùng lại được: %s",
            chu_ky.digest,
            chu_ky.manifest_digest,
            resume_duoc,
        )

    scenario = scenario if scenario is not None else kich_ban_mac_dinh()
    cache = DetectionCache()
    doc_trang_thai = AgentStateReader()
    gt_tat_ca = load_ground_truth()

    cac_hang: list[dict] = []
    danh_sach = cache.danh_sach_sequence()
    for thu_tu, (sequence_id, role) in enumerate(danh_sach, start=1):
        if roles is not None and role not in roles:
            continue

        if kiem_tra_split_hop_le_de_tinh_nhan(role):
            gt_seq = gt_tat_ca[gt_tat_ca["sequence_id"] == sequence_id]
            gt_theo_frame = {
                int(frame_id): sub[["x", "y"]].to_numpy(dtype=np.float64)
                for frame_id, sub in gt_seq.groupby("frame_id")
            }
        else:
            # Không được phép tính nhãn thì cũng KHÔNG nạp ground truth —
            # không có dữ liệu thì không có đường rò rỉ (ràng buộc G0).
            gt_theo_frame = {}

        so_hang_truoc = len(cac_hang)
        for hang in duyet_mot_sequence(
            sequence_id, role, cache, gt_theo_frame, doc_trang_thai, scenario
        ):
            cac_hang.append(_hang_thanh_dict(hang))

        logger.info(
            "[%d/%d] %s (%s): %d candidate",
            thu_tu,
            len(danh_sach),
            sequence_id,
            role,
            len(cac_hang) - so_hang_truoc,
        )

    bang = pd.DataFrame(cac_hang, columns=list(DATASET_COLUMNS))

    # Cột `beneficial` trộn bool (vai trò huấn luyện) với None (val_eval) nên
    # pandas suy ra dtype `object`. Ép về kiểu bool CÓ HỖ TRỢ THIẾU
    # (`boolean`) để "chưa tính" là `pd.NA` tường minh chứ không phải một đối
    # tượng Python mơ hồ — dtype `object` chạy chậm và hành vi của nó với giá
    # trị thiếu thay đổi theo phiên bản pandas. Ba cột nhãn còn lại là float
    # nên đã có `NaN` làm dấu thiếu tự nhiên.
    bang["beneficial"] = bang["beneficial"].astype("boolean")

    duong_dan = output_path if output_path is not None else WORK_DIR / DATASET_FILENAME
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    tam = duong_dan.with_suffix(duong_dan.suffix + ".tmp")
    bang.to_parquet(tam, index=False)
    tam.replace(duong_dan)
    logger.info("Đã ghi %d hàng vào %s", len(bang), duong_dan)

    return bang


def load_candidate_dataset(path: Path | None = None) -> pd.DataFrame:
    """Đọc lại bảng candidate đã dựng.

    Tham số:
        path: Đường dẫn Parquet. None = `work/candidate_dataset.parquet`.

    Trả về:
        Bảng candidate.

    Ngoại lệ:
        FileNotFoundError: nếu chưa chạy `build_candidate_dataset()`.
    """
    duong_dan = path if path is not None else WORK_DIR / DATASET_FILENAME
    if not duong_dan.is_file():
        raise FileNotFoundError(
            f"Chưa có bảng candidate tại {duong_dan}. "
            "Chạy `python -m main_code.dataset.candidate_dataset` (WI-6.1) trước."
        )
    return pd.read_parquet(duong_dan)


def main() -> None:
    """Điểm vào dòng lệnh cho WI-6.1."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    bang = build_candidate_dataset()
    print(f"Đã dựng bảng candidate: {len(bang)} hàng, {len(bang.columns)} cột.")


if __name__ == "__main__":
    main()
