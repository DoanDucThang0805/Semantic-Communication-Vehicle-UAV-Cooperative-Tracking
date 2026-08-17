"""detector_export.py — Chạy detector một lần trên mọi frame, lưu cache.

Thuộc: Nhóm 1, WI-1.1 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 3.1 và 7.3 — "Detector inference dominates the
resource cost. Caching detections once makes policy and channel comparisons
causal: changing a trigger changes only which precomputed objects are
transmitted, not the detector output."

Vai trò:
    Việc tốn tài nguyên nhất của toàn dự án, và cố ý chỉ chạy **đúng một
    lần**. Với mỗi frame của mỗi sequence trong manifest (WI-1.0), chạy
    detector riêng cho từng agent theo chuỗi của WI-1.1b (chuyển sang hệ
    agent 1 -> voxel hoá -> model -> hậu xử lý singleton, **trước** khi hợp
    nhất box giữa 2 agent), rồi ghi kết quả ra cache.

    Mọi thí nghiệm phía sau (chính sách truyền tin, kịch bản kênh, huấn
    luyện RF) đều replay trên cache này — nhờ vậy thay đổi chính sách không
    thể làm đổi đầu ra detector, đúng yêu cầu nhân quả của bản thảo mục 7.3.

Phụ thuộc module nội bộ:
    main_code.core.paths, main_code.core.schema (tên split),
    main_code.data.checkpoint_loader, main_code.data.frame_preprocessor,
    main_code.data.sequence_manifest.

Không được phụ thuộc ngược:
    Các subpackage khác chỉ được ĐỌC cache qua `data/data_loader.py`
    (WI-1.2), không gọi module này.

Ràng buộc dữ liệu:
    Chỉ chạy trên sequence có mặt trong `sequence_manifest.csv` và hợp lệ.
    Chỉ đọc LiDAR Ouster. Có đọc YAML nhưng **chỉ lấy `lidar_pose`** (thông
    tin hình học của cảm biến, không phải nhãn) — không đụng tới `vehicles`,
    nên không có nguy cơ rò rỉ ground truth vào cache detector.

Tác dụng phụ:
    GHI file cache ra đĩa (ghi nguyên tử: ra file tạm rồi mới đổi tên).
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from main_code.core.paths import (
    RECEIVER_AGENT_ID,
    SENDER_AGENT_ID,
    WORK_DIR,
    sequence_lidar_dir,
    sequence_yaml_dir,
    split_dir_for_role,
)
from main_code.data.checkpoint_loader import load_pretrained_detector
from main_code.data.frame_preprocessor import FramePreprocessor
from main_code.data.sequence_manifest import (
    liet_ke_frame_dung_duoc,
    load_sequence_manifest,
)

logger = logging.getLogger(__name__)

_YamlLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

CACHE_DIRNAME = "detector_cache"
SUMMARY_FILENAME = "_summary.csv"

DETECTION_COLUMNS = [
    "sequence_id",
    "role",
    "frame_id",
    "timestamp",
    "agent_id",
    "x",
    "y",
    "z",
    "length",
    "width",
    "height",
    "yaw",
    "confidence",
]


@dataclass(frozen=True)
class SequenceExportStats:
    """Thống kê một sequence sau khi export xong, dùng để chẩn đoán nhanh."""

    sequence_id: str
    role: str
    n_frames: int
    n_detections_agent1: int
    n_detections_agent2: int
    seconds: float

    @property
    def detections_per_frame(self) -> float:
        """Số hộp trung bình mỗi frame (cộng cả 2 agent) — chỉ số chẩn đoán.

        Giá trị bất thường (0 hoặc quá cao) là dấu hiệu sai hệ toạ độ hoặc
        sai tiền xử lý, cần dừng lại kiểm tra trước khi chạy tiếp.
        """
        tong = self.n_detections_agent1 + self.n_detections_agent2
        return tong / max(self.n_frames, 1)


def _doc_lidar_pose(sequence_dir: Path, agent_id: int, timestamp: str) -> list[float]:
    """Đọc `lidar_pose` của một agent tại một frame từ file YAML.

    Chỉ lấy đúng khoá `lidar_pose` (vị trí/hướng cảm biến). KHÔNG đọc khoá
    `vehicles` — đó là ground truth, thuộc phạm vi `gt_extractor.py`
    (WI-1.3), không được lẫn vào cache detector.

    Tham số:
        sequence_dir: Thư mục sequence.
        agent_id: 1 (xe) hoặc 2 (UAV).
        timestamp: Timestamp của frame.

    Trả về:
        Danh sách 6 số `[x, y, z, roll, yaw, pitch]` theo quy ước V2U4Real.

    Ngoại lệ:
        FileNotFoundError: nếu thiếu file YAML (biên hệ thống).
        KeyError: nếu YAML thiếu khoá `lidar_pose` — lẽ ra bước audit WI-1.0
            đã loại sequence như vậy, nên gặp ở đây là bất thường thật sự.
    """
    duong_dan = sequence_yaml_dir(sequence_dir, agent_id) / f"{timestamp}.yaml"
    if not duong_dan.is_file():
        raise FileNotFoundError(f"Thiếu file YAML: {duong_dan}")
    with duong_dan.open("r", encoding="utf-8") as luong:
        noi_dung = yaml.load(luong, Loader=_YamlLoader)
    return noi_dung["lidar_pose"]


def _hop_thanh_bang(
    boxes_corner: np.ndarray,
    scores: np.ndarray,
    sequence_id: str,
    role: str,
    frame_id: int,
    timestamp: str,
    agent_id: int,
) -> list[dict[str, Any]]:
    """Chuyển hộp dạng 8 góc thành các dòng bảng có tên cột rõ ràng.

    Dùng `box_utils.corner_to_center` của official (không tự viết lại hình
    học) với `order='hwl'` đúng như cấu hình checkpoint. Hàm đó trả về thứ
    tự cột `[x, y, z, h, w, l, yaw]`, nên ở đây ánh xạ **tường minh** sang
    tên cột để không nhầm giữa dài/rộng/cao.

    Tham số:
        boxes_corner: `(n_box, 8, 3)` các góc hộp, hệ toạ độ agent 1.
        scores: `(n_box,)` điểm tin cậy.
        sequence_id, role, frame_id, timestamp, agent_id: metadata của frame.

    Trả về:
        Danh sách dict, mỗi dict là một dòng theo `DETECTION_COLUMNS`. Rỗng
        nếu không có hộp nào.
    """
    if boxes_corner.shape[0] == 0:
        return []

    from opencood.utils import box_utils

    tam = box_utils.corner_to_center(boxes_corner, order="hwl")
    cac_dong = []
    for i in range(tam.shape[0]):
        x, y, z, height, width, length, yaw = (float(v) for v in tam[i])
        cac_dong.append(
            {
                "sequence_id": sequence_id,
                "role": role,
                "frame_id": frame_id,
                "timestamp": timestamp,
                "agent_id": agent_id,
                "x": x,
                "y": y,
                "z": z,
                "length": length,
                "width": width,
                "height": height,
                "yaw": yaw,
                "confidence": float(scores[i]),
            }
        )
    return cac_dong


def export_sequence(
    model: Any,
    preprocessor: FramePreprocessor,
    sequence_dir: Path,
    role: str,
    device: str = "cuda",
    max_frames: int | None = None,
) -> tuple[pd.DataFrame, SequenceExportStats]:
    """Chạy detector trên toàn bộ frame của một sequence, cả 2 agent.

    Tham số:
        model: Model PointPillar đã nạp trọng số (dùng chung cho cả 2 agent —
            shared weights, bản thảo mục 3.1).
        preprocessor: `FramePreprocessor` (WI-1.1b).
        sequence_dir: Thư mục sequence.
        role: Vai trò split của sequence ("utility_train"/"utility_calibration"
            /"val_eval") — ghi vào bảng để bước sau lọc mà không phải tra lại
            manifest.
        device: "cpu" hoặc "cuda".
        max_frames: Giới hạn số frame (dùng khi chạy thử). None = toàn bộ.

    Trả về:
        Cặp `(bảng detection, thống kê)`. Bảng có thể rỗng nếu detector
        không phát hiện được gì trên cả sequence — trường hợp đó là bất
        thường và sẽ lộ ra ở `detections_per_frame == 0`.

    Ngoại lệ:
        FileNotFoundError / KeyError: lan truyền từ bước đọc YAML nếu dữ
            liệu thiếu (lẽ ra WI-1.0 đã loại trước).
    """
    bat_dau = time.time()
    danh_sach_timestamp = liet_ke_frame_dung_duoc(sequence_dir)
    if max_frames is not None:
        danh_sach_timestamp = danh_sach_timestamp[:max_frames]

    cac_dong: list[dict[str, Any]] = []
    dem = {RECEIVER_AGENT_ID: 0, SENDER_AGENT_ID: 0}

    for frame_id, timestamp in enumerate(danh_sach_timestamp):
        # `lidar_pose` của agent 1 là gốc quy chiếu cho cả 2 nhánh.
        pose_ego = _doc_lidar_pose(sequence_dir, RECEIVER_AGENT_ID, timestamp)

        for agent_id in (RECEIVER_AGENT_ID, SENDER_AGENT_ID):
            pose_agent = (
                pose_ego
                if agent_id == RECEIVER_AGENT_ID
                else _doc_lidar_pose(sequence_dir, agent_id, timestamp)
            )
            ket_qua = preprocessor.xu_ly_mot_agent(
                model=model,
                pcd_path=sequence_lidar_dir(sequence_dir, agent_id)
                / f"{timestamp}.pcd",
                cav_lidar_pose=pose_agent,
                ego_lidar_pose=pose_ego,
                sequence_id=sequence_dir.name,
                timestamp=timestamp,
                agent_id=agent_id,
                device=device,
            )
            dem[agent_id] += len(ket_qua)
            cac_dong.extend(
                _hop_thanh_bang(
                    ket_qua.boxes_corner,
                    ket_qua.scores,
                    sequence_dir.name,
                    role,
                    frame_id,
                    timestamp,
                    agent_id,
                )
            )

    bang = pd.DataFrame(cac_dong, columns=DETECTION_COLUMNS)
    thong_ke = SequenceExportStats(
        sequence_id=sequence_dir.name,
        role=role,
        n_frames=len(danh_sach_timestamp),
        n_detections_agent1=dem[RECEIVER_AGENT_ID],
        n_detections_agent2=dem[SENDER_AGENT_ID],
        seconds=time.time() - bat_dau,
    )
    return bang, thong_ke


def _ghi_nguyen_tu(bang: pd.DataFrame, duong_dan: Path) -> None:
    """Ghi bảng ra Parquet theo kiểu nguyên tử (ghi tạm rồi đổi tên).

    Ngắt giữa chừng thì chỉ còn file `.tmp` dở dang, không bao giờ để lại
    file cache hỏng mà lần chạy sau lại tưởng là hoàn chỉnh.

    Tham số:
        bang: Bảng cần ghi.
        duong_dan: Đường dẫn đích (`.parquet`).

    Tác dụng phụ:
        Tạo thư mục cha nếu chưa có; ghi và đổi tên file.
    """
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    tam = duong_dan.with_suffix(duong_dan.suffix + ".tmp")
    bang.to_parquet(tam, index=False)
    tam.replace(duong_dan)


def export_all(
    output_dir: Path | None = None,
    device: str = "cuda",
    resume: bool = True,
    max_sequences: int | None = None,
    max_frames: int | None = None,
) -> pd.DataFrame:
    """Chạy detector trên mọi sequence hợp lệ trong manifest và ghi cache.

    Mỗi sequence ghi ra một file Parquet riêng. Cách chia này cho phép chạy
    tiếp (resume) ở mức sequence: mất điện giữa chừng chỉ mất công của
    sequence đang dở, các sequence đã xong không phải chạy lại.

    Tham số:
        output_dir: Thư mục cache. Mặc định `work/detector_cache`.
        device: "cpu" hoặc "cuda".
        resume: True thì bỏ qua sequence đã có file cache. Đặt False để ép
            chạy lại toàn bộ.
        max_sequences: Giới hạn số sequence (chạy thử). None = toàn bộ.
        max_frames: Giới hạn số frame mỗi sequence (chạy thử). None = toàn bộ.

    Trả về:
        Bảng thống kê từng sequence (cũng được ghi ra `_summary.csv`).

    Ngoại lệ:
        FileNotFoundError: nếu chưa có `sequence_manifest.csv` (phải chạy
            WI-1.0 trước).

    Tác dụng phụ:
        Ghi nhiều file Parquet và một file CSV tổng hợp.
    """
    thu_muc = output_dir if output_dir is not None else WORK_DIR / CACHE_DIRNAME
    thu_muc.mkdir(parents=True, exist_ok=True)

    manifest = load_sequence_manifest()
    hop_le = manifest[manifest["hop_le"] & (manifest["role"] != "")]
    if max_sequences is not None:
        hop_le = hop_le.head(max_sequences)

    detector = load_pretrained_detector(device=device)
    preprocessor = FramePreprocessor(detector.hypes)
    logger.info(
        "Bắt đầu export: %d sequence, thiết bị=%s, checkpoint epoch=%d",
        len(hop_le),
        device,
        detector.epoch,
    )

    cac_thong_ke: list[dict[str, Any]] = []
    for thu_tu, (_, dong) in enumerate(hop_le.iterrows(), start=1):
        sequence_id = str(dong["sequence_id"])
        role = str(dong["role"])
        duong_dan_cache = thu_muc / f"{sequence_id}.parquet"

        if resume and duong_dan_cache.is_file():
            logger.info(
                "[%d/%d] BỎ QUA %s (đã có cache)", thu_tu, len(hop_le), sequence_id
            )
            continue

        sequence_dir = split_dir_for_role(role) / sequence_id
        bang, thong_ke = export_sequence(
            model=detector.model,
            preprocessor=preprocessor,
            sequence_dir=sequence_dir,
            role=role,
            device=device,
            max_frames=max_frames,
        )
        _ghi_nguyen_tu(bang, duong_dan_cache)
        cac_thong_ke.append(asdict(thong_ke))

        logger.info(
            "[%d/%d] %s (%s): %d frame, %d+%d hộp, %.1f hộp/frame, %.1f giây",
            thu_tu,
            len(hop_le),
            sequence_id,
            role,
            thong_ke.n_frames,
            thong_ke.n_detections_agent1,
            thong_ke.n_detections_agent2,
            thong_ke.detections_per_frame,
            thong_ke.seconds,
        )

    bang_thong_ke = pd.DataFrame(cac_thong_ke)
    if not bang_thong_ke.empty:
        duong_dan_summary = thu_muc / SUMMARY_FILENAME
        cu = (
            pd.read_csv(duong_dan_summary)
            if duong_dan_summary.is_file()
            else pd.DataFrame()
        )
        gop = pd.concat([cu, bang_thong_ke], ignore_index=True)
        gop = gop.drop_duplicates(subset="sequence_id", keep="last")
        gop.to_csv(duong_dan_summary, index=False)
    return bang_thong_ke


def main() -> None:
    """Điểm vào dòng lệnh cho WI-1.1."""
    bo_phan_tich = argparse.ArgumentParser(
        description="WI-1.1 — Chạy detector một lần trên mọi frame và lưu cache."
    )
    bo_phan_tich.add_argument("--output", type=Path, default=None)
    bo_phan_tich.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    bo_phan_tich.add_argument(
        "--khong-resume",
        action="store_true",
        help="Chạy lại cả những sequence đã có cache.",
    )
    bo_phan_tich.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Giới hạn số sequence (chạy thử).",
    )
    bo_phan_tich.add_argument(
        "--max-frames", type=int, default=None, help="Giới hạn số frame mỗi sequence."
    )
    tham_so = bo_phan_tich.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    thong_ke = export_all(
        output_dir=tham_so.output,
        device=tham_so.device,
        resume=not tham_so.khong_resume,
        max_sequences=tham_so.max_sequences,
        max_frames=tham_so.max_frames,
    )
    if thong_ke.empty:
        print("Không có sequence nào cần export (đã có cache đầy đủ).")
    else:
        print(thong_ke.to_string(index=False))


if __name__ == "__main__":
    main()
