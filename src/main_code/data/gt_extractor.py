"""gt_extractor.py — Trích ground truth từ YAML về hệ toạ độ agent 1.

Thuộc: Nhóm 1, WI-1.3 (work_breakdown.md).
Định nghĩa gốc: feature_plan.md mục 6 (nhãn utility cần vị trí thật `p^gt`),
mục 2.4 (chỉ `train` và `val` có YAML).

Vai trò:
    Sinh bảng vị trí THẬT của từng chiếc xe theo từng frame, ở hệ toạ độ
    agent 1 — cùng hệ với cache detector (WI-1.1) nên hai bên so khớp trực
    tiếp được. Đây là nguyên liệu cho hai việc:
        1. Nhãn utility ngoại tuyến (Nhóm 4): `ell^- = |dự đoán - p^gt|`,
           `ell^+` sau cập nhật giả định, `u = ell^- - ell^+`.
        2. Đánh giá cuối trên `val` (Nhóm 9): khớp quỹ đạo với ground truth.

    **Ba điểm phải làm đúng, đã kiểm chứng trên dữ liệu thật:**

    1. **Toạ độ trong YAML nằm ở hệ riêng của TỪNG agent.** Cùng chiếc xe
       `id=1` ghi ở (1,1 · 0,1) trong YAML của xe nhưng (-18,1 · -5,2)
       trong YAML của UAV — lệch ~20 m. Vì vậy phải gọi
       `generate_object_center` **riêng cho từng agent** với ma trận biến
       đổi của chính agent đó. Gọi một lần cho cả hai sẽ chiếu nhầm hệ.
    2. **Hai agent chú thích hai tập xe khác nhau nên phải gộp.** Ví dụ đã
       đo: xe thấy `{1,2,4,16,19,20}`, UAV thấy `{1,4,20,49}` — chiếc `49`
       chỉ UAV thấy, còn `2,16,19` chỉ xe thấy. Chỉ lấy YAML của agent 1
       sẽ thiếu.
    3. **`object_id` là ID TOÀN CỤC**, dùng chung giữa hai agent, nên gộp
       được bằng ID chứ không phải khớp theo khoảng cách. Khi một xe xuất
       hiện ở cả hai, **ưu tiên chú thích của agent 1** vì nó không phải
       qua phép chuyển hệ nào.

Phụ thuộc module nội bộ:
    main_code.core.constants, main_code.core.paths,
    main_code.data.checkpoint_loader, main_code.data.opencood_bootstrap,
    main_code.data.sequence_manifest.

Không được phụ thuộc ngược:
    Kết quả của module này là GROUND TRUTH — chỉ được dùng ở
    `main_code.labels` (nhãn ngoại tuyến) và `main_code.evaluation` (chấm
    điểm). Tuyệt đối không được đưa vào `main_code.features` hay
    `main_code.policy` (ràng buộc G0, feature_plan.md mục 0).

Ràng buộc dữ liệu:
    Chỉ chạy được trên sequence có YAML, tức `train` và `val`. Thư mục
    `test` không có YAML (0/10 sequence) nên không gọi module này.

Tác dụng phụ:
    `build_ground_truth()` ghi file Parquet ra đĩa (ghi nguyên tử).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from main_code.core.constants import GT_RANGE_TEST
from main_code.core.paths import (
    RECEIVER_AGENT_ID,
    SENDER_AGENT_ID,
    WORK_DIR,
    sequence_yaml_dir,
    split_dir_for_role,
)
from main_code.data.checkpoint_loader import load_detector_hypes
from main_code.data.opencood_bootstrap import bootstrap_opencood
from main_code.data.sequence_manifest import (
    liet_ke_frame_dung_duoc,
    load_sequence_manifest,
)

logger = logging.getLogger(__name__)

_YamlLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

GT_DIRNAME = "ground_truth"

GT_COLUMNS = [
    "sequence_id",
    "role",
    "frame_id",
    "timestamp",
    "object_id",
    "x",
    "y",
    "z",
    "length",
    "width",
    "height",
    "yaw",
]


class GroundTruthExtractor:
    """Trích ground truth từ YAML, dùng hàm chiếu hình học của opencood."""

    def __init__(
        self,
        hypes: dict[str, Any] | None = None,
        gt_range: tuple[float, ...] = GT_RANGE_TEST,
    ) -> None:
        """Khởi tạo bộ trích ground truth.

        Tham số:
            hypes: Cấu hình checkpoint. None thì tự đọc. Cần phần
                `postprocess` để lấy đúng quy ước `order` và cấu hình anchor
                mà `generate_object_center` dùng.
            gt_range: Miền lọc hộp. Mặc định `GT_RANGE_TEST` — **phải trùng
                với miền đã dùng khi export detector** (WI-1.1), nếu không
                sẽ có ground truth nằm ngoài tầm mà detector không bao giờ
                phát hiện được, làm recall bị phạt oan.

        Tác dụng phụ:
            Gọi `bootstrap_opencood()` để nạp tiện ích official.
        """
        bootstrap_opencood()
        from opencood.data_utils.post_processor.voxel_postprocessor import (
            VoxelPostprocessor,
        )

        self.hypes = hypes if hypes is not None else load_detector_hypes()
        self.gt_range = list(gt_range)

        tham_so = dict(self.hypes["postprocess"])
        tham_so["GT_RANGE"] = self.gt_range
        self.post_processor = VoxelPostprocessor(tham_so, train=False)

    def _doc_yaml(self, sequence_dir: Path, agent_id: int, timestamp: str) -> dict:
        """Đọc file YAML annotation của một agent tại một frame.

        Ngoại lệ:
            FileNotFoundError: nếu thiếu file (biên hệ thống).
        """
        duong_dan = sequence_yaml_dir(sequence_dir, agent_id) / f"{timestamp}.yaml"
        if not duong_dan.is_file():
            raise FileNotFoundError(f"Thiếu file YAML ground truth: {duong_dan}")
        with duong_dan.open("r", encoding="utf-8") as luong:
            return yaml.load(luong, Loader=_YamlLoader)

    def trich_mot_frame(
        self, sequence_dir: Path, timestamp: str
    ) -> dict[str, np.ndarray]:
        """Trích ground truth của một frame, gộp chú thích của cả hai agent.

        Gọi `generate_object_center` **riêng cho từng agent** với ma trận
        biến đổi của chính agent đó (agent 1 -> ma trận đơn vị; agent 2 ->
        ma trận từ UAV về xe), rồi gộp theo `object_id`. Xe nào có ở cả hai
        thì lấy bản của agent 1.

        Tham số:
            sequence_dir: Thư mục sequence.
            timestamp: Timestamp của frame.

        Trả về:
            Dict `object_id -> mảng 7 phần tử` theo quy ước `order` của cấu
            hình (mặc định `hwl`: `[x, y, z, h, w, l, yaw]`), hệ toạ độ
            agent 1, đã lọc theo `gt_range`.
        """
        from opencood.utils.transformation_utils import x1_to_x2

        yaml_ego = self._doc_yaml(sequence_dir, RECEIVER_AGENT_ID, timestamp)
        pose_ego = yaml_ego["lidar_pose"]

        gop: dict[str, np.ndarray] = {}
        # Xử lý agent 2 TRƯỚC rồi agent 1 sau, để bản của agent 1 ghi đè khi
        # trùng ID — agent 1 không phải qua phép chuyển hệ nào nên đáng tin hơn.
        for agent_id in (SENDER_AGENT_ID, RECEIVER_AGENT_ID):
            noi_dung = (
                yaml_ego
                if agent_id == RECEIVER_AGENT_ID
                else self._doc_yaml(sequence_dir, agent_id, timestamp)
            )
            ma_tran = x1_to_x2(noi_dung["lidar_pose"], pose_ego)
            hop, mask, danh_sach_id = self.post_processor.generate_object_center(
                [{"params": noi_dung}], ma_tran
            )
            for vi_tri, object_id in enumerate(danh_sach_id):
                if mask[vi_tri]:
                    gop[str(object_id)] = hop[vi_tri].copy()
        return gop

    def trich_sequence(
        self, sequence_dir: Path, role: str, max_frames: int | None = None
    ) -> pd.DataFrame:
        """Trích ground truth cho toàn bộ frame của một sequence.

        Tham số:
            sequence_dir: Thư mục sequence.
            role: Vai trò split, ghi vào bảng để bước sau lọc nhanh.
            max_frames: Giới hạn số frame (chạy thử). None = toàn bộ.

        Trả về:
            Bảng theo `GT_COLUMNS`. Frame không có xe nào trong miền thì
            đơn giản là không có dòng — bên đọc phải tự biết điều đó (giống
            cache detector, xem `data_loader.py`).
        """
        danh_sach = liet_ke_frame_dung_duoc(sequence_dir)
        if max_frames is not None:
            danh_sach = danh_sach[:max_frames]

        cac_dong: list[dict[str, Any]] = []
        for frame_id, timestamp in enumerate(danh_sach):
            for object_id, hop in self.trich_mot_frame(sequence_dir, timestamp).items():
                # Cấu hình dùng order='hwl' nên 7 cột là [x,y,z,h,w,l,yaw].
                # Ánh xạ tường minh để không nhầm dài/rộng/cao.
                x, y, z, height, width, length, yaw = (float(v) for v in hop)
                cac_dong.append(
                    {
                        "sequence_id": sequence_dir.name,
                        "role": role,
                        "frame_id": frame_id,
                        "timestamp": timestamp,
                        "object_id": str(object_id),
                        "x": x,
                        "y": y,
                        "z": z,
                        "length": length,
                        "width": width,
                        "height": height,
                        "yaw": yaw,
                    }
                )
        return pd.DataFrame(cac_dong, columns=GT_COLUMNS)


def _ghi_nguyen_tu(bang: pd.DataFrame, duong_dan: Path) -> None:
    """Ghi bảng ra Parquet kiểu nguyên tử (ghi tạm rồi đổi tên)."""
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    tam = duong_dan.with_suffix(duong_dan.suffix + ".tmp")
    bang.to_parquet(tam, index=False)
    tam.replace(duong_dan)


def build_ground_truth(
    output_dir: Path | None = None,
    resume: bool = True,
    max_sequences: int | None = None,
    max_frames: int | None = None,
    gt_range: tuple[float, ...] = GT_RANGE_TEST,
) -> pd.DataFrame:
    """Trích ground truth cho mọi sequence hợp lệ trong manifest.

    Tham số:
        output_dir: Thư mục đích. Mặc định `work/ground_truth`.
        resume: True thì bỏ qua sequence đã có file.
        max_sequences / max_frames: giới hạn khi chạy thử.
        gt_range: miền lọc, phải trùng miền đã dùng ở WI-1.1.

    Trả về:
        Bảng thống kê từng sequence (số frame, số hộp ground truth).

    Ngoại lệ:
        FileNotFoundError: nếu chưa có `sequence_manifest.csv` (WI-1.0).
    """
    thu_muc = output_dir if output_dir is not None else WORK_DIR / GT_DIRNAME
    thu_muc.mkdir(parents=True, exist_ok=True)

    manifest = load_sequence_manifest()
    hop_le = manifest[manifest["hop_le"] & manifest["role"].notna()]
    if max_sequences is not None:
        hop_le = hop_le.head(max_sequences)

    bo_trich = GroundTruthExtractor(gt_range=gt_range)
    cac_thong_ke: list[dict[str, Any]] = []

    for thu_tu, (_, dong) in enumerate(hop_le.iterrows(), start=1):
        sequence_id = str(dong["sequence_id"])
        role = str(dong["role"])
        duong_dan = thu_muc / f"{sequence_id}.parquet"

        if resume and duong_dan.is_file():
            logger.info("[%d/%d] BỎ QUA %s (đã có)", thu_tu, len(hop_le), sequence_id)
            continue

        bang = bo_trich.trich_sequence(
            split_dir_for_role(role) / sequence_id, role, max_frames=max_frames
        )
        _ghi_nguyen_tu(bang, duong_dan)

        so_frame = int(bang["frame_id"].nunique()) if not bang.empty else 0
        cac_thong_ke.append(
            {
                "sequence_id": sequence_id,
                "role": role,
                "n_frame_co_xe": so_frame,
                "n_ground_truth": len(bang),
                "n_object_id": (
                    int(bang["object_id"].nunique()) if not bang.empty else 0
                ),
            }
        )
        logger.info(
            "[%d/%d] %s (%s): %d hộp ground truth, %d object khác nhau",
            thu_tu,
            len(hop_le),
            sequence_id,
            role,
            len(bang),
            cac_thong_ke[-1]["n_object_id"],
        )

    return pd.DataFrame(cac_thong_ke)


def load_ground_truth(
    role: str | None = None, output_dir: Path | None = None
) -> pd.DataFrame:
    """Đọc lại bảng ground truth đã sinh.

    Tham số:
        role: Lọc theo vai trò split. None = tất cả.
        output_dir: Thư mục chứa. Mặc định `work/ground_truth`.

    Trả về:
        Bảng gộp theo `GT_COLUMNS`, sắp theo
        `(sequence_id, frame_id, object_id)`.

    Ngoại lệ:
        FileNotFoundError: nếu chưa chạy `build_ground_truth()`.
    """
    thu_muc = output_dir if output_dir is not None else WORK_DIR / GT_DIRNAME
    if not thu_muc.is_dir():
        raise FileNotFoundError(
            f"Chưa có ground truth tại {thu_muc}. "
            "Chạy `python -m main_code.data.gt_extractor` (WI-1.3) trước."
        )
    cac_bang = [pd.read_parquet(f) for f in sorted(thu_muc.glob("*.parquet"))]
    if not cac_bang:
        return pd.DataFrame(columns=GT_COLUMNS)

    bang = pd.concat(cac_bang, ignore_index=True)
    if role is not None:
        bang = bang[bang["role"] == role]
    return bang.sort_values(
        ["sequence_id", "frame_id", "object_id"], kind="stable"
    ).reset_index(drop=True)


def main() -> None:
    """Điểm vào dòng lệnh cho WI-1.3."""
    bo_phan_tich = argparse.ArgumentParser(
        description="WI-1.3 — Trích ground truth từ YAML về hệ toạ độ agent 1."
    )
    bo_phan_tich.add_argument("--output", type=Path, default=None)
    bo_phan_tich.add_argument("--khong-resume", action="store_true")
    bo_phan_tich.add_argument("--max-sequences", type=int, default=None)
    bo_phan_tich.add_argument("--max-frames", type=int, default=None)
    tham_so = bo_phan_tich.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    thong_ke = build_ground_truth(
        output_dir=tham_so.output,
        resume=not tham_so.khong_resume,
        max_sequences=tham_so.max_sequences,
        max_frames=tham_so.max_frames,
    )
    if thong_ke.empty:
        print("Không có sequence nào cần trích (đã có đủ).")
    else:
        print(thong_ke.to_string(index=False))


if __name__ == "__main__":
    main()
