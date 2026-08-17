"""sequence_manifest.py — Chọn & audit sequence, sinh sequence_manifest.csv.

Thuộc: Nhóm 1, WI-1.0 (work_breakdown.md).
Định nghĩa/công thức gốc: feature_plan.md mục 2.2 (gán vai trò 3 thư mục
split), mục 2.3; hướng dẫn tối ưu tài nguyên mục 5-6 (CP0 chọn sequence, CP1
audit).

Vai trò:
    Việc ĐẦU TIÊN chạm vào dữ liệu thật. Trước khi tốn tài nguyên chạy
    detector (WI-1.1) hay trích ground truth (WI-1.3), module này:
        1. Liệt kê sequence trong `train` (fit RF) và `val` (đánh giá cuối).
        2. Kiểm tra từng sequence có đủ dữ liệu 2 agent (point cloud Ouster
           + YAML annotation) và tính tỉ lệ frame dùng được (pair rate).
        3. Kiểm tra tính hợp lệ YAML (đủ khóa `lidar_pose`/`vehicles`) và
           đếm object ID trùng trong cùng một frame.
        4. Loại sequence không đạt ngưỡng, ghi rõ lý do (không hạ ngưỡng để
           ép qua).
        5. Chia `train` thành utility_train / utility_calibration theo tỉ lệ
           ~2:1, xác định bằng seed nên tái lập được.
        6. Ghi `sequence_manifest.csv` — bảng mà MỌI work item sau đọc theo,
           không module nào tự dò lại danh sách sequence.

Phụ thuộc module nội bộ:
    main_code.core.paths, main_code.core.constants.

Không được phụ thuộc ngược:
    Module này KHÔNG import opencood (chỉ đọc cấu trúc thư mục và YAML
    bằng PyYAML) nên chạy được cả khi môi trường detector chưa sẵn sàng.
    Không import bất kỳ subpackage nào ngoài main_code.core.

Ràng buộc dữ liệu:
    Chỉ đọc LiDAR Ouster (feature_plan.md mục 0). Không đụng `test` vì
    thư mục đó không có YAML nên không dùng được cho việc gì cần ground
    truth (feature_plan.md mục 2.4).

Tác dụng phụ:
    Hàm build_sequence_manifest() GHI file CSV ra đĩa. Các hàm audit_* chỉ
    đọc, không ghi.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from main_code.core.constants import (
    EXPERIMENT_SEED,
    MINIMUM_PAIR_RATE,
    UTILITY_CALIBRATION_SEQUENCE_COUNT,
    UTILITY_TRAIN_SEQUENCE_COUNT,
)
from main_code.core.paths import (
    RECEIVER_AGENT_ID,
    SENDER_AGENT_ID,
    TRAIN_SPLIT_DIR,
    VAL_SPLIT_DIR,
    WORK_DIR,
    sequence_lidar_dir,
    sequence_yaml_dir,
)

logger = logging.getLogger(__name__)

# PyYAML thuần Python chậm hơn bản C khoảng một bậc; dùng CSafeLoader khi có
# vì bước audit phải đọc ~45k file YAML.
_YamlLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

MANIFEST_FILENAME = "sequence_manifest.csv"


@dataclass(frozen=True)
class SequenceAudit:
    """Kết quả kiểm tra một sequence trước khi đưa vào pipeline.

    Ràng buộc:
        Bất biến. `pair_rate` và các bộ đếm được tính từ dữ liệu thật trên
        đĩa, không phải ước lượng.
    """

    sequence_id: str
    """Tên thư mục sequence, ví dụ '2025-07-17-16-12_1'."""

    split_dir: str
    """Tên thư mục split vật lý chứa sequence ('train' hoặc 'val')."""

    n_timestamp_union: int
    """Số timestamp xuất hiện ở BẤT KỲ nguồn nào (hợp của 4 tập: point
    cloud/YAML của 2 agent) — mẫu số khi tính pair_rate."""

    n_frame_dung_duoc: int
    """Số timestamp có ĐỦ cả 4 thành phần: point cloud + YAML của cả agent 1
    lẫn agent 2. Chỉ những frame này mới chạy được trọn pipeline (detector
    ở WI-1.1 và ground truth ở WI-1.3)."""

    pair_rate: float
    """n_frame_dung_duoc / n_timestamp_union, thuộc [0, 1]."""

    n_yaml_khong_hop_le: int
    """Số file YAML thiếu khóa `lidar_pose` hoặc `vehicles`, hoặc không parse
    được."""

    n_object_id_trung: int
    """Tổng số object ID bị lặp trong cùng một frame (cộng dồn toàn sequence).
    Khác 0 là dấu hiệu annotation có vấn đề, cần xem lại trước khi dùng làm
    ground truth."""

    hop_le: bool
    """True nếu sequence đạt mọi điều kiện để đưa vào manifest."""

    ly_do_loai: str
    """Lý do bị loại; chuỗi rỗng nếu hợp lệ."""


def _liet_ke_timestamp(thu_muc: Path, duoi_file: str) -> set[str]:
    """Liệt kê timestamp (phần tên file, bỏ đuôi) trong một thư mục.

    Tham số:
        thu_muc: Thư mục cần quét. Không tồn tại thì coi như rỗng — đây là
            tình huống hợp lệ cần audit ghi nhận (ví dụ split `test` không
            có thư mục yaml), không phải lỗi.
        duoi_file: Đuôi file cần lọc, ví dụ '.pcd' hoặc '.yaml'.

    Trả về:
        Tập timestamp dạng chuỗi, ví dụ {'1752740274.7', '1752740274.8'}.
        Bỏ qua các file có 'additional' trong tên theo quy ước V2U4Real
        (biến thể annotation phụ, không phải frame chính).
    """
    if not thu_muc.is_dir():
        return set()
    return {
        duong_dan.stem
        for duong_dan in thu_muc.glob(f"*{duoi_file}")
        if "additional" not in duong_dan.name
    }


def liet_ke_frame_dung_duoc(sequence_dir: Path) -> list[str]:
    """Liệt kê timestamp có ĐỦ 4 thành phần của một sequence, theo thứ tự thời gian.

    "Đủ 4 thành phần" = point cloud + YAML của cả agent 1 lẫn agent 2 — chỉ
    những frame này mới chạy được trọn pipeline (detector cần point cloud,
    ground truth cần YAML). Đây là nguồn sự thật duy nhất về "frame nào dùng
    được", dùng chung cho cả bước audit (WI-1.0) lẫn bước export (WI-1.1),
    để hai bên không bao giờ lệch nhau.

    Tham số:
        sequence_dir: Thư mục sequence.

    Trả về:
        Danh sách timestamp đã sắp xếp tăng dần. Rỗng nếu không có frame nào
        đủ dữ liệu.
    """
    tap_hop = [
        _liet_ke_timestamp(sequence_lidar_dir(sequence_dir, RECEIVER_AGENT_ID), ".pcd"),
        _liet_ke_timestamp(sequence_lidar_dir(sequence_dir, SENDER_AGENT_ID), ".pcd"),
        _liet_ke_timestamp(sequence_yaml_dir(sequence_dir, RECEIVER_AGENT_ID), ".yaml"),
        _liet_ke_timestamp(sequence_yaml_dir(sequence_dir, SENDER_AGENT_ID), ".yaml"),
    ]
    return sorted(set.intersection(*tap_hop)) if all(tap_hop) else []


def _kiem_tra_yaml(duong_dan: Path) -> tuple[bool, int]:
    """Kiểm tra một file YAML annotation có hợp lệ không và đếm ID trùng.

    Tham số:
        duong_dan: Đường dẫn file YAML của một frame/agent.

    Trả về:
        Cặp (hop_le, so_id_trung):
            hop_le: True nếu parse được và có đủ 2 khóa `lidar_pose`,
                `vehicles` — hai khóa mà bước trích ground truth (WI-1.3)
                bắt buộc phải có.
            so_id_trung: số object ID bị lặp trong frame này. Trong YAML,
                `vehicles` là dict nên khóa vốn đã duy nhất; giá trị > 0 chỉ
                xảy ra khi các khóa khác kiểu nhưng cùng biểu diễn chuỗi
                (ví dụ 1 và '1'), là dấu hiệu annotation bất thường.
    """
    try:
        with duong_dan.open("r", encoding="utf-8") as luong:
            noi_dung = yaml.load(luong, Loader=_YamlLoader)
    except (yaml.YAMLError, OSError, UnicodeDecodeError):
        # File hỏng/không đọc được đều tính là YAML không hợp lệ — đúng mục
        # đích của bước audit. Không bắt rộng hơn để lỗi lập trình vẫn nổi lên.
        return False, 0

    if not isinstance(noi_dung, dict):
        return False, 0
    if "lidar_pose" not in noi_dung or "vehicles" not in noi_dung:
        return False, 0

    vehicles = noi_dung["vehicles"] or {}
    danh_sach_id = [str(khoa) for khoa in vehicles]
    so_id_trung = len(danh_sach_id) - len(set(danh_sach_id))
    return True, so_id_trung


def audit_sequence(
    sequence_dir: Path,
    kiem_tra_noi_dung_yaml: bool = True,
    nguong_pair_rate: float = MINIMUM_PAIR_RATE,
) -> SequenceAudit:
    """Kiểm tra một sequence có dùng được cho pipeline không.

    Định nghĩa pair_rate (LỰA CHỌN KỸ THUẬT, feature_plan.md mục 8): tỉ lệ
    timestamp có ĐỦ 4 thành phần (point cloud + YAML của cả 2 agent) trên
    tổng số timestamp xuất hiện ở bất kỳ nguồn nào. Chọn "đủ 4" thay vì chỉ
    xét point cloud vì pipeline cần cả detector (point cloud) lẫn ground
    truth (YAML) trên cùng frame mới sinh được một hàng dữ liệu huấn luyện.

    Tham số:
        sequence_dir: Thư mục sequence cần kiểm tra.
        kiem_tra_noi_dung_yaml: True thì parse toàn bộ YAML để kiểm tra khóa
            bắt buộc và ID trùng (chậm hơn, ~1.6 ms/file). False thì chỉ đếm
            file — dùng khi cần chạy nhanh, nhưng bản manifest chính thức
            phải chạy với True.
        nguong_pair_rate: Ngưỡng pair_rate tối thiểu để sequence được nhận.

    Trả về:
        SequenceAudit mô tả đầy đủ tình trạng sequence, kể cả khi bị loại.
    """
    pcd_agent1 = _liet_ke_timestamp(
        sequence_lidar_dir(sequence_dir, RECEIVER_AGENT_ID), ".pcd"
    )
    pcd_agent2 = _liet_ke_timestamp(
        sequence_lidar_dir(sequence_dir, SENDER_AGENT_ID), ".pcd"
    )
    yaml_agent1 = _liet_ke_timestamp(
        sequence_yaml_dir(sequence_dir, RECEIVER_AGENT_ID), ".yaml"
    )
    yaml_agent2 = _liet_ke_timestamp(
        sequence_yaml_dir(sequence_dir, SENDER_AGENT_ID), ".yaml"
    )

    hop_timestamp = pcd_agent1 | pcd_agent2 | yaml_agent1 | yaml_agent2
    frame_du_4_thanh_phan = pcd_agent1 & pcd_agent2 & yaml_agent1 & yaml_agent2
    pair_rate = len(frame_du_4_thanh_phan) / max(len(hop_timestamp), 1)

    so_yaml_loi = 0
    so_id_trung = 0
    if kiem_tra_noi_dung_yaml:
        for agent_id, tap_timestamp in (
            (RECEIVER_AGENT_ID, yaml_agent1),
            (SENDER_AGENT_ID, yaml_agent2),
        ):
            thu_muc_yaml = sequence_yaml_dir(sequence_dir, agent_id)
            for timestamp in sorted(tap_timestamp):
                hop_le, trung = _kiem_tra_yaml(thu_muc_yaml / f"{timestamp}.yaml")
                if not hop_le:
                    so_yaml_loi += 1
                so_id_trung += trung

    ly_do = ""
    if not hop_timestamp:
        ly_do = "Không tìm thấy dữ liệu Ouster nào (cả point cloud lẫn YAML)."
    elif not yaml_agent1 or not yaml_agent2:
        ly_do = (
            "Thiếu hẳn YAML annotation của ít nhất một agent nên không tạo "
            "được ground truth."
        )
    elif pair_rate < nguong_pair_rate:
        ly_do = (
            f"pair_rate {pair_rate:.4f} < ngưỡng {nguong_pair_rate}. "
            "Cần truy nguyên nhân (thiếu archive/sai đường dẫn), "
            "KHÔNG hạ ngưỡng để ép qua."
        )
    elif so_yaml_loi > 0:
        ly_do = f"Có {so_yaml_loi} file YAML không hợp lệ (thiếu khóa hoặc lỗi parse)."

    return SequenceAudit(
        sequence_id=sequence_dir.name,
        split_dir=sequence_dir.parent.name,
        n_timestamp_union=len(hop_timestamp),
        n_frame_dung_duoc=len(frame_du_4_thanh_phan),
        pair_rate=pair_rate,
        n_yaml_khong_hop_le=so_yaml_loi,
        n_object_id_trung=so_id_trung,
        hop_le=not ly_do,
        ly_do_loai=ly_do,
    )


def audit_split(
    split_dir: Path,
    kiem_tra_noi_dung_yaml: bool = True,
    nguong_pair_rate: float = MINIMUM_PAIR_RATE,
) -> list[SequenceAudit]:
    """Kiểm tra toàn bộ sequence trong một thư mục split.

    Tham số:
        split_dir: Thư mục split (`train` hoặc `val`).
        kiem_tra_noi_dung_yaml: xem audit_sequence().
        nguong_pair_rate: xem audit_sequence().

    Trả về:
        Danh sách SequenceAudit, sắp xếp theo sequence_id để kết quả tái
        lập được giữa các lần chạy và giữa các máy.

    Ngoại lệ:
        FileNotFoundError: nếu `split_dir` không tồn tại — biên hệ thống,
            báo rõ thay vì trả danh sách rỗng gây hiểu nhầm là "không có
            sequence nào hợp lệ".
    """
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục split: {split_dir}. "
            "Kiểm tra lại dataset đã tải về đúng vị trí chưa."
        )

    ket_qua: list[SequenceAudit] = []
    for sequence_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        ket_qua.append(
            audit_sequence(sequence_dir, kiem_tra_noi_dung_yaml, nguong_pair_rate)
        )
        audit = ket_qua[-1]
        if audit.hop_le:
            logger.info(
                "OK  %s/%s: %d/%d frame dùng được (pair_rate=%.4f)",
                audit.split_dir,
                audit.sequence_id,
                audit.n_frame_dung_duoc,
                audit.n_timestamp_union,
                audit.pair_rate,
            )
        else:
            logger.warning(
                "LOẠI %s/%s: %s",
                audit.split_dir,
                audit.sequence_id,
                audit.ly_do_loai,
            )
    return ket_qua


def chia_vai_tro_train(
    sequence_ids: list[str],
    seed: int = EXPERIMENT_SEED,
) -> dict[str, str]:
    """Chia danh sách sequence của `train` thành utility_train / utility_calibration.

    Tỉ lệ ~2:1 theo tinh thần bản thảo mục 5.1 (feature_plan.md mục 2.2).
    Số lượng phần hiệu chỉnh tính bằng `round(n / 3)` — với đúng 25 sequence
    hợp lệ, công thức cho ra 8 (hiệu chỉnh) và 17 (huấn luyện), khớp chính
    xác hai hằng số đã khóa UTILITY_*_SEQUENCE_COUNT. Dùng công thức thay vì
    ghi cứng 17/8 để vẫn giữ đúng tỉ lệ khi có sequence bị loại ở bước audit.

    Việc chọn sequence nào vào phần nào là ngẫu nhiên nhưng XÁC ĐỊNH: sắp
    xếp danh sách rồi hoán vị bằng seed cố định, nên chạy lại luôn ra cùng
    kết quả (bản thảo mục 5.1 yêu cầu sampling tái lập được).

    Tham số:
        sequence_ids: Danh sách sequence hợp lệ thuộc thư mục `train`.
        seed: Seed hoán vị. Mặc định EXPERIMENT_SEED (20260728).

    Trả về:
        Dict ánh xạ sequence_id -> "utility_train" hoặc "utility_calibration".

    Ngoại lệ:
        ValueError: nếu có ít hơn 2 sequence — không thể chia thành 2 phần
            không rỗng, mà cả hai phần đều bắt buộc phải có dữ liệu.
    """
    if len(sequence_ids) < 2:
        raise ValueError(
            f"Cần ít nhất 2 sequence để chia utility_train/utility_calibration, "
            f"chỉ có {len(sequence_ids)}."
        )

    danh_sach = sorted(sequence_ids)
    so_hieu_chinh = max(1, round(len(danh_sach) / 3))
    so_huan_luyen = len(danh_sach) - so_hieu_chinh

    if len(danh_sach) == (
        UTILITY_TRAIN_SEQUENCE_COUNT + UTILITY_CALIBRATION_SEQUENCE_COUNT
    ):
        # Trường hợp đủ 25 sequence: phải khớp đúng 17/8 đã khóa ở
        # feature_plan.md mục 2.2, nếu lệch là công thức đã sai.
        assert so_huan_luyen == UTILITY_TRAIN_SEQUENCE_COUNT
        assert so_hieu_chinh == UTILITY_CALIBRATION_SEQUENCE_COUNT

    bo_sinh = np.random.default_rng(seed)
    thu_tu = bo_sinh.permutation(len(danh_sach))
    vai_tro: dict[str, str] = {}
    for thu_hang, chi_so in enumerate(thu_tu):
        ten = danh_sach[int(chi_so)]
        vai_tro[ten] = (
            "utility_calibration" if thu_hang < so_hieu_chinh else "utility_train"
        )
    return vai_tro


def build_sequence_manifest(
    output_path: Path | None = None,
    train_split_dir: Path = TRAIN_SPLIT_DIR,
    val_split_dir: Path = VAL_SPLIT_DIR,
    kiem_tra_noi_dung_yaml: bool = True,
    seed: int = EXPERIMENT_SEED,
) -> pd.DataFrame:
    """Audit cả 2 split, gán vai trò, ghi sequence_manifest.csv.

    Tham số:
        output_path: Nơi ghi file CSV. Mặc định WORK_DIR/sequence_manifest.csv.
        train_split_dir: Thư mục `train` — nguồn của utility_train và
            utility_calibration (feature_plan.md mục 2.2).
        val_split_dir: Thư mục `val` — nguồn của val_eval (đánh giá cuối).
        kiem_tra_noi_dung_yaml: xem audit_sequence().
        seed: seed chia utility_train/utility_calibration.

    Trả về:
        DataFrame manifest gồm mọi sequence đã audit (cả hợp lệ lẫn bị loại,
        để truy vết được vì sao một sequence không có mặt trong thí nghiệm).
        Cột `role` chỉ được gán cho sequence hợp lệ; sequence bị loại có
        `role` rỗng.

    Tác dụng phụ:
        Tạo thư mục output nếu chưa có và ghi file CSV.
    """
    duong_dan_output = (
        output_path if output_path is not None else WORK_DIR / MANIFEST_FILENAME
    )

    audits = audit_split(train_split_dir, kiem_tra_noi_dung_yaml)
    audits += audit_split(val_split_dir, kiem_tra_noi_dung_yaml)

    train_hop_le = [
        a.sequence_id
        for a in audits
        if a.hop_le and a.split_dir == train_split_dir.name
    ]
    vai_tro_train = chia_vai_tro_train(train_hop_le, seed=seed)

    cac_dong = []
    for audit in audits:
        if not audit.hop_le:
            role = ""
        elif audit.split_dir == train_split_dir.name:
            role = vai_tro_train[audit.sequence_id]
        else:
            role = "val_eval"
        cac_dong.append({**asdict(audit), "role": role})

    manifest = pd.DataFrame(cac_dong)
    duong_dan_output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(duong_dan_output, index=False)

    logger.info(
        "Đã ghi manifest: %s (%d sequence, %d hợp lệ)",
        duong_dan_output,
        len(manifest),
        int(manifest["hop_le"].sum()),
    )
    return manifest


def load_sequence_manifest(manifest_path: Path | None = None) -> pd.DataFrame:
    """Đọc lại sequence_manifest.csv đã sinh.

    Đây là API mà mọi work item sau (WI-1.1, WI-1.3, Nhóm 6, Nhóm 9) dùng để
    biết sequence nào thuộc vai trò nào — không module nào được tự quét lại
    thư mục dataset.

    Tham số:
        manifest_path: Đường dẫn file CSV. Mặc định
            WORK_DIR/sequence_manifest.csv.

    Trả về:
        DataFrame manifest.

    Ngoại lệ:
        FileNotFoundError: nếu chưa chạy build_sequence_manifest() lần nào.
    """
    duong_dan = (
        manifest_path if manifest_path is not None else WORK_DIR / MANIFEST_FILENAME
    )
    if not duong_dan.is_file():
        raise FileNotFoundError(
            f"Chưa có manifest tại {duong_dan}. "
            "Chạy `python -m main_code.data.sequence_manifest` (WI-1.0) trước."
        )
    return pd.read_csv(duong_dan)


def main() -> None:
    """Điểm vào dòng lệnh cho WI-1.0."""
    bo_phan_tich = argparse.ArgumentParser(
        description="WI-1.0 — Audit sequence và sinh sequence_manifest.csv."
    )
    bo_phan_tich.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Nơi ghi manifest (mặc định work/sequence_manifest.csv).",
    )
    bo_phan_tich.add_argument(
        "--bo-qua-kiem-tra-yaml",
        action="store_true",
        help=(
            "Chỉ đếm file, không parse nội dung YAML. Chạy nhanh hơn nhiều "
            "nhưng KHÔNG dùng cho bản manifest chính thức."
        ),
    )
    tham_so = bo_phan_tich.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )
    manifest = build_sequence_manifest(
        output_path=tham_so.output,
        kiem_tra_noi_dung_yaml=not tham_so.bo_qua_kiem_tra_yaml,
    )
    print(manifest.groupby("role", dropna=False).size().to_string())


if __name__ == "__main__":
    main()
