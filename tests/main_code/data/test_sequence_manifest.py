"""test_sequence_manifest.py — Kiểm tra WI-1.0 (audit sequence + manifest).

Thuộc: Nhóm 1, WI-1.0 (work_breakdown.md).

Vai trò:
    Kiểm tra logic audit trên dataset giả lập dựng trong tmp_path (không phụ
    thuộc dữ liệu thật, chạy được ở mọi máy), gồm cả các kịch bản hỏng:
    thiếu YAML một agent, pair rate thấp, YAML thiếu khóa bắt buộc. Thêm một
    test chạy trên dữ liệu thật nhưng tự bỏ qua nếu máy chưa có dataset.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core import paths
from main_code.core.constants import (
    UTILITY_CALIBRATION_SEQUENCE_COUNT,
    UTILITY_TRAIN_SEQUENCE_COUNT,
)
from main_code.data.sequence_manifest import (
    audit_sequence,
    build_sequence_manifest,
    chia_vai_tro_train,
    load_sequence_manifest,
)


def _tao_sequence_gia(
    thu_muc_split: Path,
    ten: str,
    timestamps: list[str],
    timestamps_yaml_agent2: list[str] | None = None,
    yaml_thieu_khoa: bool = False,
) -> Path:
    """Dựng một sequence giả đúng bố cục V2U4Real để test audit.

    Tham số:
        thu_muc_split: Thư mục split chứa sequence.
        ten: Tên sequence.
        timestamps: Danh sách timestamp có đủ point cloud 2 agent + YAML
            agent 1.
        timestamps_yaml_agent2: Timestamp có YAML agent 2. None nghĩa là
            giống `timestamps` (sequence hoàn chỉnh).
        yaml_thieu_khoa: True thì ghi YAML thiếu khóa `vehicles` để test
            nhánh phát hiện YAML không hợp lệ.

    Trả về:
        Đường dẫn thư mục sequence vừa tạo.
    """
    sequence_dir = thu_muc_split / ten
    yaml_agent2 = (
        timestamps if timestamps_yaml_agent2 is None else timestamps_yaml_agent2
    )

    for agent_id in (paths.RECEIVER_AGENT_ID, paths.SENDER_AGENT_ID):
        thu_muc_pcd = paths.sequence_lidar_dir(sequence_dir, agent_id)
        thu_muc_pcd.mkdir(parents=True, exist_ok=True)
        for timestamp in timestamps:
            (thu_muc_pcd / f"{timestamp}.pcd").write_bytes(b"")

        thu_muc_yaml = paths.sequence_yaml_dir(sequence_dir, agent_id)
        thu_muc_yaml.mkdir(parents=True, exist_ok=True)
        danh_sach = timestamps if agent_id == paths.RECEIVER_AGENT_ID else yaml_agent2
        for timestamp in danh_sach:
            noi_dung = {"lidar_pose": [0.0] * 6}
            if not yaml_thieu_khoa:
                noi_dung["vehicles"] = {
                    "1": {
                        "angle": [0.0, 0.0, 0.0],
                        "extent": [2.0, 1.0, 1.5],
                        "location": [1.0, 2.0, 0.0],
                        "obj_type": "Car",
                    }
                }
            (thu_muc_yaml / f"{timestamp}.yaml").write_text(
                yaml.safe_dump(noi_dung), encoding="utf-8"
            )
    return sequence_dir


def test_audit_sequence_hoan_chinh_dat_pair_rate_1(tmp_path: Path) -> None:
    """Sequence đủ point cloud + YAML cả 2 agent phải hợp lệ, pair_rate = 1."""
    sequence_dir = _tao_sequence_gia(
        tmp_path / "train", "seq_ok", ["1.0", "1.1", "1.2"]
    )
    audit = audit_sequence(sequence_dir)

    assert audit.hop_le is True
    assert audit.ly_do_loai == ""
    assert audit.pair_rate == 1.0
    assert audit.n_frame_dung_duoc == 3
    assert audit.n_yaml_khong_hop_le == 0


def test_audit_phat_hien_thieu_yaml_mot_agent(tmp_path: Path) -> None:
    """Thiếu hẳn YAML của agent 2 phải bị loại (không tạo được ground truth)."""
    sequence_dir = _tao_sequence_gia(
        tmp_path / "train", "seq_thieu_yaml", ["1.0", "1.1"], timestamps_yaml_agent2=[]
    )
    audit = audit_sequence(sequence_dir)

    assert audit.hop_le is False
    assert "Thiếu hẳn YAML" in audit.ly_do_loai


def test_audit_phat_hien_pair_rate_thap(tmp_path: Path) -> None:
    """YAML agent 2 chỉ phủ một phần frame -> pair_rate thấp -> bị loại."""
    sequence_dir = _tao_sequence_gia(
        tmp_path / "train",
        "seq_lech",
        [f"{i}.0" for i in range(10)],
        timestamps_yaml_agent2=["0.0", "1.0"],
    )
    audit = audit_sequence(sequence_dir)

    assert audit.hop_le is False
    assert audit.pair_rate == pytest.approx(0.2)
    assert "pair_rate" in audit.ly_do_loai
    assert "KHÔNG hạ ngưỡng" in audit.ly_do_loai


def test_audit_phat_hien_yaml_thieu_khoa_bat_buoc(tmp_path: Path) -> None:
    """YAML thiếu khóa `vehicles` phải bị đếm là không hợp lệ và loại sequence."""
    sequence_dir = _tao_sequence_gia(
        tmp_path / "train", "seq_yaml_hong", ["1.0", "1.1"], yaml_thieu_khoa=True
    )
    audit = audit_sequence(sequence_dir)

    assert audit.hop_le is False
    assert audit.n_yaml_khong_hop_le == 4  # 2 timestamp x 2 agent
    assert "không hợp lệ" in audit.ly_do_loai


def test_audit_bo_qua_kiem_tra_yaml_khi_duoc_yeu_cau(tmp_path: Path) -> None:
    """Với kiem_tra_noi_dung_yaml=False, YAML hỏng không bị phát hiện (chạy nhanh)."""
    sequence_dir = _tao_sequence_gia(
        tmp_path / "train", "seq_yaml_hong", ["1.0"], yaml_thieu_khoa=True
    )
    audit = audit_sequence(sequence_dir, kiem_tra_noi_dung_yaml=False)

    assert audit.n_yaml_khong_hop_le == 0
    assert audit.hop_le is True


def test_chia_vai_tro_dung_17_8_khi_co_25_sequence() -> None:
    """Đúng 25 sequence phải cho 17 utility_train + 8 utility_calibration."""
    vai_tro = chia_vai_tro_train([f"seq_{i:02d}" for i in range(25)])

    so_train = sum(1 for v in vai_tro.values() if v == "utility_train")
    so_hieu_chinh = sum(1 for v in vai_tro.values() if v == "utility_calibration")
    assert so_train == UTILITY_TRAIN_SEQUENCE_COUNT
    assert so_hieu_chinh == UTILITY_CALIBRATION_SEQUENCE_COUNT


def test_chia_vai_tro_xac_dinh_theo_seed() -> None:
    """Cùng seed phải cho cùng kết quả; seed khác phải cho kết quả khác."""
    danh_sach = [f"seq_{i:02d}" for i in range(25)]
    lan_1 = chia_vai_tro_train(danh_sach)
    lan_2 = chia_vai_tro_train(danh_sach)
    lan_khac_seed = chia_vai_tro_train(danh_sach, seed=1)

    assert lan_1 == lan_2, "Cùng seed phải tái lập được"
    assert lan_1 != lan_khac_seed, "Seed khác nhau phải cho phân chia khác nhau"


def test_chia_vai_tro_khong_phu_thuoc_thu_tu_dau_vao() -> None:
    """Đảo thứ tự danh sách đầu vào không được đổi kết quả (đã sort bên trong)."""
    danh_sach = [f"seq_{i:02d}" for i in range(25)]
    assert chia_vai_tro_train(danh_sach) == chia_vai_tro_train(
        list(reversed(danh_sach))
    )


def test_chia_vai_tro_bao_loi_khi_qua_it_sequence() -> None:
    """Dưới 2 sequence thì không chia được thành 2 phần không rỗng."""
    with pytest.raises(ValueError, match="ít nhất 2 sequence"):
        chia_vai_tro_train(["seq_00"])


def test_build_manifest_gan_dung_vai_tro_va_ghi_file(tmp_path: Path) -> None:
    """Manifest phải chứa cả sequence bị loại (role rỗng) để truy vết được."""
    thu_muc_train = tmp_path / "train"
    thu_muc_val = tmp_path / "val"
    for i in range(4):
        _tao_sequence_gia(thu_muc_train, f"train_{i}", ["1.0", "1.1"])
    # Một sequence train hỏng -> phải xuất hiện trong manifest nhưng role rỗng.
    _tao_sequence_gia(thu_muc_train, "train_hong", ["1.0"], timestamps_yaml_agent2=[])
    for i in range(2):
        _tao_sequence_gia(thu_muc_val, f"val_{i}", ["1.0"])

    duong_dan = tmp_path / "manifest.csv"
    manifest = build_sequence_manifest(
        output_path=duong_dan,
        train_split_dir=thu_muc_train,
        val_split_dir=thu_muc_val,
    )

    assert duong_dan.is_file()
    assert len(manifest) == 7
    assert (manifest["role"] == "val_eval").sum() == 2
    bi_loai = manifest[manifest["sequence_id"] == "train_hong"].iloc[0]
    assert not bi_loai["hop_le"]
    assert bi_loai["role"] == ""
    # 4 sequence train hợp lệ -> round(4/3)=1 hiệu chỉnh, 3 huấn luyện.
    assert (manifest["role"] == "utility_calibration").sum() == 1
    assert (manifest["role"] == "utility_train").sum() == 3


def test_load_manifest_bao_loi_khi_chua_sinh(tmp_path: Path) -> None:
    """Đọc manifest chưa tồn tại phải báo lỗi kèm hướng dẫn chạy WI-1.0."""
    with pytest.raises(FileNotFoundError, match="WI-1.0"):
        load_sequence_manifest(tmp_path / "chua_co.csv")


def test_manifest_that_dung_17_8_9_neu_da_sinh() -> None:
    """Trên máy đã chạy WI-1.0 thật: phải đúng 17/8/9 và không có sequence hỏng."""
    try:
        manifest = load_sequence_manifest()
    except FileNotFoundError:
        pytest.skip("Chưa chạy build_sequence_manifest trên dữ liệu thật.")

    dem = manifest["role"].value_counts()
    assert dem.get("utility_train") == UTILITY_TRAIN_SEQUENCE_COUNT
    assert dem.get("utility_calibration") == UTILITY_CALIBRATION_SEQUENCE_COUNT
    assert dem.get("val_eval") == 9
    assert manifest["n_yaml_khong_hop_le"].sum() == 0
