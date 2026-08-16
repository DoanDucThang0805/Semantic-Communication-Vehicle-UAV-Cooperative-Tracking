"""test_paths.py — Kiểm tra core/paths.py (Nhóm 0).

Thuộc: Nhóm 0 (work_breakdown.md).

Vai trò:
    Xác nhận các hằng số bố cục trỏ đúng chỗ, các hàm dựng đường dẫn theo
    đúng bố cục V2U4Real (Ouster-only), và các hàm resolve_* báo lỗi rõ
    ràng tại biên thay vì đoán mò.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core import paths


def test_project_root_tro_dung_goc_du_an() -> None:
    """PROJECT_ROOT phải là thư mục chứa src/, V2U4Real/ và data/."""
    assert (paths.PROJECT_ROOT / "src" / "main_code").is_dir()
    assert paths.PROJECT_ROOT.name == "rba_v2u_resource_v2"


def test_duong_dan_split_dung_ten_thu_muc_vat_ly() -> None:
    """3 split phải trỏ đúng data/v2u4real_dataset/{train,val,test}."""
    assert paths.TRAIN_SPLIT_DIR == paths.DATASET_ROOT / "train"
    assert paths.VAL_SPLIT_DIR == paths.DATASET_ROOT / "val"
    assert paths.TEST_SPLIT_DIR == paths.DATASET_ROOT / "test"


def test_sequence_lidar_dir_dung_bo_cuc_ouster() -> None:
    """Đường dẫn point cloud phải là <sequence>/<agent>/ouster (Ouster-only)."""
    sequence_dir = Path("/tmp/seq_x")
    assert paths.sequence_lidar_dir(sequence_dir, 1) == sequence_dir / "1" / "ouster"
    assert paths.sequence_lidar_dir(sequence_dir, 2) == sequence_dir / "2" / "ouster"


def test_sequence_yaml_dir_dung_bo_cuc_ouster() -> None:
    """Đường dẫn YAML phải là <sequence>/<agent>/yaml/ouster."""
    sequence_dir = Path("/tmp/seq_x")
    ket_qua = paths.sequence_yaml_dir(sequence_dir, 2)
    assert ket_qua == sequence_dir / "2" / "yaml" / "ouster"


def test_split_dir_for_role_anh_xa_dung_vai_tro() -> None:
    """utility_train/utility_calibration cùng trỏ vào `train`; val_eval trỏ `val`."""
    assert paths.split_dir_for_role("utility_train") == paths.TRAIN_SPLIT_DIR
    assert paths.split_dir_for_role("utility_calibration") == paths.TRAIN_SPLIT_DIR
    assert paths.split_dir_for_role("val_eval") == paths.VAL_SPLIT_DIR
    assert paths.split_dir_for_role("test") == paths.TEST_SPLIT_DIR


def test_split_dir_for_role_bao_loi_voi_vai_tro_la() -> None:
    """Vai trò không hợp lệ phải raise ValueError, không trả bừa thư mục."""
    with pytest.raises(ValueError, match="không hợp lệ"):
        paths.split_dir_for_role("train")


def test_resolve_checkpoint_dir_tim_duoc_thu_muc_that() -> None:
    """Trên máy hiện tại phải tìm được đúng thư mục chứa net_epoch*.pth."""
    thu_muc = paths.resolve_detector_checkpoint_dir()
    assert thu_muc.is_dir()
    assert list(thu_muc.glob("*epoch*.pth"))


def test_resolve_checkpoint_dir_bao_loi_khi_khong_co_trong_so(tmp_path: Path) -> None:
    """Thư mục gốc rỗng phải raise FileNotFoundError (biên hệ thống)."""
    with pytest.raises(FileNotFoundError, match="epoch"):
        paths.resolve_detector_checkpoint_dir(tmp_path)


def test_resolve_checkpoint_dir_bao_loi_khi_co_nhieu_ung_vien(tmp_path: Path) -> None:
    """Nhiều thư mục checkpoint phải raise ValueError thay vì tự chọn một cái."""
    for ten in ("ban_a", "ban_b"):
        thu_muc_con = tmp_path / ten
        thu_muc_con.mkdir()
        (thu_muc_con / "net_epoch1.pth").write_bytes(b"")
    with pytest.raises(ValueError, match="2 thư mục checkpoint"):
        paths.resolve_detector_checkpoint_dir(tmp_path)


def test_resolve_config_path_uu_tien_config_yaml(tmp_path: Path) -> None:
    """Có `config.yaml` thì phải chọn nó, kể cả khi còn file .yaml khác."""
    (tmp_path / "config.yaml").write_text("a: 1", encoding="utf-8")
    (tmp_path / "point_pillar_late_fusion.yaml").write_text("b: 2", encoding="utf-8")
    assert paths.resolve_model_config_path(tmp_path) == tmp_path / "config.yaml"


def test_resolve_config_path_chap_nhan_ten_khac_neu_duy_nhat(tmp_path: Path) -> None:
    """Không có `config.yaml` nhưng có đúng 1 file .yaml thì dùng file đó.

    Đây chính là tình huống của checkpoint tải từ model zoo
    (point_pillar_late_fusion.yaml) — nhờ vậy không phải nhân bản file.
    """
    duong_dan = tmp_path / "point_pillar_late_fusion.yaml"
    duong_dan.write_text("b: 2", encoding="utf-8")
    assert paths.resolve_model_config_path(tmp_path) == duong_dan


def test_resolve_config_path_bao_loi_khi_nhap_nhang(tmp_path: Path) -> None:
    """Nhiều .yaml mà không có config.yaml thì phải raise, không đoán mò."""
    (tmp_path / "a.yaml").write_text("a: 1", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("b: 2", encoding="utf-8")
    with pytest.raises(ValueError, match="2 file .yaml"):
        paths.resolve_model_config_path(tmp_path)


def test_resolve_config_path_bao_loi_khi_khong_co_yaml(tmp_path: Path) -> None:
    """Thư mục không có .yaml nào phải raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="không có file cấu hình"):
        paths.resolve_model_config_path(tmp_path)
