"""test_run_signature.py — Kiểm tra WI-6.0 (khoá protocol trước khi build).

Thuộc: Nhóm 6 (work_breakdown.md).

Vai trò:
    Chữ ký tồn tại để biến một lỗi **thầm lặng** thành một quyết định tường
    minh: đổi tham số rồi chạy lại mà vẫn dùng bảng cũ. Vì vậy test quan
    trọng nhất ở đây là "đổi bất kỳ hằng số nào cũng phải làm chữ ký đổi
    theo" — nếu một hằng số bị quên khỏi danh sách, test đó sẽ đỏ.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core import constants
from main_code.core.schema import UTILITY_TRAINING_SPLITS
from main_code.dataset.run_signature import (
    SIGNATURE_FILENAME,
    THAM_SO_ANH_HUONG_BANG,
    co_the_resume,
    doc_chu_ky,
    ghi_chu_ky,
    kiem_tra_khong_ro_ri_split,
    kiem_tra_split_hop_le_de_tinh_nhan,
    tinh_chu_ky,
)


def _manifest(cap: list[tuple[str, str]]) -> pd.DataFrame:
    """Dựng manifest tối thiểu từ danh sách (sequence_id, role)."""
    return pd.DataFrame(cap, columns=["sequence_id", "role"])


# ---------------------------------------------------------------------------
# Bước 1 — chặn rò rỉ split
# ---------------------------------------------------------------------------


def test_manifest_hop_le_dem_dung_so_sequence_moi_vai_tro() -> None:
    """Trường hợp bình thường phải trả về thống kê đúng."""
    m = _manifest([("a", "utility_train"), ("b", "utility_train"), ("c", "val_eval")])

    assert kiem_tra_khong_ro_ri_split(m) == {"utility_train": 2, "val_eval": 1}


def test_chan_sequence_xuat_hien_o_hai_vai_tro() -> None:
    """RÒ RỈ NGHIÊM TRỌNG: ngưỡng sẽ được hiệu chỉnh trên chính dữ liệu đã fit."""
    m = _manifest([("a", "utility_train"), ("a", "utility_calibration")])

    with pytest.raises(ValueError, match="rò rỉ"):
        kiem_tra_khong_ro_ri_split(m)


def test_chan_vai_tro_khong_hop_le() -> None:
    """Vai trò lạ nghĩa là manifest hỏng — không được đoán ý."""
    m = _manifest([("a", "train")])  # tên thư mục, không phải vai trò logic

    with pytest.raises(ValueError, match="vai trò không hợp lệ"):
        kiem_tra_khong_ro_ri_split(m)


def test_manifest_that_khong_co_ro_ri() -> None:
    """Manifest thật của dự án phải sạch: 17 + 8 + 9 = 34 sequence."""
    thong_ke = kiem_tra_khong_ro_ri_split()

    assert thong_ke == {"utility_train": 17, "utility_calibration": 8, "val_eval": 9}
    assert sum(thong_ke.values()) == 34


# ---------------------------------------------------------------------------
# Bước 2 — chữ ký
# ---------------------------------------------------------------------------


def test_chu_ky_on_dinh_giua_hai_lan_goi() -> None:
    """Cùng cấu hình phải cho cùng chữ ký, nếu không resume vô dụng."""
    assert tinh_chu_ky().digest == tinh_chu_ky().digest


def test_chu_ky_khong_phu_thuoc_thu_tu_dong_manifest() -> None:
    """Sắp lại thứ tự dòng không được làm đổi chữ ký."""
    xuoi = _manifest([("a", "utility_train"), ("b", "val_eval")])
    nguoc = _manifest([("b", "val_eval"), ("a", "utility_train")])

    assert tinh_chu_ky(xuoi).digest == tinh_chu_ky(nguoc).digest


def test_doi_manifest_thi_doi_chu_ky() -> None:
    """Đổi vai trò của một sequence là đổi hẳn tập dữ liệu."""
    a = tinh_chu_ky(_manifest([("s", "utility_train")]))
    b = tinh_chu_ky(_manifest([("s", "utility_calibration")]))

    assert a.digest != b.digest
    assert a.manifest_digest != b.manifest_digest


@pytest.mark.parametrize("ten_tham_so", THAM_SO_ANH_HUONG_BANG)
def test_doi_BAT_KY_tham_so_nao_cung_doi_chu_ky(
    ten_tham_so: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CHỐT QUAN TRỌNG NHẤT: không hằng số nào được lọt khỏi chữ ký.

    Nếu ai đó thêm một hằng số ảnh hưởng tới bảng mà quên đưa vào
    `THAM_SO_ANH_HUONG_BANG`, việc đổi nó sẽ **không** làm chữ ký đổi, và
    một bảng cũ sẽ được dùng tiếp trong im lặng.
    """
    m = _manifest([("s", "utility_train")])
    goc = tinh_chu_ky(m).digest

    cu = getattr(constants, ten_tham_so)
    moi = cu + 1 if isinstance(cu, (int, float)) else f"{cu}_khac"
    monkeypatch.setattr(constants, ten_tham_so, moi)

    assert tinh_chu_ky(m).digest != goc, f"Chữ ký bỏ sót '{ten_tham_so}'"


def test_chu_ky_tach_duoc_nguyen_nhan_khong_khop() -> None:
    """`manifest_digest` riêng để biết là đổi dữ liệu hay đổi tham số."""
    m = _manifest([("s", "utility_train")])
    ck = tinh_chu_ky(m)

    assert ck.manifest_digest != ck.digest
    assert len(ck.tham_so) == len(THAM_SO_ANH_HUONG_BANG)


def test_khong_tinh_duoc_chu_ky_cua_cau_hinh_da_hong() -> None:
    """Manifest rò rỉ thì không được phép có chữ ký hợp lệ."""
    with pytest.raises(ValueError, match="rò rỉ"):
        tinh_chu_ky(_manifest([("a", "utility_train"), ("a", "val_eval")]))


# ---------------------------------------------------------------------------
# Bước 3 — resume
# ---------------------------------------------------------------------------


def test_ghi_roi_doc_lai_duoc_nguyen_ven(tmp_path: Path) -> None:
    """Vòng ghi-đọc phải bảo toàn cả ba trường."""
    ck = tinh_chu_ky(_manifest([("s", "utility_train")]))

    ghi_chu_ky(ck, tmp_path)
    doc_lai = doc_chu_ky(tmp_path)

    assert doc_lai is not None
    assert doc_lai.digest == ck.digest
    assert doc_lai.manifest_digest == ck.manifest_digest
    assert doc_lai.tham_so == ck.tham_so


def test_chua_tung_chay_thi_khong_resume(tmp_path: Path) -> None:
    """Không có file cũ thì phải build lại, không được đoán."""
    ck = tinh_chu_ky(_manifest([("s", "utility_train")]))

    assert doc_chu_ky(tmp_path) is None
    assert co_the_resume(ck, tmp_path) is False


def test_chu_ky_khop_thi_resume_duoc(tmp_path: Path) -> None:
    """Cấu hình không đổi thì được dùng lại bảng cũ."""
    ck = tinh_chu_ky(_manifest([("s", "utility_train")]))
    ghi_chu_ky(ck, tmp_path)

    assert co_the_resume(ck, tmp_path) is True


def test_chu_ky_khac_thi_KHONG_resume(tmp_path: Path) -> None:
    """Đổi dù chỉ một tham số cũng phải build lại TOÀN BỘ.

    Cố ý không có chế độ 'build bù phần thiếu': trộn bảng cũ với tham số mới
    tạo ra một tập dữ liệu không ứng với bất kỳ cấu hình nào.
    """
    cu = tinh_chu_ky(_manifest([("s", "utility_train")]))
    ghi_chu_ky(cu, tmp_path)
    moi = tinh_chu_ky(_manifest([("s", "utility_calibration")]))

    assert co_the_resume(moi, tmp_path) is False


def test_file_chu_ky_doc_duoc_bang_mat(tmp_path: Path) -> None:
    """JSON phải chứa giá trị tường minh, không chỉ hash — để chẩn đoán."""
    ghi_chu_ky(tinh_chu_ky(_manifest([("s", "utility_train")])), tmp_path)

    noi_dung = json.loads((tmp_path / SIGNATURE_FILENAME).read_text(encoding="utf-8"))

    assert noi_dung["tham_so"]["MISS_PENALTY_METERS"] == 10.0
    assert noi_dung["tham_so"]["INNOVATION_NORM_BOUND"] == 50.0
    assert "digest" in noi_dung and "manifest_digest" in noi_dung


def test_ghi_khong_de_lai_file_tam(tmp_path: Path) -> None:
    """Ghi nguyên tử: không còn `.tmp` sau khi xong."""
    ghi_chu_ky(tinh_chu_ky(_manifest([("s", "utility_train")])), tmp_path)

    assert list(tmp_path.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# Canh giữ G0 ở tầng orchestration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("role", "duoc_phep"),
    [
        ("utility_train", True),
        ("utility_calibration", True),
        ("val_eval", False),
        ("test", False),
    ],
)
def test_chi_hai_vai_tro_duoc_tinh_nhan(role: str, duoc_phep: bool) -> None:
    """Bản thảo mục 4.2: nhãn chỉ tính 'during utility-model construction only'."""
    assert kiem_tra_split_hop_le_de_tinh_nhan(role) is duoc_phep
    assert (role in UTILITY_TRAINING_SPLITS) is duoc_phep
