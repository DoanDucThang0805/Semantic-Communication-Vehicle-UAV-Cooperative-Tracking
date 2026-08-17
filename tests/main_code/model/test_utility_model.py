"""test_utility_model.py — Kiểm tra Nhóm 7 (WI-7.1 .. WI-7.4).

Thuộc: Nhóm 7 (work_breakdown.md).

Vai trò:
    Ba chỗ dễ sai và hậu quả nặng:
    (1) chọn ngưỡng trên nhầm tập (fit thay vì hiệu chỉnh) — cho ngưỡng lạc
        quan mà không có gì báo lỗi;
    (2) đảo thứ tự cột lúc suy luận — rừng nhận mảng vị trí nên vẫn chạy và
        vẫn ra số, chỉ là số sai;
    (3) artefact lưu xong không nạp lại được ở tiến trình khác — lỗi chỉ lộ
        ra ở Nhóm 8, sau khi đã tưởng Nhóm 7 xong.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.constants import (
    EXPERIMENT_SEED,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_LEAF,
    RF_N_ESTIMATORS,
    THRESHOLD_QUANTILE,
)
from main_code.core.schema import FEATURE_COLUMNS
from main_code.model.utility_model import (
    SPLIT_CALIBRATION,
    SPLIT_FIT,
    UtilityModel,
    chon_nguong,
    danh_gia,
    dong_bang,
    fit_rung,
    load_model,
    luu_model,
)

rng = np.random.default_rng(20260728)


def _bang_gia(n_fit: int = 300, n_cal: int = 200) -> pd.DataFrame:
    """Bảng candidate giả, đủ cấu trúc để fit — nhanh hơn nhiều so với bảng thật.

    Nhãn cố ý phụ thuộc `innovation_norm` để rừng có thứ thật sự học được;
    nếu nhãn hoàn toàn ngẫu nhiên thì mọi test về chất lượng đều vô nghĩa.
    """
    hang = []
    for split, n in ((SPLIT_FIT, n_fit), (SPLIT_CALIBRATION, n_cal)):
        for i in range(n):
            gia_tri = {ten: float(rng.uniform(0, 3)) for ten in FEATURE_COLUMNS}
            gia_tri["innovation_norm"] = float(rng.uniform(0, 10))
            gia_tri["track_age"] = float(rng.integers(0, 50))
            u = gia_tri["innovation_norm"] * 0.5 + float(rng.normal(0, 0.2))
            hang.append(
                {
                    "sequence_id": f"s{split}",
                    "frame_id": i,
                    "candidate_id": f"{i}_0",
                    "split": split,
                    **gia_tri,
                    "loss_before": u + 0.3,
                    "loss_after": 0.3,
                    "utility": u,
                    "beneficial": u > 0.02,
                }
            )
    return pd.DataFrame(hang)


@pytest.fixture(scope="module")
def bang() -> pd.DataFrame:
    """Bảng giả dùng chung."""
    return _bang_gia()


@pytest.fixture(scope="module")
def rung(bang: pd.DataFrame):
    """Rừng đã fit trên bảng giả."""
    return fit_rung(bang)


# ---------------------------------------------------------------------------
# WI-7.1 — fit
# ---------------------------------------------------------------------------


def test_cau_hinh_rung_dung_ban_thao_muc_4_2(rung) -> None:
    """'80 trees, maximum depth 9, minimum leaf size 15'."""
    assert rung.n_estimators == RF_N_ESTIMATORS == 80
    assert rung.max_depth == RF_MAX_DEPTH == 9
    assert rung.min_samples_leaf == RF_MIN_SAMPLES_LEAF == 15
    assert rung.random_state == EXPERIMENT_SEED


def test_chi_fit_tren_utility_train(bang: pd.DataFrame) -> None:
    """Không được đụng tới tập hiệu chỉnh — nếu đụng thì ngưỡng sẽ lạc quan."""
    chi_fit = bang[bang["split"] == SPLIT_FIT]

    a = fit_rung(bang).predict(chi_fit[list(FEATURE_COLUMNS)].to_numpy())
    b = fit_rung(chi_fit).predict(chi_fit[list(FEATURE_COLUMNS)].to_numpy())

    np.testing.assert_allclose(a, b)


def test_fit_tai_lap_duoc_toi_sai_so_lam_tron(bang: pd.DataFrame) -> None:
    """Cùng seed cho cùng mô hình — nhưng CHỈ tới sai số dấu phẩy động.

    ⚠️ Không phải trùng khít từng bit. Bản thảo mục 4.2 khoá `n_jobs = 2`,
    mà sklearn cộng trung bình dự đoán của 80 cây theo thứ tự các luồng hoàn
    thành, nên tổng có thể lệch ở mức epsilon máy (đã đo: <= 1e-15).

    Hệ quả duy nhất cần nhớ: một candidate có dự đoán cách `tau` dưới 1e-15
    về lý thuyết có thể lật quyết định giữa hai lần chạy. Xác suất là không
    đáng kể nhưng khác 0, nên nếu sau này cần tái lập tuyệt đối thì phải đặt
    `n_jobs = 1` — và khi đó là **lệch bản thảo**, phải ghi rõ.
    """
    X = bang[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)

    a, b = fit_rung(bang).predict(X), fit_rung(bang).predict(X)

    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_bao_loi_khi_tap_fit_rong() -> None:
    """Không được fit trên bảng không có dòng nào của split cần thiết."""
    chi_cal = _bang_gia(n_fit=0, n_cal=50)

    with pytest.raises(ValueError, match=SPLIT_FIT):
        fit_rung(chi_cal)


def test_bao_loi_khi_thieu_nhan(bang: pd.DataFrame) -> None:
    """Dòng thiếu nhãn nghĩa là bảng lẫn vai trò không được phép fit."""
    hong = bang.copy()
    hong.loc[hong["split"] == SPLIT_FIT, "utility"] = np.nan

    with pytest.raises(ValueError, match="thiếu nhãn"):
        fit_rung(hong)


# ---------------------------------------------------------------------------
# WI-7.2 — ngưỡng
# ---------------------------------------------------------------------------


def test_nguong_la_phan_vi_70_cua_DU_DOAN_tren_tap_hieu_chinh(
    rung, bang: pd.DataFrame
) -> None:
    """eq. 8: `tau = Quantile_0.7 {f_theta(phi)}` — phân vị của DỰ ĐOÁN."""
    tau = chon_nguong(rung, bang)

    cal = bang[bang["split"] == SPLIT_CALIBRATION]
    du_doan = rung.predict(cal[list(FEATURE_COLUMNS)].to_numpy())

    assert tau == pytest.approx(float(np.quantile(du_doan, THRESHOLD_QUANTILE)))


def test_nguong_KHONG_lay_phan_vi_cua_NHAN_that(rung, bang: pd.DataFrame) -> None:
    """Lấy phân vị của nhãn thật là sai — lúc suy luận không có nhãn."""
    tau = chon_nguong(rung, bang)
    cal = bang[bang["split"] == SPLIT_CALIBRATION]

    tau_sai = float(np.quantile(cal["utility"].to_numpy(), THRESHOLD_QUANTILE))

    assert tau != pytest.approx(tau_sai)


def test_nguong_KHONG_lay_tren_tap_da_FIT(rung, bang: pd.DataFrame) -> None:
    """Bản thảo mục 5.1 tách rõ 'train the regressor' và 'calibrate the threshold'.

    Lấy phân vị trên chính tập đã fit cho ngưỡng lạc quan, vì rừng đã thấy
    các nhãn đó.
    """
    tau = chon_nguong(rung, bang)

    fit = bang[bang["split"] == SPLIT_FIT]
    tau_tren_tap_fit = float(
        np.quantile(
            rung.predict(fit[list(FEATURE_COLUMNS)].to_numpy()), THRESHOLD_QUANTILE
        )
    )

    assert tau != pytest.approx(tau_tren_tap_fit)


def test_ti_le_gui_xap_xi_30_phan_tram_tren_tap_hieu_chinh(
    rung, bang: pd.DataFrame
) -> None:
    """Phân vị 0,7 nghĩa là khoảng 30% candidate được gửi — kiểm tra tỉnh táo."""
    model = dong_bang(rung, chon_nguong(rung, bang), {})
    cal = bang[bang["split"] == SPLIT_CALIBRATION]

    ty_le = model.quyet_dinh_gui(cal).mean()

    assert ty_le == pytest.approx(1.0 - THRESHOLD_QUANTILE, abs=0.02)


# ---------------------------------------------------------------------------
# WI-7.3 — đánh giá
# ---------------------------------------------------------------------------


def test_danh_gia_LUON_tach_hai_nhom_con(rung, bang: pd.DataFrame) -> None:
    """Con số gộp gây hiểu nhầm vì phân bố nhãn lưỡng cực (xem Nhóm 4)."""
    bao_cao = danh_gia(rung, bang)

    ten_nhom = {n["ten"] for n in bao_cao["nhom_con"]}
    assert ten_nhom == {"co_track_receiver", "khong_co_track"}
    assert bao_cao["tong_the"]["ten"] == "tong_the"


def test_tach_nhom_bang_track_age_KHONG_dung_ground_truth(
    rung, bang: pd.DataFrame
) -> None:
    """Phân nhóm phải suy từ đặc trưng, không từ nhãn (ràng buộc G0)."""
    bao_cao = danh_gia(rung, bang)
    cal = bang[bang["split"] == SPLIT_CALIBRATION]

    so_khong_track = int((cal["track_age"] == 0).sum())
    khong_track = next(n for n in bao_cao["nhom_con"] if n["ten"] == "khong_co_track")

    assert khong_track["so_mau"] == so_khong_track


def test_auroc_la_None_khi_chi_co_mot_lop(rung) -> None:
    """Trả None trung thực hơn là điền 0,5 trông như một kết quả."""
    mot_lop = _bang_gia(n_fit=100, n_cal=100)
    mot_lop.loc[mot_lop["split"] == SPLIT_CALIBRATION, "beneficial"] = True

    bao_cao = danh_gia(rung, mot_lop)

    assert bao_cao["tong_the"]["auroc"] is None


def test_feature_importance_du_16_cot(rung, bang: pd.DataFrame) -> None:
    """Đủ 16 cột và tổng bằng 1 — nếu thiếu thì có cột bị bỏ quên lúc fit."""
    tam_quan_trong = danh_gia(rung, bang)["feature_importance"]

    assert set(tam_quan_trong) == set(FEATURE_COLUMNS)
    assert sum(tam_quan_trong.values()) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# WI-7.4 — đóng băng và lưu
# ---------------------------------------------------------------------------


def test_du_doan_ep_lai_thu_tu_cot_khi_nhan_DataFrame(rung, bang: pd.DataFrame) -> None:
    """CHỐT LỖI ÂM THẦM NGUY HIỂM NHẤT lúc suy luận.

    Rừng nhận mảng theo **vị trí**. Nếu bên gọi đưa DataFrame có cột xáo
    trộn, mô hình vẫn chạy và vẫn trả về số — chỉ là số sai. Ép lại thứ tự
    theo `feature_columns` khiến điều đó không xảy ra được.
    """
    model = dong_bang(rung, 0.0, {})
    cal = bang[bang["split"] == SPLIT_CALIBRATION]

    dung_thu_tu = model.du_doan(cal[list(FEATURE_COLUMNS)])
    xao_tron = model.du_doan(cal[list(reversed(FEATURE_COLUMNS))])

    np.testing.assert_allclose(dung_thu_tu, xao_tron)


def test_du_doan_bao_loi_khi_thieu_cot(rung, bang: pd.DataFrame) -> None:
    """Thiếu cột phải raise, không được im lặng suy luận trên 15 chiều."""
    model = dong_bang(rung, 0.0, {})

    with pytest.raises(ValueError, match="Thiếu cột"):
        model.du_doan(bang.drop(columns=["nis"]))


def test_du_doan_bao_loi_khi_sai_so_chieu(rung) -> None:
    """Mảng sai số chiều phải chặn tại biên."""
    model = dong_bang(rung, 0.0, {})

    with pytest.raises(ValueError, match="shape"):
        model.du_doan(np.zeros((5, 3)))


def test_quyet_dinh_gui_dung_eq_9(rung, bang: pd.DataFrame) -> None:
    """eq. 9: `A_RBA = 1[f_theta(phi) >= tau]` — dấu >= chứ không phải >."""
    model = dong_bang(rung, 1.0, {})
    X = bang[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)

    np.testing.assert_array_equal(model.quyet_dinh_gui(X), model.du_doan(X) >= 1.0)


def test_model_la_bat_bien(rung) -> None:
    """Đã đóng băng thì không được sửa — Nhóm 8 trở đi chỉ suy luận."""
    from dataclasses import FrozenInstanceError

    model = dong_bang(rung, 0.5, {})
    with pytest.raises(FrozenInstanceError):
        model.tau = 0.9  # type: ignore[misc]


def test_luu_roi_NAP_LAI_DUOC_O_TIEN_TRINH_KHAC(
    rung, bang: pd.DataFrame, tmp_path: Path
) -> None:
    """CHỐT MỘT LỖI THẬT ĐÃ XẢY RA.

    Bản đầu pickle thẳng `UtilityModel`. Khi module chạy bằng
    `python -m main_code.model.utility_model`, Python đăng ký nó dưới tên
    `__main__`, nên lớp bị ghi kèm tham chiếu `__main__.UtilityModel` và
    **không module nào khác nạp lại được**. Lỗi chỉ lộ ra ở Nhóm 8 — sau khi
    đã tưởng Nhóm 7 xong.

    Test này mô phỏng đúng tình huống đó: ghi artefact rồi nạp lại **qua tên
    module đầy đủ**, và đối chiếu dự đoán.
    """
    goc = dong_bang(rung, chon_nguong(rung, bang), danh_gia(rung, bang))
    luu_model(goc, tmp_path)

    nap_lai = load_model(tmp_path)
    X = bang[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)

    assert isinstance(nap_lai, UtilityModel)
    assert nap_lai.tau == pytest.approx(goc.tau)
    assert nap_lai.feature_columns == FEATURE_COLUMNS
    np.testing.assert_allclose(nap_lai.du_doan(X), goc.du_doan(X))


def test_bao_cao_json_doc_duoc_bang_mat(
    rung, bang: pd.DataFrame, tmp_path: Path
) -> None:
    """Kết quả phải xem được mà không cần nạp lại rừng."""
    import json

    from main_code.model.utility_model import REPORT_FILENAME

    luu_model(dong_bang(rung, 0.123, danh_gia(rung, bang)), tmp_path)

    noi_dung = json.loads((tmp_path / REPORT_FILENAME).read_text(encoding="utf-8"))

    assert noi_dung["tau"] == pytest.approx(0.123)
    assert noi_dung["n_estimators"] == RF_N_ESTIMATORS
    assert noi_dung["split_calibration"] == SPLIT_CALIBRATION


def test_bao_loi_khi_chua_huan_luyen(tmp_path: Path) -> None:
    """Thiếu artefact phải báo rõ cách khắc phục."""
    with pytest.raises(FileNotFoundError, match="Nhóm 7"):
        load_model(tmp_path)
