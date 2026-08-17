"""test_candidate_dataset.py — Kiểm tra WI-6.1 và WI-6.2.

Thuộc: Nhóm 6 (work_breakdown.md).

Vai trò:
    WI-6.1 là nơi ba bất biến của cả dự án được cưỡng chế, và không tầng nào
    khác cưỡng chế thay được:

    1. Cùng một `Measurement` dùng cho cả đặc trưng lẫn nhãn.
    2. Bước tính nhãn không sửa tracker thật.
    3. Nhãn chỉ tồn tại ở vai trò split được phép.

    WI-6.2 kiểm lại trên **dữ liệu** đã ghi, thay vì kiểm mã nguồn — vì một
    lỗi ghi bảng lọt qua mọi phép kiểm ở tầng mã.

    Test chạy trên **một sequence thật** thay vì dữ liệu bịa: bảng candidate
    là sản phẩm của sáu nhóm ghép lại, dựng dữ liệu giả đủ thật để có ý
    nghĩa thì tốn công hơn và vẫn kém tin cậy hơn.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.channel.channel_scenario import ChannelScenario, kich_ban_mac_dinh
from main_code.core.schema import FEATURE_COLUMNS
from main_code.data.agent_state import AgentStateReader
from main_code.data.data_loader import DetectionCache
from main_code.data.gt_extractor import load_ground_truth
from main_code.dataset.candidate_dataset import (
    DATASET_COLUMNS,
    LABEL_COLUMNS,
    duyet_mot_sequence,
)
from main_code.dataset.g0_audit import (
    audit_bang_candidate,
    kiem_tra_du_16_dac_trung,
    kiem_tra_khong_co_cot_cam,
    kiem_tra_nhan_dung_pham_vi,
    kiem_tra_split_khong_chong_lan,
)


@pytest.fixture(scope="module")
def cache() -> DetectionCache:
    """Cache detector dùng chung cho cả module test."""
    return DetectionCache()


def _sequence_dau_tien(cache: DetectionCache, role: str) -> str:
    """Lấy sequence đầu tiên của một vai trò, để test chạy nhanh."""
    for sid, r in cache.danh_sach_sequence():
        if r == role:
            return sid
    pytest.skip(f"Không có sequence nào thuộc vai trò '{role}'.")


def _duyet(cache: DetectionCache, sequence_id: str, role: str, **kwargs) -> list:
    """Chạy `duyet_mot_sequence` với phụ thuộc thật."""
    gt_theo_frame: dict[int, np.ndarray] = {}
    if role in ("utility_train", "utility_calibration"):
        gt = load_ground_truth()
        gt = gt[gt["sequence_id"] == sequence_id]
        gt_theo_frame = {
            int(f): sub[["x", "y"]].to_numpy(dtype=np.float64)
            for f, sub in gt.groupby("frame_id")
        }
    return list(
        duyet_mot_sequence(
            sequence_id=sequence_id,
            role=role,
            cache=cache,
            gt_theo_frame=gt_theo_frame,
            doc_trang_thai=AgentStateReader(),
            scenario=kwargs.get("scenario", kich_ban_mac_dinh()),
        )
    )


# ---------------------------------------------------------------------------
# WI-6.1 — vòng lặp chính
# ---------------------------------------------------------------------------


def test_sinh_hang_cho_sequence_that(cache: DetectionCache) -> None:
    """Chạy được đầu-cuối trên dữ liệu thật và sinh ra hàng hợp lệ."""
    sid = _sequence_dau_tien(cache, "utility_train")

    hang = _duyet(cache, sid, "utility_train")

    assert len(hang) > 0
    assert all(h.sequence_id == sid for h in hang)
    assert all(h.split == "utility_train" for h in hang)


def test_frame_id_tang_dan_khong_nhay_lung_tung(cache: DetectionCache) -> None:
    """Thứ tự thời gian là bắt buộc — tracker phụ thuộc trạng thái frame trước."""
    sid = _sequence_dau_tien(cache, "utility_train")

    ids = [h.frame_id for h in _duyet(cache, sid, "utility_train")]

    assert ids == sorted(ids)


def test_candidate_id_duy_nhat_trong_mot_sequence(cache: DetectionCache) -> None:
    """Trùng `candidate_id` sẽ khiến không truy ngược được hàng nào từ đâu ra."""
    sid = _sequence_dau_tien(cache, "utility_train")

    ids = [h.candidate_id for h in _duyet(cache, sid, "utility_train")]

    assert len(ids) == len(set(ids))


def test_moi_dac_trung_deu_huu_han_tren_du_lieu_that(cache: DetectionCache) -> None:
    """NaN/inf sẽ làm Random Forest hỏng mà không báo lỗi rõ ràng."""
    sid = _sequence_dau_tien(cache, "utility_train")

    for h in _duyet(cache, sid, "utility_train"):
        mang = h.features.to_array()
        assert np.all(np.isfinite(mang)), f"{h.candidate_id}: {mang}"


def test_BAT_BIEN_3_val_eval_KHONG_co_nhan(cache: DetectionCache) -> None:
    """Ràng buộc G0: vai trò đánh giá không được chạm ground truth.

    Bốn trường nhãn phải là **None**, không phải 0,0 — 0,0 là giá trị
    utility hợp lệ thật (candidate không khớp GT).
    """
    sid = _sequence_dau_tien(cache, "val_eval")

    hang = _duyet(cache, sid, "val_eval")

    assert len(hang) > 0
    for h in hang:
        assert h.loss_before is None
        assert h.loss_after is None
        assert h.utility is None
        assert h.beneficial is None


def test_vai_tro_huan_luyen_thi_LUON_co_nhan(cache: DetectionCache) -> None:
    """Chiều ngược lại: thiếu nhãn nghĩa là bước tính nhãn bị bỏ sót."""
    sid = _sequence_dau_tien(cache, "utility_train")

    hang = _duyet(cache, sid, "utility_train")

    assert all(h.utility is not None for h in hang)
    assert all(h.beneficial is not None for h in hang)


def test_BAT_BIEN_1_nhan_va_dac_trung_noi_ve_CUNG_MOT_quan_sat(
    cache: DetectionCache,
) -> None:
    """Đặc trưng và nhãn phải dựng từ cùng một `Measurement`.

    Kiểm gián tiếp nhưng chặt: `candidate_sigma_pos` (feature 9) suy từ
    `measurement.confidence`, còn nhãn chỉ tính được khi
    `measurement.z[:2]` khớp một object GT. Nếu hai bên dùng hai
    `Measurement` khác nhau thì sẽ tồn tại hàng có `innovation_norm` nhỏ
    (candidate sát track) mà `loss_before` lại đúng bằng miss penalty 10 m —
    một tổ hợp bất khả thi khi dùng chung.
    """
    sid = _sequence_dau_tien(cache, "utility_train")

    for h in _duyet(cache, sid, "utility_train"):
        if h.loss_before == pytest.approx(10.0) and h.utility != 0.0:
            # Miss penalty chỉ được dùng khi KHÔNG có track, mà khi không có
            # track thì innovation phải vượt gate 5 m.
            assert h.features.innovation_norm > 5.0, (
                f"{h.candidate_id}: dùng miss penalty nhưng innovation chỉ "
                f"{h.features.innovation_norm:.2f} m — hai nhánh đang nhìn "
                "hai quan sát khác nhau."
            )


def test_BAT_BIEN_2_ket_qua_TAT_DINH_qua_nhieu_lan_chay(
    cache: DetectionCache,
) -> None:
    """Nếu bước tính nhãn làm bẩn tracker thật, lần chạy sau sẽ khác lần trước.

    Đây cũng là điều kiện để bảng candidate tái lập được.
    """
    sid = _sequence_dau_tien(cache, "utility_train")

    a = _duyet(cache, sid, "utility_train")
    b = _duyet(cache, sid, "utility_train")

    assert len(a) == len(b)
    for ha, hb in zip(a, b, strict=True):
        np.testing.assert_array_equal(ha.features.to_array(), hb.features.to_array())
        assert ha.utility == hb.utility


def test_kich_ban_kenh_chi_lan_vao_4_cot_cuoi(cache: DetectionCache) -> None:
    """Đổi kênh không được làm đổi niềm tin bên nhận hay nhãn."""
    sid = _sequence_dau_tien(cache, "utility_train")

    mac_dinh = _duyet(cache, sid, "utility_train")
    kenh_xau = _duyet(
        cache,
        sid,
        "utility_train",
        scenario=ChannelScenario(snr_db=3.0, p_loss=0.3, delay_ms=500.0),
    )

    for a, b in zip(mac_dinh, kenh_xau, strict=True):
        np.testing.assert_array_equal(
            a.features.to_array()[:12], b.features.to_array()[:12]
        )
        assert a.utility == b.utility
        assert b.features.p_loss == pytest.approx(0.3)


def test_khong_nap_ground_truth_cho_vai_tro_khong_duoc_phep(
    cache: DetectionCache,
) -> None:
    """Không có dữ liệu thì không có đường rò rỉ.

    Truyền bảng GT RỖNG cho `val_eval` vẫn phải chạy trơn tru — chứng minh
    nhánh đó không hề chạm tới ground truth.
    """
    sid = _sequence_dau_tien(cache, "val_eval")

    hang = list(
        duyet_mot_sequence(
            sequence_id=sid,
            role="val_eval",
            cache=cache,
            gt_theo_frame={},  # cố ý rỗng
            doc_trang_thai=AgentStateReader(),
            scenario=kich_ban_mac_dinh(),
        )
    )

    assert len(hang) > 0
    assert all(h.utility is None for h in hang)


def test_thu_tu_cot_bang_dung_metadata_feature_nhan() -> None:
    """24 cột = 4 metadata + 16 đặc trưng + 4 nhãn, đúng thứ tự."""
    assert len(DATASET_COLUMNS) == 24
    assert DATASET_COLUMNS[4:20] == FEATURE_COLUMNS
    assert DATASET_COLUMNS[20:] == LABEL_COLUMNS


# ---------------------------------------------------------------------------
# WI-6.2 — audit G0 trên bảng
# ---------------------------------------------------------------------------


def _bang_toi_thieu(split: str = "utility_train") -> pd.DataFrame:
    """Bảng hợp lệ tối thiểu để test từng phép kiểm."""
    ban_ghi = {
        "sequence_id": "s1",
        "frame_id": 0,
        "candidate_id": "0_0",
        "split": split,
    }
    ban_ghi.update({ten: 1.0 for ten in FEATURE_COLUMNS})
    co_nhan = split in ("utility_train", "utility_calibration")
    ban_ghi.update(
        {
            "loss_before": 1.0 if co_nhan else None,
            "loss_after": 0.5 if co_nhan else None,
            "utility": 0.5 if co_nhan else None,
            "beneficial": True if co_nhan else None,
        }
    )
    return pd.DataFrame([ban_ghi], columns=list(DATASET_COLUMNS))


def test_audit_chap_nhan_bang_hop_le() -> None:
    """Bảng đúng chuẩn phải đi qua cả bốn phép kiểm."""
    thong_ke = audit_bang_candidate(_bang_toi_thieu())

    assert thong_ke["so_hang_tong"] == 1
    assert thong_ke["so_hang_co_nhan"] == 1


def test_audit_KHONG_cam_4_cot_nhan_ton_tai_trong_bang() -> None:
    """CHỐT một chỗ đã suýt cài sai.

    `FORBIDDEN_FEATURE_COLUMNS` là danh sách cột không được làm **đặc
    trưng**, không phải cột bị cấm khỏi bảng. Bốn cột nhãn nằm trong danh
    sách đó nhưng BẮT BUỘC phải có mặt — nếu không thì không còn gì để fit.
    """
    bang = _bang_toi_thieu()

    kiem_tra_khong_co_cot_cam(bang)  # không được raise

    assert set(LABEL_COLUMNS).issubset(bang.columns)


def test_audit_chan_cot_ground_truth_tho() -> None:
    """Cột GT thô thì không có lý do gì tồn tại, kể cả làm nhãn."""
    bang = _bang_toi_thieu()
    bang["ground_truth_x"] = 1.0

    with pytest.raises(ValueError, match="ground truth thô"):
        kiem_tra_khong_co_cot_cam(bang)


def test_audit_chan_thu_tu_cot_dac_trung_bi_dao() -> None:
    """Random Forest nhận mảng vị trí — đảo cột là học sai hoàn toàn."""
    bang = _bang_toi_thieu()
    cot = list(bang.columns)
    cot[4], cot[5] = cot[5], cot[4]

    with pytest.raises(ValueError, match="Tập/thứ tự cột feature"):
        kiem_tra_du_16_dac_trung(bang[cot])


def test_audit_chan_thieu_cot_dac_trung() -> None:
    """Thiếu cột thì vector không còn 16 chiều."""
    bang = _bang_toi_thieu().drop(columns=["nis"])

    with pytest.raises(ValueError):
        kiem_tra_du_16_dac_trung(bang)


def test_audit_chan_sequence_o_hai_split() -> None:
    """Rò rỉ split kiểm lại lần nữa trên dữ liệu, không chỉ trên manifest."""
    a = _bang_toi_thieu("utility_train")
    b = _bang_toi_thieu("utility_calibration")
    bang = pd.concat([a, b], ignore_index=True)  # cùng sequence_id "s1"

    with pytest.raises(ValueError, match="nhiều vai trò"):
        kiem_tra_split_khong_chong_lan(bang)


def test_audit_chan_val_eval_bi_gan_nhan() -> None:
    """Nhãn ở vai trò đánh giá nghĩa là ground truth đã bị đọc sai chỗ."""
    bang = _bang_toi_thieu("val_eval")
    bang.loc[0, "utility"] = 0.5

    with pytest.raises(ValueError, match="KHÔNG được phép có nhãn"):
        kiem_tra_nhan_dung_pham_vi(bang)


def test_audit_chan_vai_tro_huan_luyen_bi_thieu_nhan() -> None:
    """Chiều ngược lại cũng phải bắt được."""
    bang = _bang_toi_thieu("utility_train")
    bang[list(LABEL_COLUMNS)] = None

    with pytest.raises(ValueError, match="bị bỏ sót"):
        kiem_tra_nhan_dung_pham_vi(bang)


def test_cot_beneficial_dung_kieu_bool_co_ho_tro_thieu() -> None:
    """`beneficial` phải là dtype `boolean` (nullable), không phải `object`.

    Trộn bool với None làm pandas suy ra `object`: chạy chậm, và hành vi với
    giá trị thiếu phụ thuộc phiên bản pandas. Ép `boolean` khiến "chưa tính"
    là `pd.NA` tường minh.
    """
    from main_code.dataset.candidate_dataset import load_candidate_dataset

    df = load_candidate_dataset()

    assert str(df["beneficial"].dtype) == "boolean"
    assert df[df["split"] == "val_eval"]["beneficial"].isna().all()


def test_bang_da_ghi_van_qua_duoc_audit_G0() -> None:
    """Kiểm trên FILE thật, không chỉ trên bảng trong bộ nhớ.

    Vòng ghi-đọc Parquet có thể đổi kiểu cột hoặc thứ tự; audit phải chạy
    trên đúng thứ mà Nhóm 7 sẽ đọc.
    """
    from main_code.dataset.candidate_dataset import load_candidate_dataset

    df = load_candidate_dataset()
    thong_ke = audit_bang_candidate(df)

    assert list(df.columns) == list(DATASET_COLUMNS)
    assert thong_ke["so_hang_tong"] == len(df)
    assert thong_ke["so_hang_co_nhan"] == int(df["utility"].notna().sum())
