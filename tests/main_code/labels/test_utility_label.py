"""test_utility_label.py — Kiểm tra Nhóm 4 (WI-4.1 .. WI-4.6).

Thuộc: Nhóm 4 (work_breakdown.md).

Vai trò:
    Nhãn utility là biến mục tiêu của cả bài. Nếu nó sai, mô hình - ngưỡng -
    AMOTA - ablation đều vô nghĩa mà **không phép kiểm nào ở tầng trên phát
    hiện được**. Vì vậy test ở đây phải chốt cả ba tình huống biên, tính
    thuần của cập nhật giả định, và ranh giới G0.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.constants import (
    BENEFICIAL_THRESHOLD_METERS,
    INNOVATION_NORM_BOUND,
    MISS_PENALTY_METERS,
    NEVER_RECEIVED_EXTERNAL_UPDATE,
)
from main_code.labels.gt_matching import khop_candidate_voi_gt
from main_code.labels.utility_label import (
    cap_nhat_gia_dinh,
    tinh_utility,
    ton_that_sau_cap_nhat,
    ton_that_truoc_cap_nhat,
)
from main_code.tracking.measurement import tao_do_luong
from main_code.tracking.receiver_tracker import du_doan, khoi_tao_track

# ---------------------------------------------------------------------------
# WI-4.1 — khớp GT
# ---------------------------------------------------------------------------


def test_khop_lay_object_gan_nhat_trong_gate() -> None:
    """Nearest-in-gate, không phải gán một-một."""
    gt = np.array([[10.0, 0.0], [0.5, 0.0], [-8.0, 3.0]])

    kq = khop_candidate_voi_gt(np.array([0.0, 0.0]), gt)

    assert kq.chi_so_gt == 1
    np.testing.assert_allclose(kq.vi_tri_gt, [0.5, 0.0])
    assert kq.khoang_cach == pytest.approx(0.5)


def test_khong_khop_khi_moi_object_deu_ngoai_gate() -> None:
    """Ngoài gate thì không khớp, nhưng vẫn báo khoảng cách để chẩn đoán."""
    gt = np.array([[30.0, 0.0]])

    kq = khop_candidate_voi_gt(np.array([0.0, 0.0]), gt, gate_metres=5.0)

    assert not kq.co_khop
    assert kq.vi_tri_gt is None
    assert kq.khoang_cach == pytest.approx(30.0)


def test_frame_khong_co_gt_nao() -> None:
    """Frame không có xe nào trong miền là hợp lệ, không phải lỗi."""
    kq = khop_candidate_voi_gt(np.array([0.0, 0.0]), np.zeros((0, 2)))

    assert not kq.co_khop
    assert kq.khoang_cach is None


def test_hai_candidate_duoc_phep_cung_tro_ve_mot_gt() -> None:
    """Detector sinh hai hộp trùng cho cùng một xe — cả hai đều nói về xe đó."""
    gt = np.array([[5.0, 5.0]])

    a = khop_candidate_voi_gt(np.array([5.1, 5.0]), gt)
    b = khop_candidate_voi_gt(np.array([4.9, 5.2]), gt)

    assert a.chi_so_gt == b.chi_so_gt == 0


def test_khop_tra_ve_ban_sao_vi_tri_gt() -> None:
    """Sửa kết quả không được làm hỏng bảng ground truth gốc."""
    gt = np.array([[1.0, 2.0]])

    kq = khop_candidate_voi_gt(np.array([1.0, 2.0]), gt)
    kq.vi_tri_gt[0] = 999.0

    np.testing.assert_array_equal(gt, [[1.0, 2.0]])


def test_khop_bao_loi_voi_dau_vao_sai_kich_thuoc() -> None:
    """Chặn tại biên, không để lan xuống phép tính khoảng cách."""
    with pytest.raises(ValueError, match="candidate_position"):
        khop_candidate_voi_gt(np.zeros(3), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="gt_positions"):
        khop_candidate_voi_gt(np.zeros(2), np.zeros((2, 3)))


# ---------------------------------------------------------------------------
# WI-4.2 — ell^-
# ---------------------------------------------------------------------------


def test_loss_truoc_la_chuan_Euclid_KHONG_binh_phuong() -> None:
    """CHỐT: bản thảo dùng `||.||_2`, không phải `||.||^2`.

    Tài liệu diễn giải phụ từng viết bình phương và tự nghi ngờ chính nó.
    Nếu bình phương thì ngưỡng beneficial 0,02 m mất hết ý nghĩa đơn vị.
    """
    track = khoi_tao_track(1, position=[0.0, 0.0])

    ell, co_track = ton_that_truoc_cap_nhat(track, np.array([3.0, 4.0]))

    assert ell == pytest.approx(5.0)  # KHÔNG phải 25.0
    assert co_track is True


def test_khong_co_track_dung_MISS_PENALTY_10m() -> None:
    """Bản thảo mục 4.2 khoá con số này."""
    ell, co_track = ton_that_truoc_cap_nhat(None, np.array([1.0, 1.0]))

    assert ell == pytest.approx(MISS_PENALTY_METERS) == pytest.approx(10.0)
    assert co_track is False


def test_miss_penalty_KHAC_chan_innovation_cua_feature() -> None:
    """Cùng điều kiện 'thiếu track' nhưng HAI hằng số khác nhau.

    10 m cho nhãn (mục 4.2), 50 m cho feature 7 (mục 4.1). Dùng nhầm là lỗi
    âm thầm không có phép kiểm tự nhiên nào bắt được.
    """
    assert MISS_PENALTY_METERS != INNOVATION_NORM_BOUND
    assert MISS_PENALTY_METERS == 10.0
    assert INNOVATION_NORM_BOUND == 50.0


# ---------------------------------------------------------------------------
# WI-4.3 — cập nhật giả định
# ---------------------------------------------------------------------------


def test_cap_nhat_gia_dinh_KHONG_sua_track_that() -> None:
    """RÀNG BUỘC SỐNG CÒN (feature_plan.md mục 6.4).

    Nếu bước tính nhãn sửa tracker thật thì các candidate tiếp theo trong
    cùng frame sẽ dựa trên một trạng thái đã bị nhiễm — hỏng toàn bộ dữ liệu
    huấn luyện mà không có dấu hiệu gì.
    """
    track = khoi_tao_track(7, position=[1.0, 2.0], velocity=[3.0, 4.0])
    mean_goc, cov_goc = track.mean.copy(), track.covariance.copy()
    ext_goc = track.frames_since_external_update

    cap_nhat_gia_dinh(track, tao_do_luong(50.0, 50.0, 0.9, [0.0, 0.0]))

    np.testing.assert_array_equal(track.mean, mean_goc)
    np.testing.assert_array_equal(track.covariance, cov_goc)
    assert track.frames_since_external_update == ext_goc


def test_cap_nhat_gia_dinh_dung_dung_ham_cua_WI_2_6() -> None:
    """Phải trùng khít `cap_nhat_kalman` — không được có phép cập nhật thứ hai."""
    from main_code.tracking.kalman_update import cap_nhat_kalman

    track = khoi_tao_track(1, position=[0.0, 0.0])
    do = tao_do_luong(2.0, 3.0, 0.6, [1.0, 1.0])

    a = cap_nhat_gia_dinh(track, do)
    b = cap_nhat_kalman(track, do, tu_external=True)

    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.covariance, b.covariance)


def test_khong_co_track_thi_cap_nhat_gia_dinh_SINH_track_moi() -> None:
    """Bản thảo mục 3.2: 'Unmatched observations spawn tracks'.

    Nếu thay bằng 'không làm gì' thì `ell^+ = ell^- = 10` và `u = 0` cho
    toàn bộ 19,2% candidate không có track — xoá sạch đúng nhóm mà một tin
    nhắn có giá trị cao nhất.
    """
    do = tao_do_luong(6.0, 8.0, 0.7, [1.0, 2.0])

    track_moi = cap_nhat_gia_dinh(None, do)

    np.testing.assert_allclose(track_moi.position, [6.0, 8.0])
    assert track_moi.frames_since_external_update == 0


def test_cap_nhat_gia_dinh_luon_danh_dau_la_tin_ngoai() -> None:
    """Đây là mô phỏng nhận tin UAV nên bộ đếm hợp tác phải về 0."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    for _ in range(20):
        track = du_doan(track)
    assert track.frames_since_external_update > NEVER_RECEIVED_EXTERNAL_UPDATE

    sau = cap_nhat_gia_dinh(track, tao_do_luong(0.1, 0.0, 0.9, [0.0, 0.0]))

    assert sau.frames_since_external_update == 0


# ---------------------------------------------------------------------------
# WI-4.5, WI-4.6 — utility đầy đủ
# ---------------------------------------------------------------------------


def test_khong_khop_GT_thi_utility_bang_0_va_KHONG_tinh_loss() -> None:
    """Bản thảo mục 4.2: 'Candidates without an offline ground-truth match
    receive zero utility'. Hai loss phải là None chứ KHÔNG phải 0,0.

    0,0 là một giá trị loss hợp lệ (track trùng khít GT), nên dùng nó làm
    'không có' sẽ trộn lẫn hai chuyện khác hẳn nhau.
    """
    track = khoi_tao_track(1, position=[0.0, 0.0])
    do = tao_do_luong(0.0, 0.0, 0.5, [0.0, 0.0])
    gt_xa = np.array([[100.0, 100.0]])

    nhan = tinh_utility(track, do, gt_xa)

    assert nhan.utility == 0.0
    assert nhan.loss_before is None
    assert nhan.loss_after is None
    assert nhan.khop_duoc_gt is False
    assert nhan.beneficial == 0


def test_utility_duong_khi_tin_nhan_keo_track_ve_gan_GT() -> None:
    """Tình huống điển hình: track đã trôi, tin nhắn kéo nó về đúng chỗ."""
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=np.diag([9.0] * 4))
    gt = np.array([[5.0, 0.0]])
    do = tao_do_luong(5.0, 0.0, 0.9, [0.0, 0.0])

    nhan = tinh_utility(track, do, gt)

    assert nhan.loss_before == pytest.approx(5.0)
    assert nhan.loss_after < nhan.loss_before
    assert nhan.utility > 0
    assert nhan.beneficial == 1


def test_utility_AM_khi_tin_nhan_lam_track_te_di() -> None:
    """Utility âm là kết quả HỢP LỆ — chính là thứ mô hình cần học để tránh gửi."""
    track = khoi_tao_track(1, position=[5.0, 0.0], covariance=np.diag([9.0] * 4))
    gt = np.array([[5.0, 0.0]])
    do = tao_do_luong(9.0, 0.0, 0.9, [0.0, 0.0])  # quan sát lệch

    nhan = tinh_utility(track, do, gt)

    assert nhan.loss_before == pytest.approx(0.0)
    assert nhan.loss_after > 0.0
    assert nhan.utility < 0.0
    assert nhan.beneficial == 0


def test_khong_co_track_thi_utility_gan_bang_10m_tru_sai_so_detector() -> None:
    """Ca 19,2%: `u = 10 - ||z - gt||`, nên gần như luôn dương và LỚN."""
    gt = np.array([[5.0, 0.0]])
    do = tao_do_luong(5.2, 0.0, 0.6, [0.0, 0.0])

    nhan = tinh_utility(None, do, gt)

    assert nhan.co_track_receiver is False
    assert nhan.loss_before == pytest.approx(10.0)
    assert nhan.loss_after == pytest.approx(0.2)
    assert nhan.utility == pytest.approx(9.8)


def test_utility_dung_bang_hieu_hai_loss() -> None:
    """Bất biến eq. 7 — kiểm trên nhiều tổ hợp ngẫu nhiên."""
    rng = np.random.default_rng(41)
    for _ in range(200):
        track = (
            khoi_tao_track(1, position=rng.uniform(-20, 20, 2))
            if rng.random() > 0.2
            else None
        )
        do = tao_do_luong(
            *rng.uniform(-20, 20, 2), confidence=float(rng.uniform(0.2, 0.9))
        )
        gt = rng.uniform(-20, 20, (3, 2))

        nhan = tinh_utility(track, do, gt)

        if nhan.khop_duoc_gt:
            assert nhan.utility == pytest.approx(nhan.loss_before - nhan.loss_after)
        else:
            assert nhan.utility == 0.0


def test_nguong_beneficial_dung_0_02m() -> None:
    """Bản thảo mục 4.2 khoá `u > 0,02 m`, và CHỈ để báo AUROC."""
    assert BENEFICIAL_THRESHOLD_METERS == 0.02

    gt = np.array([[0.0, 0.0]])
    # Track lệch đúng 0,01 m: cải thiện tối đa cũng dưới ngưỡng.
    track = khoi_tao_track(1, position=[0.01, 0.0], covariance=np.diag([9.0] * 4))
    nhan = tinh_utility(track, tao_do_luong(0.0, 0.0, 0.9, [0.0, 0.0]), gt)

    assert nhan.utility < BENEFICIAL_THRESHOLD_METERS
    assert nhan.beneficial == 0


def test_tinh_utility_la_ham_thuan() -> None:
    """Không sửa track, measurement, hay bảng GT."""
    track = khoi_tao_track(1, position=[1.0, 1.0])
    do = tao_do_luong(2.0, 2.0, 0.8, [1.0, 1.0])
    gt = np.array([[2.1, 2.0]])
    mean_goc, z_goc, gt_goc = track.mean.copy(), do.z.copy(), gt.copy()

    tinh_utility(track, do, gt)

    np.testing.assert_array_equal(track.mean, mean_goc)
    np.testing.assert_array_equal(do.z, z_goc)
    np.testing.assert_array_equal(gt, gt_goc)


def test_goi_hai_lan_cho_ket_qua_giong_het() -> None:
    """Tất định — điều kiện để bảng nhãn tái lập được."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    do = tao_do_luong(3.0, 4.0, 0.5, [1.0, 0.0])
    gt = np.array([[3.2, 4.1]])

    a, b = tinh_utility(track, do, gt), tinh_utility(track, do, gt)

    assert a == b


def test_loss_sau_bao_loi_voi_gt_sai_kich_thuoc() -> None:
    """Chặn tại biên."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    with pytest.raises(ValueError, match="vi_tri_gt"):
        ton_that_sau_cap_nhat(track, np.zeros(3))
    with pytest.raises(ValueError, match="vi_tri_gt"):
        ton_that_truoc_cap_nhat(track, np.zeros(3))


def test_G0_labels_khong_bao_gio_bi_features_import() -> None:
    """Ranh giới G0: `features` tuyệt đối không được biết tới `labels`."""
    goc = Path(__file__).resolve().parents[3] / "src" / "main_code" / "features"

    for f in goc.glob("*.py"):
        noi_dung = f.read_text(encoding="utf-8")
        # Bỏ docstring/comment: chỉ soi các dòng import thật.
        for dong in noi_dung.splitlines():
            dong = dong.strip()
            if dong.startswith(("import ", "from ")):
                assert "labels" not in dong, f"{f.name} import labels: {dong}"
