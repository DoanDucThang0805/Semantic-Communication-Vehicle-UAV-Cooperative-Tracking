"""test_voxelizer.py — Kiểm tra WI-1.1a (voxel hoá thuần NumPy).

Thuộc: Nhóm 1, WI-1.1a (work_breakdown.md).

Vai trò:
    Kiểm tra 4 quy ước bắt buộc phải khớp `spconv.utils.Point2VoxelCPU3d`
    (sai một cái là detector cho kết quả rác):
        1. `voxel_coords` theo thứ tự [z, y, x];
        2. điểm ngoài `coors_range` bị loại (biên dưới đóng, trên mở);
        3. mỗi ô giữ tối đa `max_points_per_voxel` điểm theo thứ tự xuất hiện;
        4. số ô chặn ở `max_num_voxels`, ưu tiên ô chạm tới trước.

    Dùng lưới nhỏ tính tay được thay vì point cloud thật, để mỗi khẳng định
    đều kiểm chứng được bằng mắt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.data.voxelizer import PillarVoxelizer, VoxelizedFrame


def _bo_voxel_hoa_nho(
    max_points_per_voxel: int = 3, max_num_voxels: int = 10
) -> PillarVoxelizer:
    """Bộ voxel hoá trên lưới 4x4x1 ô, mỗi ô 1m x 1m, miền [0,4) x [0,4) x [0,8).

    Lưới nhỏ nên chỉ số ô của từng điểm tính nhẩm được: chỉ số x = floor(x),
    chỉ số y = floor(y), chỉ số z luôn 0.
    """
    return PillarVoxelizer(
        voxel_size=[1.0, 1.0, 8.0],
        coors_range=[0.0, 0.0, 0.0, 4.0, 4.0, 8.0],
        max_points_per_voxel=max_points_per_voxel,
        max_num_voxels=max_num_voxels,
        num_point_features=4,
    )


def test_grid_size_tinh_dung() -> None:
    """grid_size = (max - min) / voxel_size, làm tròn — khớp SpVoxelPreprocessor."""
    bo_voxel = _bo_voxel_hoa_nho()
    np.testing.assert_array_equal(bo_voxel.grid_size, [4, 4, 1])


def test_quy_uoc_1_toa_do_theo_thu_tu_zyx() -> None:
    """voxel_coords phải là [z, y, x], KHÔNG phải [x, y, z]."""
    bo_voxel = _bo_voxel_hoa_nho()
    # Điểm ở x=3.5, y=1.5, z=0.5 -> chỉ số xyz = (3, 1, 0) -> zyx = (0, 1, 3).
    ket_qua = bo_voxel(np.array([[3.5, 1.5, 0.5, 0.9]], dtype=np.float32))

    assert len(ket_qua) == 1
    np.testing.assert_array_equal(ket_qua.voxel_coords[0], [0, 1, 3])


def test_quy_uoc_2_loai_diem_ngoai_mien() -> None:
    """Điểm ngoài coors_range bị loại; biên dưới ĐÓNG, biên trên MỞ."""
    bo_voxel = _bo_voxel_hoa_nho()
    diem = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],  # đúng biên dưới -> GIỮ
            [3.99, 3.99, 7.99, 1.0],  # sát trong biên trên -> GIỮ
            [4.0, 1.0, 1.0, 1.0],  # đúng biên trên trục x -> LOẠI
            [-0.01, 1.0, 1.0, 1.0],  # dưới biên dưới -> LOẠI
            [1.0, 1.0, 8.0, 1.0],  # đúng biên trên trục z -> LOẠI
        ],
        dtype=np.float32,
    )
    ket_qua = bo_voxel(diem)

    assert int(ket_qua.voxel_num_points.sum()) == 2, "Chỉ 2 điểm nằm trong miền"


def test_quy_uoc_3_cat_diem_thua_theo_thu_tu_xuat_hien() -> None:
    """Ô đầy thì bỏ điểm đến sau, giữ đúng các điểm đến trước theo thứ tự."""
    bo_voxel = _bo_voxel_hoa_nho(max_points_per_voxel=2)
    # 4 điểm cùng rơi vào ô (x=0, y=0); chỉ 2 điểm đầu được giữ.
    diem = np.array(
        [
            [0.1, 0.1, 0.0, 10.0],
            [0.2, 0.2, 0.0, 20.0],
            [0.3, 0.3, 0.0, 30.0],
            [0.4, 0.4, 0.0, 40.0],
        ],
        dtype=np.float32,
    )
    ket_qua = bo_voxel(diem)

    assert len(ket_qua) == 1
    assert ket_qua.voxel_num_points[0] == 2
    # Cột intensity cho biết chính xác điểm nào được giữ, theo đúng thứ tự.
    np.testing.assert_allclose(ket_qua.voxel_features[0, :, 3], [10.0, 20.0])


def test_quy_uoc_4_chan_so_o_uu_tien_o_cham_truoc() -> None:
    """Vượt max_num_voxels thì giữ các ô được chạm tới TRƯỚC, bỏ ô đến sau."""
    bo_voxel = _bo_voxel_hoa_nho(max_num_voxels=2)
    # 3 ô khác nhau, chạm theo thứ tự x=0 -> x=1 -> x=2. Ô thứ 3 bị bỏ.
    diem = np.array(
        [
            [0.5, 0.5, 0.0, 1.0],
            [1.5, 0.5, 0.0, 2.0],
            [2.5, 0.5, 0.0, 3.0],
        ],
        dtype=np.float32,
    )
    ket_qua = bo_voxel(diem)

    assert len(ket_qua) == 2
    # coords là [z, y, x] nên cột cuối là chỉ số x.
    np.testing.assert_array_equal(ket_qua.voxel_coords[:, 2], [0, 1])


def test_o_da_nhan_van_tiep_tuc_nhan_diem_sau_khi_cat_o_moi() -> None:
    """Sau khi chạm trần số ô, ô ĐÃ nhận vẫn tiếp tục nhận thêm điểm.

    Đây là hành vi của spconv (chỉ bỏ ô mới, không bỏ điểm của ô đã có) —
    dễ cài sai thành bỏ luôn mọi điểm sau khi đầy.
    """
    bo_voxel = _bo_voxel_hoa_nho(max_num_voxels=1)
    diem = np.array(
        [
            [0.5, 0.5, 0.0, 1.0],  # tạo ô thứ nhất
            [2.5, 0.5, 0.0, 2.0],  # ô mới -> bị bỏ vì đã đủ 1 ô
            [0.6, 0.6, 0.0, 3.0],  # vẫn thuộc ô thứ nhất -> PHẢI được nhận
        ],
        dtype=np.float32,
    )
    ket_qua = bo_voxel(diem)

    assert len(ket_qua) == 1
    assert ket_qua.voxel_num_points[0] == 2
    np.testing.assert_allclose(ket_qua.voxel_features[0, :2, 3], [1.0, 3.0])


def test_diem_cung_o_duoc_gom_chung() -> None:
    """Nhiều điểm cùng ô phải cho ra đúng 1 ô, num_points đếm đủ."""
    bo_voxel = _bo_voxel_hoa_nho()
    diem = np.array(
        [
            [0.1, 0.1, 0.0, 1.0],
            [0.9, 0.9, 0.0, 2.0],
            [2.5, 2.5, 0.0, 3.0],
        ],
        dtype=np.float32,
    )
    ket_qua = bo_voxel(diem)

    assert len(ket_qua) == 2
    np.testing.assert_array_equal(ket_qua.voxel_num_points, [2, 1])


def test_phan_dem_bang_khong() -> None:
    """Chỗ trống trong ô phải là 0, để PillarVFE không tính nhầm điểm ảo."""
    bo_voxel = _bo_voxel_hoa_nho(max_points_per_voxel=3)
    ket_qua = bo_voxel(np.array([[0.5, 0.5, 0.0, 7.0]], dtype=np.float32))

    assert ket_qua.voxel_num_points[0] == 1
    np.testing.assert_array_equal(ket_qua.voxel_features[0, 1:], 0.0)


def test_point_cloud_rong_va_ngoai_mien_hoan_toan() -> None:
    """Không còn điểm hợp lệ thì trả frame rỗng đúng shape/dtype, không lỗi."""
    bo_voxel = _bo_voxel_hoa_nho()

    rong = bo_voxel(np.zeros((0, 4), dtype=np.float32))
    assert len(rong) == 0
    assert rong.voxel_features.shape == (0, 3, 4)
    assert rong.voxel_coords.shape == (0, 3)

    ngoai_mien = bo_voxel(np.array([[99.0, 99.0, 99.0, 1.0]], dtype=np.float32))
    assert len(ngoai_mien) == 0


def test_khong_sua_mang_dau_vao() -> None:
    """Hàm phải thuần: không được sửa point cloud truyền vào (chuẩn code mục 6)."""
    bo_voxel = _bo_voxel_hoa_nho()
    diem = np.array([[0.5, 0.5, 0.0, 1.0], [1.5, 1.5, 0.0, 2.0]], dtype=np.float32)
    ban_sao = diem.copy()

    bo_voxel(diem)

    np.testing.assert_array_equal(diem, ban_sao)


def test_cat_bot_cot_du_cua_point_cloud() -> None:
    """Point cloud nhiều hơn num_point_features cột thì phần dư bị cắt."""
    bo_voxel = _bo_voxel_hoa_nho()
    diem = np.array([[0.5, 0.5, 0.0, 1.0, 999.0, 888.0]], dtype=np.float32)

    ket_qua = bo_voxel(diem)

    assert ket_qua.voxel_features.shape[2] == 4
    np.testing.assert_allclose(ket_qua.voxel_features[0, 0], [0.5, 0.5, 0.0, 1.0])


def test_bao_loi_voi_point_cloud_sai_shape() -> None:
    """Đầu vào không phải (n, >=3) phải raise ValueError rõ ràng."""
    bo_voxel = _bo_voxel_hoa_nho()
    with pytest.raises(ValueError, match="shape"):
        bo_voxel(np.zeros((5, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        bo_voxel(np.zeros((5,), dtype=np.float32))


def test_bao_loi_voi_tham_so_khoi_tao_sai() -> None:
    """Tham số hình học vô lý phải raise ngay lúc khởi tạo (biên hệ thống)."""
    with pytest.raises(ValueError, match="voxel_size"):
        PillarVoxelizer([1.0, 1.0], [0, 0, 0, 4, 4, 8], 3, 10)
    with pytest.raises(ValueError, match="voxel_size phải dương"):
        PillarVoxelizer([0.0, 1.0, 8.0], [0, 0, 0, 4, 4, 8], 3, 10)
    with pytest.raises(ValueError, match="coors_range"):
        PillarVoxelizer([1.0, 1.0, 8.0], [0, 0, 0, 4], 3, 10)
    with pytest.raises(ValueError, match="max > min"):
        PillarVoxelizer([1.0, 1.0, 8.0], [0, 0, 0, -4, 4, 8], 3, 10)


def test_to_opencood_dict_dung_ten_khoa() -> None:
    """Dict trả về phải trùng tên khoá của SpVoxelPreprocessor.preprocess()."""
    bo_voxel = _bo_voxel_hoa_nho()
    ket_qua: VoxelizedFrame = bo_voxel(np.array([[0.5, 0.5, 0.0, 1.0]], np.float32))

    assert set(ket_qua.to_opencood_dict()) == {
        "voxel_features",
        "voxel_coords",
        "voxel_num_points",
    }


def test_from_hypes_doc_dung_cau_hinh_checkpoint_that() -> None:
    """Dựng từ config checkpoint thật phải ra đúng tham số official.

    Tự bỏ qua nếu máy chưa có checkpoint, để bộ test vẫn chạy được nơi khác.
    """
    from main_code.core import paths

    try:
        paths.resolve_detector_checkpoint_dir()
    except (FileNotFoundError, ValueError) as loi:
        pytest.skip(f"Không có checkpoint trên máy này: {loi}")

    from main_code.data.checkpoint_loader import load_detector_hypes

    bo_voxel = PillarVoxelizer.from_hypes(load_detector_hypes())

    np.testing.assert_allclose(bo_voxel.voxel_size, [0.4, 0.4, 8.0])
    np.testing.assert_allclose(
        bo_voxel.coors_range, [-100.8, -80.0, -4.0, 100.8, 80.0, 4.0]
    )
    assert bo_voxel.max_points_per_voxel == 32
    # Suy luận (train=False) phải lấy max_voxel_test, không phải train.
    assert bo_voxel.max_num_voxels == 70000
    np.testing.assert_array_equal(bo_voxel.grid_size, [504, 400, 1])


def _voxel_hoa_ngay_tho(
    points: np.ndarray,
    voxel_size: list[float],
    coors_range: list[float],
    max_points_per_voxel: int,
    max_num_voxels: int,
    num_point_features: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bản voxel hoá NGÂY THƠ: duyệt từng điểm, không tối ưu gì.

    Viết bám sát từng bước thuật toán của `Point2VoxelCPU3d` (duyệt tuần tự
    điểm, gặp ô mới thì cấp số thứ tự mới) để mắt thường kiểm chứng được là
    đúng. Dùng làm mốc so sánh cho bản vectorised trong `voxelizer.py` —
    bản vectorised nhanh hơn nhiều nhưng khó nhìn ra đúng/sai bằng mắt.

    Trả về:
        Bộ ba (voxels, coords, num_points) giống `VoxelizedFrame`.
    """
    vs = np.asarray(voxel_size, np.float32)
    cr = np.asarray(coors_range, np.float32)
    grid = np.round((cr[3:6] - cr[0:3]) / vs).astype(np.int64)

    o_da_gap: dict[tuple[int, int, int], int] = {}
    voxels = np.zeros(
        (max_num_voxels, max_points_per_voxel, num_point_features), np.float32
    )
    coords = np.zeros((max_num_voxels, 3), np.int32)
    num_points = np.zeros((max_num_voxels,), np.int32)
    so_o = 0

    for diem in points[:, :num_point_features]:
        if not np.all((diem[:3] >= cr[0:3]) & (diem[:3] < cr[3:6])):
            continue
        chi_so = np.clip(
            np.floor((diem[:3] - cr[0:3]) / vs).astype(np.int64), 0, grid - 1
        )
        khoa = (int(chi_so[2]), int(chi_so[1]), int(chi_so[0]))  # zyx
        vi_tri = o_da_gap.get(khoa, -1)
        if vi_tri == -1:
            if so_o >= max_num_voxels:
                continue
            vi_tri = so_o
            so_o += 1
            o_da_gap[khoa] = vi_tri
            coords[vi_tri] = khoa
        if num_points[vi_tri] < max_points_per_voxel:
            voxels[vi_tri, num_points[vi_tri]] = diem
            num_points[vi_tri] += 1

    return voxels[:so_o], coords[:so_o], num_points[:so_o]


def test_vectorised_khop_ban_ngay_tho_tren_du_lieu_ngau_nhien() -> None:
    """Bản vectorised phải cho kết quả TRÙNG KHỚP bản ngây thơ.

    Đây là phép kiểm chứng chính cho tính đúng của phần tối ưu hoá: bản ngây
    thơ nhìn là biết đúng, bản vectorised nhanh nhưng khó đọc. Dùng point
    cloud ngẫu nhiên có mật độ cao để ép nhiều ô bị bão hoà 32 điểm — chính
    là nhánh dễ sai nhất.
    """
    rng = np.random.default_rng(20260728)
    # Miền hẹp + nhiều điểm -> nhiều ô vượt quá max_points_per_voxel.
    points = rng.uniform(
        low=[0.0, 0.0, 0.0, 0.0], high=[4.0, 4.0, 8.0, 1.0], size=(5000, 4)
    ).astype(np.float32)

    bo_voxel = PillarVoxelizer(
        voxel_size=[1.0, 1.0, 8.0],
        coors_range=[0.0, 0.0, 0.0, 4.0, 4.0, 8.0],
        max_points_per_voxel=32,
        max_num_voxels=10,
    )
    ket_qua = bo_voxel(points)
    voxels, coords, num_points = _voxel_hoa_ngay_tho(
        points, [1.0, 1.0, 8.0], [0.0, 0.0, 0.0, 4.0, 4.0, 8.0], 32, 10
    )

    assert (
        int((ket_qua.voxel_num_points >= 32).sum()) > 0
    ), "Kịch bản test phải có ô bão hoà thì mới kiểm được nhánh cắt điểm"
    np.testing.assert_array_equal(ket_qua.voxel_coords, coords)
    np.testing.assert_array_equal(ket_qua.voxel_num_points, num_points)
    np.testing.assert_array_equal(ket_qua.voxel_features, voxels)


def test_vectorised_khop_ban_ngay_tho_khi_bi_cat_so_o() -> None:
    """Trùng khớp cả ở nhánh vượt max_num_voxels (ô mới bị bỏ)."""
    rng = np.random.default_rng(1)
    points = rng.uniform(
        low=[0.0, 0.0, 0.0, 0.0], high=[4.0, 4.0, 8.0, 1.0], size=(300, 4)
    ).astype(np.float32)

    bo_voxel = PillarVoxelizer(
        voxel_size=[1.0, 1.0, 8.0],
        coors_range=[0.0, 0.0, 0.0, 4.0, 4.0, 8.0],
        max_points_per_voxel=4,
        max_num_voxels=3,
    )
    ket_qua = bo_voxel(points)
    voxels, coords, num_points = _voxel_hoa_ngay_tho(
        points, [1.0, 1.0, 8.0], [0.0, 0.0, 0.0, 4.0, 4.0, 8.0], 4, 3
    )

    assert len(ket_qua) == 3, "Phải bị chặn đúng ở max_num_voxels"
    np.testing.assert_array_equal(ket_qua.voxel_coords, coords)
    np.testing.assert_array_equal(ket_qua.voxel_num_points, num_points)
    np.testing.assert_array_equal(ket_qua.voxel_features, voxels)


def test_vectorised_khop_ban_ngay_tho_tren_point_cloud_that() -> None:
    """Trùng khớp trên point cloud LiDAR thật (agent 1, đã ở hệ toạ độ receiver).

    Tự bỏ qua nếu máy chưa có dataset/checkpoint.
    """
    from main_code.core import paths

    danh_sach = sorted(paths.VAL_SPLIT_DIR.glob("*/1/ouster/*.pcd"))
    if not danh_sach:
        pytest.skip("Chưa có dataset thật trên máy này.")
    try:
        paths.resolve_detector_checkpoint_dir()
    except (FileNotFoundError, ValueError) as loi:
        pytest.skip(f"Không có checkpoint trên máy này: {loi}")

    from main_code.data.checkpoint_loader import load_detector_hypes
    from main_code.data.opencood_bootstrap import bootstrap_opencood

    bootstrap_opencood()
    from opencood.utils import pcd_utils

    hypes = load_detector_hypes()
    args = hypes["preprocess"]["args"]
    bo_voxel = PillarVoxelizer.from_hypes(hypes)

    points = pcd_utils.pcd_to_np(str(danh_sach[0]))
    ket_qua = bo_voxel(points)
    voxels, coords, num_points = _voxel_hoa_ngay_tho(
        points,
        args["voxel_size"],
        hypes["preprocess"]["cav_lidar_range"],
        args["max_points_per_voxel"],
        args["max_voxel_test"],
    )

    assert len(ket_qua) > 0, "Point cloud agent 1 phải sinh ra pillar"
    np.testing.assert_array_equal(ket_qua.voxel_coords, coords)
    np.testing.assert_array_equal(ket_qua.voxel_num_points, num_points)
    np.testing.assert_array_equal(ket_qua.voxel_features, voxels)


def test_from_hypes_train_true_lay_max_voxel_train() -> None:
    """train=True phải lấy max_voxel_train (nhánh rẽ giống SpVoxelPreprocessor)."""
    hypes = {
        "preprocess": {
            "args": {
                "voxel_size": [0.4, 0.4, 8],
                "max_points_per_voxel": 32,
                "max_voxel_train": 32000,
                "max_voxel_test": 70000,
            },
            "cav_lidar_range": [-100.8, -80, -4, 100.8, 80, 4],
        }
    }
    assert PillarVoxelizer.from_hypes(hypes, train=True).max_num_voxels == 32000
    assert PillarVoxelizer.from_hypes(hypes, train=False).max_num_voxels == 70000
