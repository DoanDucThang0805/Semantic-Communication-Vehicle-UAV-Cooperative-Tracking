"""test_frame_preprocessor.py — Kiểm tra WI-1.1b (tương đương LateFusionDataset).

Thuộc: Nhóm 1, WI-1.1b (work_breakdown.md).

Vai trò:
    Kiểm tra chuỗi tiền xử lý tái hiện đúng `get_item_single_car` của
    official: xáo trộn xác định, chuyển sang hệ agent 1, lọc theo miền, và
    hậu xử lý dùng ma trận đơn vị. Phần cần checkpoint/dữ liệu thật tự bỏ
    qua nếu máy chưa có.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core import paths  # noqa: E402
from main_code.core.constants import GT_RANGE_TEST, GT_RANGE_TRAIN_VAL  # noqa: E402
from main_code.data.frame_preprocessor import (  # noqa: E402
    FramePreprocessor,
    _seed_xac_dinh,
)


def test_seed_xac_dinh_tai_lap_va_phan_biet_frame() -> None:
    """Seed xáo trộn phải tái lập được, và khác nhau giữa các frame/agent."""
    a = _seed_xac_dinh("seq_1", "1752740310.8", 1)
    assert a == _seed_xac_dinh("seq_1", "1752740310.8", 1), "Cùng đầu vào phải cùng seed"
    assert a != _seed_xac_dinh("seq_1", "1752740310.8", 2), "Khác agent phải khác seed"
    assert a != _seed_xac_dinh("seq_1", "1752740310.9", 1), "Khác frame phải khác seed"
    assert a != _seed_xac_dinh("seq_2", "1752740310.8", 1), "Khác sequence phải khác seed"
    assert a >= 0


def _bo_tien_xu_ly_that() -> FramePreprocessor:
    """Dựng FramePreprocessor từ checkpoint thật, hoặc skip nếu máy chưa có."""
    try:
        paths.resolve_detector_checkpoint_dir()
    except (FileNotFoundError, ValueError) as loi:
        pytest.skip(f"Không có checkpoint trên máy này: {loi}")

    from main_code.data.checkpoint_loader import load_detector_hypes

    return FramePreprocessor(load_detector_hypes())


def test_gt_range_duoc_bom_vao_tham_so_hau_xu_ly() -> None:
    """GT_RANGE không có trong YAML checkpoint nên phải tự bơm, mặc định bản TEST."""
    pre = _bo_tien_xu_ly_that()

    assert pre.gt_range == list(GT_RANGE_TEST)
    assert pre.post_processor.params["GT_RANGE"] == list(GT_RANGE_TEST)


def test_khong_sua_hypes_cua_nguoi_goi() -> None:
    """Bơm GT_RANGE không được làm bẩn dict hypes mà người gọi truyền vào."""
    try:
        paths.resolve_detector_checkpoint_dir()
    except (FileNotFoundError, ValueError) as loi:
        pytest.skip(f"Không có checkpoint trên máy này: {loi}")

    from main_code.data.checkpoint_loader import load_detector_hypes

    hypes = load_detector_hypes()
    FramePreprocessor(hypes)

    assert "GT_RANGE" not in hypes["postprocess"]


def test_doi_gt_range_sang_ban_train_val() -> None:
    """Cho phép chọn miền rộng nếu cần (ví dụ muốn lọc hẹp lại ở bước sau)."""
    try:
        paths.resolve_detector_checkpoint_dir()
    except (FileNotFoundError, ValueError) as loi:
        pytest.skip(f"Không có checkpoint trên máy này: {loi}")

    from main_code.data.checkpoint_loader import load_detector_hypes

    pre = FramePreprocessor(load_detector_hypes(), gt_range=GT_RANGE_TRAIN_VAL)
    assert pre.gt_range == list(GT_RANGE_TRAIN_VAL)


def test_agent1_giu_nguyen_toa_do() -> None:
    """Với agent 1, ma trận chuyển hệ là đơn vị nên toạ độ phải gần như không đổi.

    Kiểm tra bằng cách so tập toạ độ trước/sau (đã sắp xếp) — bước xáo trộn
    làm đổi thứ tự hàng nhưng không được đổi giá trị.
    """
    pre = _bo_tien_xu_ly_that()
    pose = [10.0, 20.0, 1.0, 0.0, 30.0, 0.0]
    diem = np.array(
        [[1.0, 2.0, 0.0, 0.5], [-3.0, 4.0, 1.0, 0.2], [50.0, -10.0, 0.5, 0.9]],
        dtype=np.float32,
    )

    ket_qua = pre.chuyen_ve_he_agent1(diem.copy(), pose, pose, "seq", "1.0", 1)

    assert ket_qua.shape[0] == 3
    np.testing.assert_allclose(
        np.sort(ket_qua[:, 0]), np.sort(diem[:, 0]), atol=1e-4
    )
    np.testing.assert_allclose(
        np.sort(ket_qua[:, 1]), np.sort(diem[:, 1]), atol=1e-4
    )


def test_loc_bo_diem_ngoai_mien() -> None:
    """Điểm ngoài cav_lidar_range phải bị loại ở bước chuyển hệ."""
    pre = _bo_tien_xu_ly_that()
    pose = [0.0] * 6
    diem = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],  # trong miền
            [500.0, 0.0, 0.0, 1.0],  # ngoài theo x
            [0.0, 0.0, 100.0, 1.0],  # ngoài theo z
        ],
        dtype=np.float32,
    )

    ket_qua = pre.chuyen_ve_he_agent1(diem, pose, pose, "seq", "1.0", 1)

    assert ket_qua.shape[0] == 1


def test_xao_tron_tai_lap_giua_hai_lan_chay() -> None:
    """Cùng frame chạy 2 lần phải cho kết quả y hệt (bản thảo yêu cầu tái lập)."""
    pre = _bo_tien_xu_ly_that()
    pose = [0.0] * 6
    rng = np.random.default_rng(0)
    diem = rng.uniform(-50, 50, size=(1000, 4)).astype(np.float32)

    lan_1 = pre.chuyen_ve_he_agent1(diem.copy(), pose, pose, "seq", "1.0", 1)
    lan_2 = pre.chuyen_ve_he_agent1(diem.copy(), pose, pose, "seq", "1.0", 1)

    np.testing.assert_array_equal(lan_1, lan_2)


def test_point_cloud_rong_khong_lam_vo() -> None:
    """Point cloud toàn điểm ngoài miền -> trả kết quả rỗng, không ném lỗi."""
    pre = _bo_tien_xu_ly_that()
    pose = [0.0] * 6
    diem = np.array([[9999.0, 9999.0, 9999.0, 1.0]], dtype=np.float32)

    con_lai = pre.chuyen_ve_he_agent1(diem, pose, pose, "seq", "1.0", 1)
    voxel = pre.voxel_hoa(con_lai)

    assert con_lai.shape[0] == 0
    assert len(voxel) == 0


def test_doc_point_cloud_bao_loi_khi_thieu_file(tmp_path: Path) -> None:
    """File không tồn tại phải báo lỗi rõ ràng (biên hệ thống)."""
    pre = _bo_tien_xu_ly_that()
    with pytest.raises(FileNotFoundError, match="point cloud"):
        pre.doc_point_cloud(tmp_path / "khong_co.pcd")


def test_toan_tuyen_tren_frame_that_khop_ground_truth() -> None:
    """Chạy trọn chuỗi trên frame thật: hộp của CẢ HAI agent phải khớp GT.

    Đây là phép kiểm chứng quan trọng nhất của WI-1.1b: nếu phép chuyển hệ
    sai, hộp của UAV sẽ rơi lệch hẳn khỏi vị trí ground truth.
    """
    danh_sach = sorted(paths.VAL_SPLIT_DIR.glob("*/1/ouster/*.pcd"))
    if not danh_sach:
        pytest.skip("Chưa có dataset thật trên máy này.")
    pre = _bo_tien_xu_ly_that()

    from main_code.data.checkpoint_loader import load_pretrained_detector

    det = load_pretrained_detector(device="cpu")
    sequence_dir = danh_sach[0].parents[2]
    timestamp = danh_sach[10].stem

    poses = {}
    for agent_id in (1, 2):
        duong_dan = paths.sequence_yaml_dir(sequence_dir, agent_id) / f"{timestamp}.yaml"
        poses[agent_id] = yaml.safe_load(duong_dan.read_text())

    # Phải dùng ground truth ĐÃ GỘP cả hai agent (WI-1.3), không chỉ YAML của
    # agent 1. Lý do đã kiểm chứng: có xe chỉ UAV chú thích (ví dụ id=49);
    # nếu chỉ lấy YAML agent 1 thì một detection ĐÚNG sẽ bị coi là lệch 7,7 m,
    # trong khi thực tế nó chỉ cách xe thật 0,3 m.
    from main_code.data.gt_extractor import GroundTruthExtractor

    gt_gop = GroundTruthExtractor().trich_mot_frame(sequence_dir, timestamp)
    gt_xe = [(hop[0], hop[1]) for hop in gt_gop.values()]
    assert gt_xe, "Frame test phải có ít nhất một xe trong ground truth"

    for agent_id in (1, 2):
        ket_qua = pre.xu_ly_mot_agent(
            det.model,
            paths.sequence_lidar_dir(sequence_dir, agent_id) / f"{timestamp}.pcd",
            poses[agent_id]["lidar_pose"],
            poses[1]["lidar_pose"],
            sequence_dir.name,
            timestamp,
            agent_id,
            device="cpu",
        )

        assert ket_qua.n_pillars > 0, (
            f"Agent {agent_id} sinh 0 pillar — dấu hiệu point cloud chưa được "
            "chuyển sang hệ agent 1 (UAV bay cao nên nằm ngoài miền z)"
        )
        assert len(ket_qua) > 0, f"Agent {agent_id} không phát hiện được hộp nào"

        # Với ground truth đầy đủ (đã gộp 2 agent), khẳng định chặt: MỌI hộp
        # phát hiện đều phải nằm gần một xe thật. Ngưỡng 5 m theo gate chẩn
        # đoán bản thảo mục 5.5. Sai hệ toạ độ thì hộp sẽ lệch hàng chục mét.
        tam_hop = ket_qua.boxes_corner.mean(axis=1)
        for tam, diem in zip(tam_hop, ket_qua.scores):
            khoang_cach = min(
                float(np.hypot(tam[0] - g[0], tam[1] - g[1])) for g in gt_xe
            )
            assert khoang_cach < 5.0, (
                f"Agent {agent_id}: hộp tại ({tam[0]:.1f}, {tam[1]:.1f}) "
                f"điểm {diem:.3f} cách xe ground truth gần nhất tới "
                f"{khoang_cach:.1f} m — nhiều khả năng sai hệ toạ độ hoặc "
                "sai hậu xử lý."
            )
