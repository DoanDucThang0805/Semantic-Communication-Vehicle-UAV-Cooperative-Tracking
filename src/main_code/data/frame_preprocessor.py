"""frame_preprocessor.py — Bản tương đương `LateFusionDataset` cho suy luận.

Thuộc: Nhóm 1, WI-1.1b (việc con phát sinh của WI-1.1, work_breakdown.md).
Định nghĩa gốc: bản thảo mục 3.1 — "The official LateFusionDataset transforms
each agent's point cloud into the agent-1 coordinate frame before detector
preprocessing. ... We apply singleton post-processing to each branch and cache
its boxes before cross-agent box fusion."

Vai trò:
    Tái hiện đúng chuỗi tiền xử lý + hậu xử lý mà `LateFusionDataset` dùng
    trên đường suy luận, nhưng **không import `LateFusionDataset`** — vì
    package `opencood.data_utils.pre_processor` import eager 2 preprocessor
    dựa trên `spconv`, mà `spconv` không có wheel cho ARM (xem WI-1.1a).
    Các tiện ích hình học/hậu xử lý official vẫn được gọi trực tiếp (chúng
    import sạch, không dính spconv) để không tự viết lại công thức toạ độ.

    Chuỗi tái hiện (rút từ `get_item_single_car`):
        đọc pcd -> xáo trộn điểm -> chuyển sang hệ agent 1 -> lọc theo miền
        -> voxel hoá (WI-1.1a) -> model -> hậu xử lý singleton ra box.

Phụ thuộc module nội bộ:
    main_code.core.constants, main_code.data.opencood_bootstrap,
    main_code.data.voxelizer.

Không được phụ thuộc ngược:
    Chỉ `main_code.data` (WI-1.1 `detector_export.py`) dùng module này.

Ràng buộc dữ liệu:
    Chỉ xử lý LiDAR Ouster. Không đọc ground truth — module này thuần suy
    luận, ground truth do `data/gt_extractor.py` (WI-1.3) lo riêng.

Tác dụng phụ:
    Không có — không ghi đĩa. Có đọc file `.pcd` khi được truyền đường dẫn.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from main_code.core.constants import EXPERIMENT_SEED, GT_RANGE_TEST
from main_code.data.opencood_bootstrap import bootstrap_opencood
from main_code.data.voxelizer import PillarVoxelizer, VoxelizedFrame


@dataclass(frozen=True)
class DetectedObjects:
    """Kết quả phát hiện của MỘT agent tại MỘT frame, đã ở hệ toạ độ agent 1.

    Ràng buộc:
        Đây là đầu ra **trước khi hợp nhất box giữa 2 agent** (pre-fusion) —
        đúng yêu cầu bản thảo mục 3.1, vì RBA-Update cần quan sát riêng của
        từng agent chứ không phải kết quả đã hợp nhất.
    """

    boxes_corner: np.ndarray
    """`(n_box, 8, 3)` float32 — 8 góc của mỗi hộp 3D, hệ toạ độ agent 1.
    Rỗng shape `(0, 8, 3)` nếu không phát hiện được gì."""

    scores: np.ndarray
    """`(n_box,)` float32 — điểm tin cậy sau NMS, đã lọc theo
    `score_threshold` của cấu hình official."""

    n_points_input: int
    """Số điểm còn lại sau khi lọc theo miền — dùng để chẩn đoán (frame ít
    điểm bất thường thường là dấu hiệu sai hệ toạ độ)."""

    n_pillars: int
    """Số pillar sinh ra — cũng để chẩn đoán."""

    def __len__(self) -> int:
        """Số hộp phát hiện được."""
        return int(self.boxes_corner.shape[0])


def _seed_xac_dinh(sequence_id: str, timestamp: str, agent_id: int) -> int:
    """Sinh seed xác định (tái lập được) cho bước xáo trộn điểm của một frame.

    `LateFusionDataset` gọi `shuffle_points` bằng RNG toàn cục của NumPy nên
    suy luận official **không tái lập được**. Bước xáo trộn này có ảnh hưởng
    thật: nó quyết định giữ 32 điểm nào ở các pillar bão hoà (~13% pillar).
    Vì bản thảo yêu cầu thí nghiệm tái lập được, ở đây thay bằng seed dẫn
    xuất từ danh tính frame — vẫn xáo trộn (giữ đúng phân bố mà model đã
    thấy lúc huấn luyện) nhưng chạy lại luôn ra cùng kết quả.

    Tham số:
        sequence_id: Tên sequence.
        timestamp: Timestamp của frame.
        agent_id: 1 (xe) hoặc 2 (UAV).

    Trả về:
        Số nguyên không âm dùng làm seed cho `np.random.default_rng`.
    """
    khoa = f"{EXPERIMENT_SEED}|{sequence_id}|{timestamp}|{agent_id}".encode()
    return int.from_bytes(hashlib.sha1(khoa).digest()[:8], "big")


class FramePreprocessor:
    """Tiền xử lý + hậu xử lý một frame theo đúng cách official làm khi suy luận."""

    def __init__(
        self,
        hypes: dict[str, Any],
        gt_range: tuple[float, ...] = GT_RANGE_TEST,
    ) -> None:
        """Khởi tạo từ cấu hình của checkpoint chính thức.

        Tham số:
            hypes: Dict cấu hình đọc từ checkpoint
                (`data/checkpoint_loader.load_detector_hypes`). Mọi tham số
                hình học/ngưỡng đều lấy từ đây, không hằng số tự đặt.
            gt_range: Miền lọc hộp dự đoán sau NMS. Mặc định `GT_RANGE_TEST`
                — bản mà official dùng cho `mode='test'/'inference'` và cũng
                là miền ghi trong `configs/resource_optimized.yaml` của dự án.
                Trường này KHÔNG có trong file YAML của checkpoint;
                `opencood/data_utils/datasets/__init__.py` bơm vào lúc dựng
                dataset, nên tự viết lại thì phải tự bơm — thiếu nó
                `post_process` sẽ ném `KeyError: 'GT_RANGE'`.

        Tác dụng phụ:
            Gọi `bootstrap_opencood()` để nạp được các tiện ích official.
            Sao chép `hypes['postprocess']` rồi mới thêm khoá, không sửa
            dict `hypes` mà người gọi truyền vào.
        """
        bootstrap_opencood()
        from opencood.data_utils.post_processor.voxel_postprocessor import (
            VoxelPostprocessor,
        )

        self.hypes = hypes
        self.cav_lidar_range = hypes["preprocess"]["cav_lidar_range"]
        self.gt_range = list(gt_range)
        self.voxelizer = PillarVoxelizer.from_hypes(hypes, train=False)

        tham_so_hau_xu_ly = dict(hypes["postprocess"])
        tham_so_hau_xu_ly["GT_RANGE"] = self.gt_range

        # Hậu xử lý official: sinh anchor + giải mã psm/rm thành box + NMS.
        # train=False để không sinh nhãn huấn luyện.
        self.post_processor = VoxelPostprocessor(tham_so_hau_xu_ly, train=False)
        self.anchor_box = self.post_processor.generate_anchor_box()

        # Bộ nhớ đệm tensor theo thiết bị. Mảng anchor có kích thước
        # (200, 252, 2, 7) ~ 2,8 MB; nếu chuyển từ NumPy sang GPU ở mỗi lần
        # gọi thì riêng việc đó chiếm phần lớn thời gian chạy. Nội dung
        # không đổi giữa các frame nên tạo một lần rồi dùng lại.
        self._anchor_theo_thiet_bi: dict[str, torch.Tensor] = {}
        self._ma_tran_don_vi_theo_thiet_bi: dict[str, torch.Tensor] = {}

    def doc_point_cloud(self, pcd_path: Path) -> np.ndarray:
        """Đọc file `.pcd` thành mảng NumPy `(n_points, 4)`.

        Tham số:
            pcd_path: Đường dẫn file point cloud Ouster.

        Trả về:
            Mảng `(n_points, 4)` float32: x, y, z, intensity.

        Ngoại lệ:
            FileNotFoundError: nếu file không tồn tại (biên hệ thống).
        """
        if not pcd_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy point cloud: {pcd_path}")
        bootstrap_opencood()
        from opencood.utils import pcd_utils

        return pcd_utils.pcd_to_np(str(pcd_path))

    def chuyen_ve_he_agent1(
        self,
        lidar_np: np.ndarray,
        cav_lidar_pose: list[float],
        ego_lidar_pose: list[float],
        sequence_id: str,
        timestamp: str,
        agent_id: int,
    ) -> np.ndarray:
        """Xáo trộn, chuyển point cloud sang hệ agent 1, rồi lọc theo miền.

        Tái hiện đúng 3 bước đầu của `get_item_single_car` trên đường suy
        luận, theo đúng thứ tự (thứ tự có ý nghĩa: xáo trộn TRƯỚC khi lọc
        thì tập điểm sống sót vẫn ngẫu nhiên).

        Với agent 1, `cav_lidar_pose == ego_lidar_pose` nên ma trận biến đổi
        là ma trận đơn vị và point cloud giữ nguyên vị trí — đúng như official.

        Tham số:
            lidar_np: `(n_points, 4)` point cloud thô trong hệ của chính agent.
            cav_lidar_pose: `lidar_pose` 6 phần tử của agent đang xử lý.
            ego_lidar_pose: `lidar_pose` 6 phần tử của agent 1 (receiver).
            sequence_id, timestamp, agent_id: dùng sinh seed xáo trộn xác định.

        Trả về:
            `(n_còn_lại, 4)` point cloud trong hệ agent 1, đã lọc theo
            `cav_lidar_range`. Có thể rỗng nếu mọi điểm nằm ngoài miền.

        Tác dụng phụ:
            Không sửa `lidar_np` truyền vào (thao tác trên bản sao).
        """
        bootstrap_opencood()
        from opencood.utils import box_utils
        from opencood.utils.pcd_utils import mask_points_by_range
        from opencood.utils.transformation_utils import x1_to_x2

        # Xáo trộn bằng seed xác định thay cho RNG toàn cục của official.
        bo_sinh = np.random.default_rng(
            _seed_xac_dinh(sequence_id, timestamp, agent_id)
        )
        lidar_np = lidar_np[bo_sinh.permutation(lidar_np.shape[0])]

        ma_tran = x1_to_x2(cav_lidar_pose, ego_lidar_pose)
        lidar_np[:, :3] = box_utils.project_points_by_matrix_torch(
            lidar_np[:, :3], ma_tran
        )
        return mask_points_by_range(lidar_np, self.cav_lidar_range)

    def voxel_hoa(self, lidar_np: np.ndarray) -> VoxelizedFrame:
        """Voxel hoá point cloud đã ở hệ agent 1 (bọc `PillarVoxelizer`).

        Tham số:
            lidar_np: `(n_points, 4)` đã chuyển hệ và lọc miền.

        Trả về:
            VoxelizedFrame sẵn sàng đưa vào model.
        """
        return self.voxelizer(lidar_np)

    def chay_model(self, model: Any, voxel: VoxelizedFrame, device: str) -> dict:
        """Chạy model trên một agent (batch size 1).

        Tham số:
            model: Model PointPillar đã nạp trọng số
                (`data/checkpoint_loader.load_pretrained_detector`).
            voxel: Kết quả voxel hoá của frame/agent đó.
            device: "cpu" hoặc "cuda", phải trùng thiết bị của `model`.

        Trả về:
            Dict đầu ra của model, gồm `psm` (phân loại) và `rm` (hồi quy).

        Tác dụng phụ:
            Chạy suy luận dưới `torch.no_grad()`; không cập nhật trọng số.
        """
        # Chèn cột batch index 0 vào đầu coords, đúng như `collate_batch_list`
        # của preprocessor official làm.
        coords = np.pad(voxel.voxel_coords, ((0, 0), (1, 0)), constant_values=0)
        data = {
            "processed_lidar": {
                "voxel_features": torch.from_numpy(voxel.voxel_features).to(device),
                "voxel_coords": torch.from_numpy(coords).to(device),
                "voxel_num_points": torch.from_numpy(voxel.voxel_num_points).to(
                    device
                ),
            }
        }
        with torch.no_grad():
            return model(data)

    def hau_xu_ly(self, output: dict) -> tuple[np.ndarray, np.ndarray]:
        """Giải mã đầu ra model thành hộp 3D + điểm tin cậy, đã qua NMS.

        Gọi `VoxelPostprocessor.post_process` với dict **singleton** (đúng
        một agent) — đây chính là cách bản thảo mục 3.1 mô tả để lấy kết quả
        **trước khi hợp nhất box giữa 2 agent**.

        Ma trận biến đổi truyền vào là **MA TRẬN ĐƠN VỊ**, không phải ma
        trận chuyển hệ. Lý do: point cloud đã được chuyển sang hệ agent 1
        từ trước, nên box sinh ra vốn đã ở hệ agent 1. Official cũng làm
        đúng vậy — `collate_batch_test` ghi đè
        `transformation_matrix = np.identity(4)`, khiến `project_box3d` trong
        `post_process` thành phép đồng nhất. Truyền nhầm ma trận chuyển hệ
        ở đây sẽ đẩy toàn bộ box của UAV đi sai chỗ.

        Tham số:
            output: Dict `{'psm': ..., 'rm': ...}` do `chay_model` trả về.

        Trả về:
            Cặp `(boxes_corner, scores)`:
                boxes_corner: `(n_box, 8, 3)` float32, hệ toạ độ agent 1;
                scores: `(n_box,)` float32.
            Cả hai rỗng nếu không có hộp nào vượt ngưỡng.
        """
        # Anchor và ma trận phải nằm cùng thiết bị với đầu ra model, nếu
        # không `torch.matmul` trong `project_box3d` sẽ báo lỗi lệch thiết bị.
        thiet_bi = output["psm"].device
        khoa = str(thiet_bi)
        if khoa not in self._anchor_theo_thiet_bi:
            self._anchor_theo_thiet_bi[khoa] = torch.from_numpy(
                np.array(self.anchor_box)
            ).to(thiet_bi)
            self._ma_tran_don_vi_theo_thiet_bi[khoa] = (
                torch.from_numpy(np.identity(4)).float().to(thiet_bi)
            )

        data_dict = {
            "ego": {
                "transformation_matrix": self._ma_tran_don_vi_theo_thiet_bi[khoa],
                "anchor_box": self._anchor_theo_thiet_bi[khoa],
            }
        }
        hop, diem = self.post_processor.post_process(data_dict, {"ego": output})

        if hop is None or diem is None:
            return (
                np.zeros((0, 8, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        return (
            hop.detach().cpu().numpy().astype(np.float32),
            diem.detach().cpu().numpy().astype(np.float32),
        )

    def xu_ly_mot_agent(
        self,
        model: Any,
        pcd_path: Path,
        cav_lidar_pose: list[float],
        ego_lidar_pose: list[float],
        sequence_id: str,
        timestamp: str,
        agent_id: int,
        device: str = "cpu",
    ) -> DetectedObjects:
        """Chạy trọn chuỗi cho một agent tại một frame: pcd -> hộp 3D.

        Tham số:
            model: Model PointPillar đã nạp trọng số.
            pcd_path: File point cloud Ouster của agent đó.
            cav_lidar_pose: `lidar_pose` của agent đang xử lý.
            ego_lidar_pose: `lidar_pose` của agent 1.
            sequence_id, timestamp, agent_id: danh tính frame (dùng sinh seed).
            device: thiết bị chạy model.

        Trả về:
            DetectedObjects — hộp + điểm tin cậy ở hệ agent 1, kèm 2 chỉ số
            chẩn đoán (số điểm sau lọc, số pillar).
        """
        lidar_np = self.doc_point_cloud(pcd_path)
        lidar_np = self.chuyen_ve_he_agent1(
            lidar_np, cav_lidar_pose, ego_lidar_pose, sequence_id, timestamp, agent_id
        )
        voxel = self.voxel_hoa(lidar_np)

        if len(voxel) == 0:
            return DetectedObjects(
                boxes_corner=np.zeros((0, 8, 3), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                n_points_input=int(lidar_np.shape[0]),
                n_pillars=0,
            )

        output = self.chay_model(model, voxel, device)
        hop, diem = self.hau_xu_ly(output)
        return DetectedObjects(
            boxes_corner=hop,
            scores=diem,
            n_points_input=int(lidar_np.shape[0]),
            n_pillars=len(voxel),
        )
