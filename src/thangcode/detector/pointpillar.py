"""Chạy detector PointPillar trên point cloud của một agent.

Đây là hiện thực của công thức (1) trong mục 3.1 bản thảo::

    Z^a = g_ω(X^a),   a ∈ {receiver, sender}

trong đó ``g_ω`` là **cùng một** mạng với **cùng một** bộ trọng số cho cả 2
agent -- không phải 2 detector huấn luyện riêng. Trọng số lấy từ checkpoint
"Late Fusion -- PointPillar" của model zoo chính thức.

Điểm then chốt của mục 3.1: hậu xử lý chạy **riêng cho từng agent** (singleton
post-processing) và hộp được trả về **trước khi** hợp nhất chéo agent. Nhờ vậy
ta có đúng thứ đề tài cần -- quan sát riêng của từng agent, cùng trọng số, chưa
bị trộn -- để tầng chính sách quyết định tin nào đáng gửi.

Gói ``thangcode`` **tự chủ hoàn toàn**: kiến trúc mạng, sinh anchor, giải mã
hộp và NMS đều viết trong ``thangcode.detector`` (các module ``model``,
``postprocess``, ``boxes``, ``config``, ``voxelize``), không import gì từ repo
``V2U4Real``. Repo đó chỉ còn dùng để đối chiếu khi kiểm thử.

Về hệ tọa độ: bản thảo mô tả ``LateFusionDataset`` đưa point cloud của mỗi
agent về hệ agent-1 **trước** khi tiền xử lý. Ở đây làm tường minh bằng
:func:`thangcode.core.geometry.pose_to_pose` rồi mới đưa vào detector, nên kết
quả cũng nằm trong hệ receiver và bước transform kiểm chứng được độc lập.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import load_detector_config, resolve_config_path
from .model import PointPillar
from .postprocess import decode_detections, generate_anchors
from .voxelize import PillarVoxelizer


@dataclass(frozen=True)
class Detections:
    """Kết quả phát hiện của một agent tại một frame.

    Attributes:
        corners: ``(n, 8, 3)`` -- 8 đỉnh của từng hộp 3D, hệ tọa độ receiver.
        scores: ``(n,)`` -- độ tin cậy trong [0, 1], dùng làm đặc trưng
            ``sender_confidence`` ở tầng chính sách.
    """

    corners: np.ndarray
    scores: np.ndarray

    def __len__(self) -> int:
        return len(self.scores)

    @property
    def centers(self) -> np.ndarray:
        """Tâm từng hộp, ``(n, 3)`` -- trung bình 8 đỉnh."""
        if len(self) == 0:
            return np.zeros((0, 3), dtype=float)
        return self.corners.mean(axis=1)

    @property
    def dimensions(self) -> np.ndarray:
        """Kích thước bao ``(n, 3)`` theo trục x/y/z."""
        if len(self) == 0:
            return np.zeros((0, 3), dtype=float)
        return self.corners.max(axis=1) - self.corners.min(axis=1)


class PointPillarDetector:
    """Nạp checkpoint PointPillar chính thức và chạy suy luận cho từng agent."""

    def __init__(
        self,
        model_dir: Path,
        config_name: str | None = None,
        device: str = "auto",
        mode: str = "test",
    ):
        """Nạp cấu hình, dựng mạng và nạp trọng số.

        Args:
            model_dir: Thư mục checkpoint, chứa file ``.pth`` và file cấu hình.
            config_name: Tên file cấu hình trong ``model_dir``. Mặc định tự tìm
                ``config.yaml``, nếu không có thì lấy file ``.yaml`` duy nhất.
            device: ``"auto"``, ``"cuda"`` hoặc ``"cpu"``.
            mode: ``"test"`` hoặc ``"val"``; quyết định miền giữ hộp ``GT_RANGE``.

        Raises:
            FileNotFoundError: Nếu không thấy file cấu hình hoặc file trọng số.
            ValueError: Nếu checkpoint không phải cấu hình late-fusion.
        """
        model_dir = Path(model_dir).resolve()
        self.config_path = resolve_config_path(model_dir, config_name)
        self.params = load_detector_config(self.config_path, mode=mode)

        preprocess = self.params["preprocess"]
        self.voxelizer = PillarVoxelizer(
            voxel_size=preprocess["args"]["voxel_size"],
            coors_range=preprocess["cav_lidar_range"],
            max_points_per_voxel=preprocess["args"]["max_points_per_voxel"],
            max_num_voxels=preprocess["args"]["max_voxel_test"],
            num_point_features=4,
        )
        self.lidar_range = list(preprocess["cav_lidar_range"])
        self.gt_range = list(self.params["postprocess"]["GT_RANGE"])

        postprocess = self.params["postprocess"]
        self.order = postprocess["order"]
        self.score_threshold = postprocess["target_args"]["score_threshold"]
        self.nms_threshold = postprocess["nms_thresh"]

        self.device = torch.device(
            "cuda"
            if (device == "cuda" or (device == "auto" and torch.cuda.is_available()))
            else "cpu"
        )
        self.model = PointPillar(self.params["model"]["args"]).to(self.device).eval()
        self.checkpoint_path = self._load_weights(model_dir)

        anchors = generate_anchors(postprocess["anchor_args"], self.order)
        self._anchors = torch.from_numpy(anchors.astype(np.float32)).to(self.device)

    def _load_weights(self, model_dir: Path) -> Path:
        """Nạp trọng số từ file ``.pth`` trong thư mục checkpoint.

        Dùng ``strict=True``: nếu kiến trúc viết lại lệch dù chỉ một tham số
        thì báo lỗi ngay, thay vì im lặng chạy với trọng số khởi tạo ngẫu nhiên
        và cho ra kết quả vô nghĩa.
        """
        candidates = sorted(model_dir.glob("*.pth"))
        if not candidates:
            raise FileNotFoundError(f"Không thấy file .pth nào trong {model_dir}")
        # Ưu tiên epoch lớn nhất khi có nhiều file net_epochN.pth.
        checkpoint_path = max(candidates, key=lambda p: (len(p.stem), p.stem))
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(state_dict, dict):
            state_dict = state_dict.state_dict()
        state_dict = state_dict.get("state_dict", state_dict)
        self.model.load_state_dict(state_dict, strict=True)
        return checkpoint_path

    def _to_batch(self, points: np.ndarray) -> dict:
        """Voxel hoá rồi đóng gói thành dict đúng dạng mạng chờ đợi."""
        batch = self.voxelizer(points)
        # Thêm cột chỉ số batch ở đầu -> coords thành [batch, z, y, x].
        coords = np.pad(batch.coordinates, ((0, 0), (1, 0)), constant_values=0)
        return {
            "voxel_features": torch.from_numpy(batch.voxels).to(self.device),
            "voxel_coords": torch.from_numpy(coords).to(self.device),
            "voxel_num_points": torch.from_numpy(batch.num_points).to(self.device),
        }

    def detect(self, points: np.ndarray) -> Detections:
        """Chạy detector trên point cloud của **một** agent.

        Args:
            points: ``(n, 4)`` gồm x, y, z, intensity, đã ở hệ tọa độ receiver.

        Returns:
            :class:`Detections`. Rỗng nếu không phát hiện được gì -- đây là kết
            quả hợp lệ, khác hẳn với "chưa chạy".
        """
        empty = Detections(
            corners=np.zeros((0, 8, 3), dtype=np.float32),
            scores=np.zeros((0,), dtype=np.float32),
        )
        if len(points) == 0:
            return empty

        processed = self._to_batch(points)
        if len(processed["voxel_num_points"]) == 0:
            return empty

        with torch.no_grad():
            output = self.model({"processed_lidar": processed})
            corners, scores = decode_detections(
                psm=output["psm"],
                rm=output["rm"],
                anchors=self._anchors,
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                order=self.order,
                gt_range=self.gt_range,
            )

        if len(scores) == 0:
            return empty
        return Detections(
            corners=corners.detach().cpu().numpy().astype(np.float32),
            scores=scores.detach().cpu().numpy().astype(np.float32).reshape(-1),
        )
