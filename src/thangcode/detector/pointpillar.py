"""Chạy detector PointPillar chính thức của V2U4Real trên point cloud một agent.

Đây là hiện thực của công thức (1) trong mục 3.1 bản thảo::

    Z^a = g_ω(X^a),   a ∈ {receiver, sender}

trong đó ``g_ω`` là **cùng một** mạng với **cùng một** bộ trọng số cho cả 2
agent -- không phải 2 detector huấn luyện riêng. Trọng số lấy từ checkpoint
"Late Fusion -- PointPillar" của model zoo chính thức.

Điểm then chốt của mục 3.1: hậu xử lý được gọi **riêng cho từng agent**
(singleton post-processing) và hộp được lưu lại **trước khi** hợp nhất chéo
agent. Nhờ vậy ta có đúng thứ đề tài cần: quan sát riêng của từng agent, cùng
trọng số, chưa bị trộn -- để tầng chính sách quyết định tin nào đáng gửi.

Về hệ tọa độ: bản thảo mô tả ``LateFusionDataset`` đưa point cloud của mỗi
agent về hệ agent-1 **trước** khi tiền xử lý. Ở đây ta làm tường minh bằng
:func:`thangcode.core.geometry.pose_to_pose` rồi mới đưa vào detector, nên kết
quả cũng nằm trong hệ receiver, và bước transform kiểm chứng được độc lập
(xem ``tests/test_thangcode_geometry.py``).

Toàn bộ phần mạng, anchor và hậu xử lý đều dùng code chính thức trong
``V2U4Real/opencood``; module này chỉ nối dây và thay bước voxel hoá (xem
``thangcode.detector.voxelize`` để biết vì sao).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .voxelize import PillarVoxelizer

# Miền giữ lại hộp dự đoán, chép nguyên từ
# ``V2U4Real/opencood/data_utils/datasets/__init__.py`` (GT_RANGE_TRAIN_VAL và
# GT_RANGE_TEST). Không import trực tiếp vì module đó kéo theo LateFusionDataset,
# vốn cần ``spconv`` -- thứ không cài được trên máy ARM này.
GT_RANGE_TRAIN_VAL = [-100.8, -80, -4, 100.8, 80, 4]
GT_RANGE_TEST = [-15, -80, -4, 100, 80, 4]


def _patch_matplotlib_get_cmap() -> None:
    """Khôi phục ``matplotlib.cm.get_cmap`` cho code cũ của opencood.

    Hàm này bị gỡ khỏi matplotlib từ bản 3.9. Module trực quan hoá của opencood
    vẫn gọi nó ở cấp module, và nó bị kéo theo khi import post-processor, nên
    thiếu là không nạp được detector.

    Vá tại đây thay vì sửa file trong ``V2U4Real/`` để repo chính thức giữ
    nguyên đúng bản gốc đã clone.
    """
    import matplotlib
    import matplotlib.cm

    if not hasattr(matplotlib.cm, "get_cmap"):
        matplotlib.cm.get_cmap = lambda name=None, lut=None: matplotlib.colormaps[
            name if name is not None else matplotlib.rcParams["image.cmap"]
        ]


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


class PointPillarDetector:
    """Nạp checkpoint PointPillar chính thức và chạy suy luận cho từng agent."""

    def __init__(
        self,
        repo_dir: Path,
        model_dir: Path,
        config_name: str | None = None,
        device: str = "auto",
        mode: str = "test",
    ):
        """Nạp cấu hình, dựng mạng và nạp trọng số.

        Args:
            repo_dir: Thư mục repo V2U4Real đã clone (chứa gói ``opencood``).
            model_dir: Thư mục checkpoint, chứa file ``.pth`` và file cấu hình.
            config_name: Tên file cấu hình trong ``model_dir``. Mặc định tự tìm
                ``config.yaml``, nếu không có thì lấy file ``.yaml`` duy nhất.
            device: ``"auto"``, ``"cuda"`` hoặc ``"cpu"``.
            mode: ``"test"`` hoặc ``"val"``. Quyết định ``GT_RANGE`` -- miền
                không gian mà hộp dự đoán được giữ lại. Dùng đúng hằng số của
                opencood: val giữ toàn bộ tầm LiDAR, test thu hẹp phía sau xe.
                Mặc định ``"test"``, khớp chế độ suy luận của pipeline gốc.

        Raises:
            FileNotFoundError: Nếu không thấy gói ``opencood`` hoặc file cấu hình.
            ValueError: Nếu checkpoint không phải cấu hình late-fusion.
        """
        import sys

        repo_dir = Path(repo_dir).resolve()
        model_dir = Path(model_dir).resolve()
        if not (repo_dir / "opencood").is_dir():
            raise FileNotFoundError(f"Không thấy gói opencood trong {repo_dir}")
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        _patch_matplotlib_get_cmap()

        import torch
        import opencood.hypes_yaml.yaml_utils as yaml_utils
        from opencood.data_utils.post_processor import build_postprocessor
        from opencood.tools import train_utils

        self._torch = torch
        config_path = self._resolve_config(model_dir, config_name)
        hypes = yaml_utils.load_yaml(str(config_path))

        core_method = str(hypes.get("fusion", {}).get("core_method", ""))
        if "late" not in core_method.lower():
            raise ValueError(
                f"Checkpoint không phải late-fusion (fusion.core_method={core_method!r}). "
                "Mục 3.1 bản thảo yêu cầu đúng checkpoint late-fusion."
            )
        self.hypes = hypes

        preprocess = hypes["preprocess"]
        self.voxelizer = PillarVoxelizer(
            voxel_size=preprocess["args"]["voxel_size"],
            coors_range=preprocess["cav_lidar_range"],
            max_points_per_voxel=preprocess["args"]["max_points_per_voxel"],
            max_num_voxels=preprocess["args"]["max_voxel_test"],
            num_point_features=4,
        )
        self.lidar_range = np.asarray(preprocess["cav_lidar_range"], dtype=float)

        self.device = torch.device(
            "cuda"
            if (device == "cuda" or (device == "auto" and torch.cuda.is_available()))
            else "cpu"
        )
        model = train_utils.create_model(hypes)
        _, model = train_utils.load_saved_model(str(model_dir), model)
        self.model = model.to(self.device).eval()

        # ``GT_RANGE`` do build_dataset của opencood chèn vào lúc chạy; ở đây
        # không dùng build_dataset (nó kéo theo spconv) nên phải tự chèn, lấy
        # đúng hằng số của repo chính thức.
        postprocess_params = dict(hypes["postprocess"])
        postprocess_params["GT_RANGE"] = (
            GT_RANGE_TEST if mode.lower() in {"test", "predict", "inference"}
            else GT_RANGE_TRAIN_VAL
        )
        self.gt_range = list(postprocess_params["GT_RANGE"])
        self.post_processor = build_postprocessor(postprocess_params, train=False)
        # Anchor cố định theo cấu hình nên chỉ cần dựng một lần. Chuyển sang
        # tensor vì hậu xử lý gọi ``.cuda()`` trên nó -- trong pipeline gốc
        # việc chuyển đổi này do ``collate_batch_test`` của dataset đảm nhiệm.
        self._anchor_box = torch.from_numpy(
            np.asarray(self.post_processor.generate_anchor_box(), dtype=np.float32)
        )

    @staticmethod
    def _resolve_config(model_dir: Path, config_name: str | None) -> Path:
        """Tìm file cấu hình đi kèm checkpoint."""
        if config_name:
            path = model_dir / config_name
            if not path.is_file():
                raise FileNotFoundError(path)
            return path
        default = model_dir / "config.yaml"
        if default.is_file():
            return default
        candidates = sorted(model_dir.glob("*.yaml"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Không xác định được file cấu hình trong {model_dir}: {candidates}"
            )
        return candidates[0]

    def _to_batch(self, points: np.ndarray) -> dict:
        """Voxel hoá rồi đóng gói thành dict đúng dạng mạng chính thức chờ đợi."""
        torch = self._torch
        batch = self.voxelizer(points)
        # Cột batch index được thêm vào đầu -> coords thành [batch, z, y, x],
        # đúng cách collate_batch_test của opencood tạo ra.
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
        torch = self._torch
        empty = Detections(
            corners=np.zeros((0, 8, 3), dtype=np.float32),
            scores=np.zeros((0,), dtype=np.float32),
        )
        if len(points) == 0:
            return empty

        processed = self._to_batch(points)
        if len(processed["voxel_num_points"]) == 0:
            return empty

        cav_content = {
            "processed_lidar": processed,
            "anchor_box": self._anchor_box,
            # Hộp đã ở hệ receiver nên không cần chiếu thêm lần nữa.
            "transformation_matrix": torch.eye(4, device=self.device),
            "record_len": torch.tensor([1], device=self.device),
        }
        with torch.no_grad():
            raw_output = self.model(cav_content)
            # Hậu xử lý với dict chỉ một agent -- chính là "singleton
            # post-processing" mà mục 3.1 mô tả, cho ra hộp TRƯỚC khi hợp nhất.
            boxes, scores = self.post_processor.post_process(
                {"ego": cav_content}, {"ego": raw_output}
            )

        if boxes is None or scores is None or len(scores) == 0:
            return empty
        return Detections(
            corners=boxes.detach().cpu().numpy().astype(np.float32),
            scores=scores.detach().cpu().numpy().astype(np.float32).reshape(-1),
        )
