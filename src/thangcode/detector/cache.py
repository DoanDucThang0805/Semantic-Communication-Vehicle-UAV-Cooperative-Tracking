"""Đọc lại kết quả phát hiện đã cache, thay vì chạy detector lần nữa.

Cache do ``scripts/build_detection_cache.py`` sinh ra. Đọc từ đây nhanh hơn
chạy detector khoảng ba bậc độ lớn (mili-giây so với ~0,6 giây mỗi frame), và
quan trọng hơn: **mọi thí nghiệm dùng chung đúng một tập phát hiện**, nên
chênh lệch giữa các chính sách là do chính sách chứ không phải do detector
chạy lại ra khác.

Cấu trúc cache::

    data_exploration/detections/<split>/<sequence>/<timestamp>.npz
    data_exploration/detections/index_<split>.csv

Mỗi ``.npz`` chứa ``ego_corners``, ``ego_scores``, ``uav_corners``,
``uav_scores``. Hộp của UAV **đã ở hệ toạ độ xe** (point cloud được chuyển hệ
trước khi vào detector -- xem ``docs/01_chuyen_he_toa_do.md``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..dataset import OUTPUT_ROOT
from .pointpillar import Detections

CACHE_ROOT = OUTPUT_ROOT / "detections"


@dataclass(frozen=True)
class CachedFrame:
    """Kết quả phát hiện của một frame, đọc lại từ cache.

    Attributes:
        sequence: Tên sequence.
        timestamp: Mốc thời gian, dùng làm khoá ghép 2 agent.
        ego: Hộp do xe phát hiện.
        uav: Hộp do UAV phát hiện, đã ở hệ toạ độ xe.
        agent_distance_m: Khoảng cách 2 agent -- một trong 16 đặc trưng chính sách.
        n_uav_points_used: Số điểm UAV lọt vào miền detector; 0 là dấu hiệu
            transform hoặc pose có vấn đề.
    """

    sequence: str
    timestamp: str
    ego: Detections
    uav: Detections
    agent_distance_m: float
    n_uav_points_used: int


class DetectionCache:
    """Truy cập cache phát hiện của một split."""

    def __init__(self, split: str, root: Path = CACHE_ROOT):
        """Mở cache và nạp chỉ mục.

        Args:
            split: ``"val"`` hoặc ``"train"``.
            root: Thư mục gốc chứa cache.

        Raises:
            FileNotFoundError: Nếu chưa có chỉ mục -- tức chưa chạy
                ``build_detection_cache.py`` cho split này.
        """
        self.split = split
        self.root = Path(root)
        index_path = self.root / f"index_{split}.csv"
        if not index_path.is_file():
            raise FileNotFoundError(
                f"Chưa có cache cho split={split}: {index_path}\n"
                f"Chạy trước: python src/thangcode/scripts/build_detection_cache.py "
                f"--split {split}"
            )
        self.index = pd.read_csv(
            index_path, dtype={"sequence": str, "timestamp": str}
        ).sort_values(["sequence", "timestamp"], key=self._sort_key)

    @staticmethod
    def _sort_key(column: pd.Series) -> pd.Series:
        """Sắp timestamp theo giá trị số, không theo thứ tự chuỗi.

        Thứ tự thời gian phải đúng thì vận tốc lấy bằng sai phân mới có nghĩa.
        """
        if column.name == "timestamp":
            return column.astype(float)
        return column

    def sequences(self) -> list[str]:
        """Các sequence có trong cache, đã sắp xếp."""
        return sorted(self.index["sequence"].unique())

    def _path(self, sequence: str, timestamp: str) -> Path:
        return self.root / self.split / sequence / f"{timestamp}.npz"

    def frames(self, sequence: str, limit: int | None = None) -> list[CachedFrame]:
        """Đọc toàn bộ frame của một sequence, **theo đúng thứ tự thời gian**.

        Args:
            sequence: Tên sequence.
            limit: Nếu đặt, chỉ lấy bấy nhiêu frame đầu.

        Returns:
            Danh sách :class:`CachedFrame`.
        """
        rows = self.index[self.index["sequence"] == sequence]
        if limit is not None:
            rows = rows.head(limit)

        frames: list[CachedFrame] = []
        for row in rows.itertuples(index=False):
            path = self._path(row.sequence, row.timestamp)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Chỉ mục có {row.sequence}/{row.timestamp} nhưng thiếu file {path}. "
                    "Cache không nhất quán -- chạy lại build_detection_cache.py."
                )
            with np.load(path) as data:
                ego = Detections(data["ego_corners"], data["ego_scores"])
                uav = Detections(data["uav_corners"], data["uav_scores"])
            frames.append(
                CachedFrame(
                    sequence=row.sequence,
                    timestamp=row.timestamp,
                    ego=ego,
                    uav=uav,
                    agent_distance_m=float(row.agent_distance_m),
                    n_uav_points_used=int(row.n_uav_points_used),
                )
            )
        return frames

    def summary(self) -> dict:
        """Vài con số tổng quan, để kiểm tra nhanh cache có hợp lý không."""
        return {
            "split": self.split,
            "n_sequences": int(self.index["sequence"].nunique()),
            "n_frames": int(len(self.index)),
            "total_ego": int(self.index["n_ego"].sum()),
            "total_uav": int(self.index["n_uav"].sum()),
            "frames_with_zero_uav_points": int(
                (self.index["n_uav_points_used"] == 0).sum()
            ),
        }
