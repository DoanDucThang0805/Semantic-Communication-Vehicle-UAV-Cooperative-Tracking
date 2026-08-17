"""agent_state.py — Đọc `ego_speed` và `lidar_pose` của hai agent theo từng frame.

Thuộc: Nhóm 1, WI-1.4 (bổ sung ngoài kế hoạch gốc — xem ghi chú dưới).
Định nghĩa gốc: bản thảo Bảng 2 (feature 6 "receiver speed", feature 12
"agent distance") và mục 6.1 (bản thảo tự liệt kê một unit test tên
*"pose-derived vehicle-UAV distance"*, xác nhận nguồn là pose).

⚠️ **VÌ SAO CÓ MODULE NÀY DÙ KẾ HOẠCH GỐC KHÔNG CÓ:**
    Kế hoạch ban đầu giả định mọi thứ Nhóm 3 cần đều nằm trong detector
    cache (WI-1.1). Khi hiện thực feature 6 và 12 mới lộ ra là không:
    cache chỉ chứa hộp phát hiện, còn `ego_speed` và `lidar_pose` nằm trong
    YAML annotation. Đây là **thiếu sót của kế hoạch**, không phải phát sinh
    yêu cầu mới, nên bổ sung một module đọc riêng thay vì nhét vào cache
    (cache là đầu ra của detector, trộn metadata pose vào sẽ làm mờ ranh
    giới trách nhiệm và buộc phải chạy lại 122 phút export nếu đổi ý).

Ràng buộc G0 — quan trọng:
    File YAML này **cũng chứa khoá `vehicles`, tức ground truth**. Module
    này chỉ đọc `ego_speed` và `lidar_pose`, **tuyệt đối không đọc
    `vehicles`**. Ground truth chỉ được lấy qua `data.gt_extractor` (WI-1.3)
    và chỉ đi vào `main_code.labels`.

    Hai đại lượng lấy ở đây là **thông tin của chính bên nhận về bản thân
    nó** (tốc độ và tư thế của mình, tư thế của UAV đang liên lạc) — thứ mà
    một hệ thống thật đương nhiên biết, không phải nhãn. Vì vậy chúng hợp lệ
    trong 16 đặc trưng online.

Ràng buộc dữ liệu:
    Đọc đĩa. Có nhớ đệm theo sequence để mỗi file YAML chỉ được phân tích
    một lần trong toàn bộ một lần chạy.

Tác dụng phụ:
    Chỉ đọc, không ghi.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from main_code.core.paths import (
    RECEIVER_AGENT_ID,
    SENDER_AGENT_ID,
    sequence_yaml_dir,
)
from main_code.data.sequence_manifest import liet_ke_frame_dung_duoc

try:  # Bộ phân tích YAML viết bằng C, nhanh hơn nhiều lần bản thuần Python.
    from yaml import CSafeLoader as _Loader
except ImportError:  # pragma: no cover - phụ thuộc bản build của PyYAML
    from yaml import SafeLoader as _Loader  # type: ignore[assignment]


@dataclass(frozen=True)
class TrangThaiAgent:
    """Trạng thái tự thân của hai agent tại MỘT frame.

    Ràng buộc:
        Bất biến. Ba trường đều là thông tin bên nhận biết được trong thực
        tế triển khai — không có gì thuộc ground truth (ràng buộc G0).
    """

    ego_speed_kmh: float
    """`ego_speed` của agent 1 (xe nhận), **đơn vị km/h** — đã kiểm chứng
    bằng cách đối chiếu với độ dịch chuyển `lidar_pose` giữa hai frame liên
    tiếp (tỉ số đo được 3,602). Quy đổi sang m/s là việc của feature 6."""

    receiver_pose: np.ndarray
    """`lidar_pose` của agent 1, `[x, y, z, roll, pitch, yaw]`."""

    sender_pose: np.ndarray
    """`lidar_pose` của agent 2 (UAV)."""


class AgentStateReader:
    """Đọc và nhớ đệm trạng thái hai agent cho từng sequence.

    Ràng buộc:
        Chỉ nạp `ego_speed` và `lidar_pose`. Khoá `vehicles` trong cùng file
        YAML **không bao giờ** được chạm tới ở đây (ràng buộc G0).

        Nhớ đệm theo sequence: gọi `nap_sequence` cho sequence mới sẽ **giải
        phóng** đệm của sequence trước, vì vòng lặp chính (WI-6.1) duyệt
        tuần tự nên không bao giờ cần hai sequence cùng lúc.
    """

    def __init__(self) -> None:
        """Khởi tạo với đệm rỗng."""
        self._sequence_hien_tai: str | None = None
        self._theo_frame: dict[int, TrangThaiAgent] = {}

    def _doc_mot_yaml(self, sequence_dir: Path, agent_id: int, timestamp: str) -> dict:
        """Nạp một file YAML annotation.

        Tham số:
            sequence_dir: Thư mục sequence.
            agent_id: 1 (xe) hoặc 2 (UAV).
            timestamp: Tên file không có đuôi.

        Trả về:
            Nội dung YAML đã phân tích.

        Ngoại lệ:
            FileNotFoundError: nếu file không tồn tại.
        """
        duong_dan = sequence_yaml_dir(sequence_dir, agent_id) / f"{timestamp}.yaml"
        with duong_dan.open("r", encoding="utf-8") as f:
            return yaml.load(f, Loader=_Loader)

    def nap_sequence(self, sequence_dir: Path) -> None:
        """Nạp toàn bộ trạng thái agent của một sequence vào đệm.

        Duyệt **đúng danh sách frame** mà `liet_ke_frame_dung_duoc` trả về —
        cùng hàm mà WI-1.1 (export) và WI-1.3 (ground truth) đã dùng — nên
        `frame_id` khớp tuyệt đối giữa ba nguồn. Đã kiểm chứng bằng phép thử
        phản chứng: dịch `frame_id` đi +-1 làm khoảng cách candidate-GT xấu
        đi đối xứng, cực tiểu rơi đúng tại 0.

        Tham số:
            sequence_dir: Thư mục sequence cần nạp.

        Tác dụng phụ:
            Đọc đĩa và thay thế đệm hiện có.
        """
        if self._sequence_hien_tai == sequence_dir.name:
            return

        theo_frame: dict[int, TrangThaiAgent] = {}
        for frame_id, timestamp in enumerate(liet_ke_frame_dung_duoc(sequence_dir)):
            y_xe = self._doc_mot_yaml(sequence_dir, RECEIVER_AGENT_ID, timestamp)
            y_uav = self._doc_mot_yaml(sequence_dir, SENDER_AGENT_ID, timestamp)
            theo_frame[frame_id] = TrangThaiAgent(
                ego_speed_kmh=float(y_xe["ego_speed"]),
                receiver_pose=np.asarray(y_xe["lidar_pose"], dtype=np.float64),
                sender_pose=np.asarray(y_uav["lidar_pose"], dtype=np.float64),
            )

        self._sequence_hien_tai = sequence_dir.name
        self._theo_frame = theo_frame

    def lay(self, sequence_dir: Path, frame_id: int) -> TrangThaiAgent:
        """Lấy trạng thái hai agent tại một frame, tự nạp sequence nếu cần.

        Tham số:
            sequence_dir: Thư mục sequence.
            frame_id: Số thứ tự frame trong sequence, bắt đầu từ 0.

        Trả về:
            `TrangThaiAgent` của frame đó.

        Ngoại lệ:
            KeyError: nếu `frame_id` không nằm trong danh sách frame dùng
                được của sequence — dấu hiệu vòng lặp gọi đang lệch nguồn.
        """
        self.nap_sequence(sequence_dir)
        if frame_id not in self._theo_frame:
            raise KeyError(
                f"Frame {frame_id} không có trong sequence '{sequence_dir.name}' "
                f"(sequence này có {len(self._theo_frame)} frame dùng được)."
            )
        return self._theo_frame[frame_id]
