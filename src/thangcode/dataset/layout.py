"""Duyệt cấu trúc thư mục dataset V2U4Real và ghép frame giữa 2 agent.

Đây là nơi **duy nhất** biết dataset được sắp xếp thế nào trên đĩa::

    data/v2u4real_dataset/<split>/<sequence>/<agent>/ouster/<timestamp>.pcd
    data/v2u4real_dataset/<split>/<sequence>/<agent>/yaml/ouster/<timestamp>.yaml

với ``split`` ∈ {train, val, test}, ``agent`` = 1 (xe) hoặc 2 (UAV).

Gom về một chỗ để các script không phải lặp lại logic tìm file, và khi cấu
trúc dataset đổi thì chỉ phải sửa ở đây.

Chỉ xử lý LiDAR **Ouster**: M1/Ruby tuy có trên đĩa nhưng nằm ngoài phạm vi
thí nghiệm đã khoá của dự án.

Lưu ý về split ``test``: các sequence test của V2U4Real **không có thư mục
yaml** (nhãn không công khai), nên :func:`paired_frames` sẽ trả về danh sách
rỗng cho split đó. Đây là đặc điểm của dataset, không phải lỗi.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = PROJECT_ROOT / "data" / "v2u4real_dataset"
OUTPUT_ROOT = PROJECT_ROOT / "data_exploration"

LIDAR = "ouster"
EGO_AGENT = 1
UAV_AGENT = 2


@dataclass(frozen=True)
class FramePair:
    """Một thời điểm mà **cả 2 agent** đều có dữ liệu.

    Attributes:
        split: ``train``/``val``/``test``.
        sequence: Tên sequence, ví dụ ``2025-07-17-16-12_1``.
        timestamp: Phần tên file dùng chung, ví dụ ``1752740121.4``.
        ego_yaml / uav_yaml: Đường dẫn annotation của từng agent.
        ego_pcd / uav_pcd: Đường dẫn point cloud tương ứng (có thể không tồn
            tại nếu chỉ tải nhãn).
    """

    split: str
    sequence: str
    timestamp: str
    ego_yaml: Path
    uav_yaml: Path
    ego_pcd: Path
    uav_pcd: Path


def agent_dir(split: str, sequence: str, agent: int) -> Path:
    """Thư mục gốc của một agent trong một sequence."""
    return DATASET_ROOT / split / sequence / str(agent)


def pcd_path(split: str, sequence: str, agent: int, timestamp: str) -> Path:
    """Đường dẫn file point cloud Ouster của một agent tại một timestamp."""
    return agent_dir(split, sequence, agent) / LIDAR / f"{timestamp}.pcd"


def yaml_path(split: str, sequence: str, agent: int, timestamp: str) -> Path:
    """Đường dẫn file annotation Ouster của một agent tại một timestamp."""
    return agent_dir(split, sequence, agent) / "yaml" / LIDAR / f"{timestamp}.yaml"


def matching_yaml_path(pcd_file: Path) -> Path:
    """Suy ra đường dẫn YAML từ đường dẫn PCD (giữ nguyên agent/sensor/timestamp).

    Hàm chỉ dựng đường dẫn, không kiểm tra tồn tại -- để nơi gọi báo lỗi rõ
    ràng hơn về ngữ cảnh.
    """
    sensor = pcd_file.parent.name
    agent_root = pcd_file.parent.parent
    return agent_root / "yaml" / sensor / f"{pcd_file.stem}.yaml"


def available_splits() -> list[str]:
    """Các split thực sự có trên đĩa (dataset có thể tải chưa đủ)."""
    if not DATASET_ROOT.is_dir():
        return []
    return sorted(
        path.name
        for path in DATASET_ROOT.iterdir()
        if path.is_dir() and path.name in {"train", "val", "test"}
    )


def sequences(split: str) -> list[str]:
    """Tên các sequence trong một split, đã sắp xếp."""
    split_dir = DATASET_ROOT / split
    if not split_dir.is_dir():
        return []
    return sorted(path.name for path in split_dir.iterdir() if path.is_dir())


def paired_frames(
    split: str, sequence: str, limit: int | None = None
) -> list[FramePair]:
    """Các frame mà cả 2 agent cùng có annotation, sắp theo thời gian.

    Ghép bằng timestamp trùng khớp trong tên file -- đây là quy tắc đồng bộ
    của dataset. Sắp xếp theo giá trị số của timestamp (không phải thứ tự
    chuỗi) để đúng trình tự thời gian.

    Args:
        split: ``train``/``val``/``test``.
        sequence: Tên sequence.
        limit: Nếu đặt, chỉ lấy tối đa bấy nhiêu frame đầu tiên.
    """
    ego_yaml_dir = agent_dir(split, sequence, EGO_AGENT) / "yaml" / LIDAR
    if not ego_yaml_dir.is_dir():
        return []

    frames: list[FramePair] = []
    for ego_yaml in sorted(ego_yaml_dir.glob("*.yaml"), key=lambda p: float(p.stem)):
        timestamp = ego_yaml.stem
        uav_yaml = yaml_path(split, sequence, UAV_AGENT, timestamp)
        if not uav_yaml.is_file():
            continue
        frames.append(
            FramePair(
                split=split,
                sequence=sequence,
                timestamp=timestamp,
                ego_yaml=ego_yaml,
                uav_yaml=uav_yaml,
                ego_pcd=pcd_path(split, sequence, EGO_AGENT, timestamp),
                uav_pcd=pcd_path(split, sequence, UAV_AGENT, timestamp),
            )
        )
        if limit is not None and len(frames) >= limit:
            break
    return frames


def iter_paired_frames(split: str, limit: int | None = None) -> list[FramePair]:
    """Như :func:`paired_frames` nhưng trải đều qua **mọi** sequence của split."""
    frames: list[FramePair] = []
    for sequence in sequences(split):
        remaining = None if limit is None else limit - len(frames)
        if remaining is not None and remaining <= 0:
            break
        frames.extend(paired_frames(split, sequence, limit=remaining))
    return frames


def longest_sequence(split: str) -> str | None:
    """Sequence có nhiều frame ghép cặp nhất -- hợp lý nhất để chạy tracking.

    Trả về ``None`` nếu split không có sequence nào ghép cặp được (ví dụ
    ``test``, vốn không có annotation).
    """
    best_name, best_count = None, 0
    for sequence in sequences(split):
        count = len(paired_frames(split, sequence))
        if count > best_count:
            best_name, best_count = sequence, count
    return best_name


def sample_pcd(split: str, agent: int) -> Path | None:
    """Chọn một file PCD đại diện của split/agent, ổn định giữa các lần chạy.

    Lấy phần tử giữa danh sách đã sắp xếp: cho script chạy được mà không cần
    tham số, nhưng vẫn ra cùng kết quả nếu dataset không đổi.
    """
    candidates = sorted(DATASET_ROOT.glob(f"{split}/*/{agent}/{LIDAR}/*.pcd"))
    return candidates[len(candidates) // 2] if candidates else None
