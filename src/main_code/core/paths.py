"""paths.py — Bố cục thư mục dự án: dataset, checkpoint, repo V2U4Real, output.

Thuộc: Nhóm 0 (work_breakdown.md, mục "Chuẩn code khi triển khai" điểm 4 —
không hard-code đường dẫn rải rác trong logic nghiệp vụ).

Vai trò:
    Nguồn duy nhất định nghĩa vị trí mọi thứ trên đĩa: gốc dự án, thư mục
    dataset V2U4Real và 3 split con, repo V2U4Real chính thức, thư mục
    checkpoint PointPillar, thư mục output trung gian. Mọi module khác lấy
    đường dẫn từ đây thay vì tự ghép chuỗi.

    Các hằng số ở đây KHÔNG kiểm tra sự tồn tại lúc import (để module vẫn
    import được trên máy chưa có dữ liệu, phục vụ chạy test). Việc kiểm tra
    tồn tại là trách nhiệm của các hàm resolve_* — chúng validate tại biên
    và raise lỗi rõ ràng, đúng chuẩn "chỉ validate ở biên hệ thống".

Phụ thuộc module nội bộ:
    main_code.core.constants (LIDAR_TYPE).

Không được phụ thuộc ngược:
    Không import bất kỳ subpackage nào khác của main_code.

Ràng buộc dữ liệu:
    Chỉ trỏ tới dữ liệu LiDAR Ouster (feature_plan.md mục 0) — các hàm
    dựng đường dẫn cảm biến trong module này không nhận "ruby"/"m1".

Tác dụng phụ:
    Không có — chỉ tính toán đường dẫn, không tạo/xóa thư mục.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from main_code.core.constants import LIDAR_TYPE

# ---------------------------------------------------------------------------
# 1. Các mốc thư mục cố định
# ---------------------------------------------------------------------------

# paths.py nằm ở <gốc>/src/main_code/core/paths.py -> lùi 3 cấp ra gốc dự án.
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]

# Repo V2U4Real chính thức (clone riêng, có .git riêng, không commit vào repo
# này — xem .gitignore). Là nơi DUY NHẤT main_code.data được phép import vào.
V2U4REAL_REPO_DIR: Final[Path] = PROJECT_ROOT / "V2U4Real"

# Dataset đã tải về cục bộ.
DATASET_ROOT: Final[Path] = PROJECT_ROOT / "data" / "v2u4real_dataset"

# 3 thư mục split vật lý. LƯU Ý về vai trò (feature_plan.md mục 2.2), tên
# thư mục KHÔNG trùng nghĩa với thuật ngữ của bản thảo:
#   train_dir -> chia tiếp thành utility_train (17) + utility_calibration (8),
#                dùng để fit RF và chọn ngưỡng tau.
#   val_dir   -> tập đánh giá cuối (split "val_eval"), không tham gia fit.
#   test_dir  -> KHÔNG có YAML (đã kiểm tra 0/10 sequence) nên không dùng
#                được cho bất kỳ việc gì cần ground truth.
TRAIN_SPLIT_DIR: Final[Path] = DATASET_ROOT / "train"
VAL_SPLIT_DIR: Final[Path] = DATASET_ROOT / "val"
TEST_SPLIT_DIR: Final[Path] = DATASET_ROOT / "test"

# Thư mục chứa các bản checkpoint tải từ model zoo chính thức. Tên thư mục
# con bên trong do công cụ tải sinh ra (có timestamp) nên KHÔNG hard-code —
# dùng resolve_detector_checkpoint_dir() để tìm.
CHECKPOINT_ROOT: Final[Path] = PROJECT_ROOT / "pointpillar"

# Thư mục output trung gian của pipeline (detector cache, bảng candidate,
# artifact model, báo cáo). Đã nằm trong .gitignore.
WORK_DIR: Final[Path] = PROJECT_ROOT / "work"

# Tên 2 agent theo quy ước V2U4Real: agent 1 là xe (receiver), agent 2 là
# UAV (sender) — bản thảo mục 3.1.
RECEIVER_AGENT_ID: Final[int] = 1
SENDER_AGENT_ID: Final[int] = 2


# ---------------------------------------------------------------------------
# 2. Hàm dựng đường dẫn trong một sequence
# ---------------------------------------------------------------------------


def sequence_lidar_dir(sequence_dir: Path, agent_id: int) -> Path:
    """Trả về thư mục chứa point cloud Ouster (.pcd) của một agent.

    Bố cục V2U4Real: <sequence>/<agent_id>/<lidar_type>/*.pcd

    Tham số:
        sequence_dir: Thư mục của một sequence (ví dụ
            data/v2u4real_dataset/train/2025-07-17-16-12_1).
        agent_id: 1 (xe/receiver) hoặc 2 (UAV/sender).

    Trả về:
        Đường dẫn thư mục point cloud. Hàm KHÔNG kiểm tra thư mục có tồn
        tại hay không (việc đó thuộc bước audit WI-1.0).
    """
    return sequence_dir / str(agent_id) / LIDAR_TYPE


def sequence_yaml_dir(sequence_dir: Path, agent_id: int) -> Path:
    """Trả về thư mục chứa annotation YAML (ground truth) của một agent.

    Bố cục V2U4Real: <sequence>/<agent_id>/yaml/<lidar_type>/*.yaml

    Tham số:
        sequence_dir: Thư mục của một sequence.
        agent_id: 1 (xe/receiver) hoặc 2 (UAV/sender).

    Trả về:
        Đường dẫn thư mục YAML. Hàm KHÔNG kiểm tra tồn tại — với split
        `test` thư mục này vốn không có (feature_plan.md mục 2.4), và đó là
        tình huống hợp lệ cần bước audit phát hiện chứ không phải lỗi ở đây.
    """
    return sequence_dir / str(agent_id) / "yaml" / LIDAR_TYPE


# ---------------------------------------------------------------------------
# 3. Hàm resolve có validate tại biên
# ---------------------------------------------------------------------------


def resolve_detector_checkpoint_dir(checkpoint_root: Path | None = None) -> Path:
    """Tìm thư mục checkpoint PointPillar chứa trọng số đã huấn luyện sẵn.

    Không hard-code tên thư mục có timestamp (ví dụ
    "late_fusion-20260806T075520Z-1-001") vì tên đó do công cụ tải model zoo
    sinh ra, sẽ khác trên máy khác. Thay vào đó quét đệ quy dưới
    `checkpoint_root` tìm thư mục có chứa file trọng số dạng `*epoch*.pth`
    — đúng khuôn mà `opencood.tools.train_utils.load_saved_model` yêu cầu.

    Tham số:
        checkpoint_root: Thư mục gốc chứa các bản checkpoint. Mặc định là
            hằng số CHECKPOINT_ROOT.

    Trả về:
        Đường dẫn thư mục checkpoint, đảm bảo có tồn tại và có ít nhất một
        file `*epoch*.pth` bên trong.

    Ngoại lệ:
        FileNotFoundError: nếu `checkpoint_root` không tồn tại, hoặc không
            tìm thấy thư mục nào chứa `*epoch*.pth`.
        ValueError: nếu tìm thấy nhiều hơn một thư mục ứng viên — khi đó
            người dùng phải chỉ định tường minh, không để code tự đoán.
    """
    root = checkpoint_root if checkpoint_root is not None else CHECKPOINT_ROOT
    if not root.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục checkpoint gốc: {root}. "
            "Cần tải checkpoint 'Late Fusion - PointPillar' từ model zoo chính thức."
        )

    candidates = sorted({weight.parent for weight in root.rglob("*epoch*.pth")})
    if not candidates:
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số '*epoch*.pth' nào dưới {root}."
        )
    if len(candidates) > 1:
        raise ValueError(
            f"Tìm thấy {len(candidates)} thư mục checkpoint dưới {root}: "
            f"{[str(c) for c in candidates]}. Hãy truyền tường minh thư mục "
            "cần dùng thay vì để code tự chọn."
        )
    return candidates[0]


def resolve_model_config_path(model_dir: Path) -> Path:
    """Tìm file YAML cấu hình model bên trong một thư mục checkpoint.

    Quy ước của opencood là `config.yaml`, nhưng bản checkpoint tải từ model
    zoo lại đặt tên theo cấu hình (ví dụ `point_pillar_late_fusion.yaml`).
    Hàm này chấp nhận cả hai: ưu tiên `config.yaml` nếu có, ngược lại dùng
    file `.yaml` duy nhất trong thư mục.

    Cách này giúp KHÔNG phải nhân bản file thành `config.yaml` (tránh nguy cơ
    hai bản lệch nhau về sau), vì `opencood.hypes_yaml.yaml_utils.load_yaml`
    chấp nhận đường dẫn tường minh khi tham số `opt` để None.

    Tham số:
        model_dir: Thư mục checkpoint (thường lấy từ
            resolve_detector_checkpoint_dir()).

    Trả về:
        Đường dẫn file YAML cấu hình model, đảm bảo tồn tại.

    Ngoại lệ:
        FileNotFoundError: nếu thư mục không có file `.yaml` nào.
        ValueError: nếu có nhiều file `.yaml` mà không file nào tên
            `config.yaml` — không đoán mò file nào là cấu hình đúng.
    """
    preferred = model_dir / "config.yaml"
    if preferred.is_file():
        return preferred

    yaml_files = sorted(model_dir.glob("*.yaml"))
    if not yaml_files:
        raise FileNotFoundError(
            f"Thư mục checkpoint {model_dir} không có file cấu hình .yaml nào."
        )
    if len(yaml_files) > 1:
        raise ValueError(
            f"Thư mục checkpoint {model_dir} có {len(yaml_files)} file .yaml "
            f"({[f.name for f in yaml_files]}) và không có file nào tên "
            "'config.yaml'. Hãy chỉ định tường minh file cấu hình cần dùng."
        )
    return yaml_files[0]


def split_dir_for_role(role: str) -> Path:
    """Trả về thư mục dataset vật lý tương ứng với một vai trò split logic.

    Ánh xạ vai trò logic (main_code.core.schema.SplitName) sang thư mục vật
    lý, theo quyết định gán vai trò ở feature_plan.md mục 2.2:
        utility_train, utility_calibration -> data/v2u4real_dataset/train
        val_eval                            -> data/v2u4real_dataset/val
        test                                 -> data/v2u4real_dataset/test

    Tham số:
        role: Một giá trị trong main_code.core.schema.VALID_SPLITS.

    Trả về:
        Thư mục split vật lý chứa các sequence của vai trò đó.

    Ngoại lệ:
        ValueError: nếu `role` không phải vai trò hợp lệ.
    """
    mapping: dict[str, Path] = {
        "utility_train": TRAIN_SPLIT_DIR,
        "utility_calibration": TRAIN_SPLIT_DIR,
        "val_eval": VAL_SPLIT_DIR,
        "test": TEST_SPLIT_DIR,
    }
    if role not in mapping:
        raise ValueError(
            f"Vai trò split không hợp lệ: '{role}'. " f"Hợp lệ: {sorted(mapping)}."
        )
    return mapping[role]
