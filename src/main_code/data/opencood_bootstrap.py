"""opencood_bootstrap.py — Chuẩn bị môi trường để import được `opencood`.

Thuộc: Nhóm 1 (work_breakdown.md) — hạ tầng dùng chung cho mọi module trong
main_code.data.

Vai trò:
    Gom toàn bộ việc "làm cho `import opencood` chạy được" vào một chỗ:
        1. Thêm thư mục repo V2U4Real vào sys.path (repo này không được cài
           như package, chỉ clone về).
        2. Vá tương thích matplotlib: `opencood/visualization/vis_utils.py`
           gọi `matplotlib.cm.get_cmap(...)` — API đã bị gỡ khỏi matplotlib
           3.9+. Máy hiện tại có matplotlib 3.11.1 nên import opencood sẽ
           vỡ ngay ở dòng đó, kéo theo cả post_processor và datasets.

    Vá bằng monkeypatch tại runtime, CỐ Ý không sửa file trong V2U4Real/:
    repo đó là code chính thức được clone về (có .git riêng, đã nằm trong
    .gitignore), giữ nguyên vẹn thì mới đối chiếu/cập nhật thượng nguồn
    được. Bản vá chỉ khôi phục đúng hành vi cũ của `cm.get_cmap` bằng API
    mới `matplotlib.colormaps[...]`, không đổi bất kỳ tính toán nào.

Phụ thuộc module nội bộ:
    main_code.core.paths (V2U4REAL_REPO_DIR).

Không được phụ thuộc ngược:
    Chỉ các module trong main_code.data được gọi module này. Các subpackage
    khác (tracking, features, labels, policy...) không được import opencood
    dưới bất kỳ hình thức nào — feature_plan.md mục 0.

Ràng buộc dữ liệu:
    Không áp dụng (module chỉ thao tác môi trường import).

Tác dụng phụ:
    CÓ — thay đổi trạng thái tiến trình: chèn vào `sys.path` và gán thuộc
    tính `matplotlib.cm.get_cmap`. Cả hai đều idempotent (gọi nhiều lần
    không cộng dồn) và chỉ vá khi thực sự thiếu.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

from main_code.core.paths import V2U4REAL_REPO_DIR

logger = logging.getLogger(__name__)

_da_bootstrap = False


def _va_matplotlib_get_cmap() -> bool:
    """Khôi phục `matplotlib.cm.get_cmap` nếu phiên bản matplotlib đã gỡ nó.

    matplotlib 3.9 gỡ hẳn `matplotlib.cm.get_cmap`; thay thế tương đương là
    tra cứu qua registry `matplotlib.colormaps[name]`. `vis_utils.py` của
    opencood chỉ dùng nó để lấy bảng màu cho hàm vẽ (không tham gia tính
    toán detection), nên khôi phục đúng ngữ nghĩa cũ là an toàn.

    Trả về:
        True nếu đã thực hiện vá, False nếu matplotlib bản hiện tại vẫn còn
        `get_cmap` (không cần vá).
    """
    import matplotlib
    import matplotlib.cm

    if hasattr(matplotlib.cm, "get_cmap"):
        return False

    def get_cmap(name: Any = None, lut: int | None = None) -> Any:
        """Bản thay thế tối thiểu cho matplotlib.cm.get_cmap đã bị gỡ."""
        colormap = matplotlib.colormaps[name]
        if lut is not None:
            colormap = colormap.resampled(lut)
        return colormap

    matplotlib.cm.get_cmap = get_cmap  # type: ignore[attr-defined]
    logger.info(
        "Đã vá matplotlib.cm.get_cmap (matplotlib %s đã gỡ API này) để "
        "opencood/visualization/vis_utils.py import được.",
        matplotlib.__version__,
    )
    return True


def bootstrap_opencood() -> None:
    """Chuẩn bị sys.path và các bản vá tương thích để `import opencood` chạy được.

    Phải gọi hàm này TRƯỚC bất kỳ lệnh `import opencood...` nào trong
    main_code.data. Gọi lặp lại là vô hại (idempotent).

    Ngoại lệ:
        FileNotFoundError: nếu không tìm thấy repo V2U4Real tại đường dẫn
            main_code.core.paths.V2U4REAL_REPO_DIR — đây là biên hệ thống
            nên báo lỗi rõ ràng thay vì để `import opencood` báo
            ModuleNotFoundError khó hiểu.

    Tác dụng phụ:
        Chèn V2U4REAL_REPO_DIR vào đầu sys.path (nếu chưa có) và vá
        matplotlib.cm.get_cmap (nếu thiếu).
    """
    global _da_bootstrap
    if _da_bootstrap:
        return

    if not V2U4REAL_REPO_DIR.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy repo V2U4Real tại {V2U4REAL_REPO_DIR}. "
            "Cần clone repo V2U4Real chính thức vào đúng vị trí này thì "
            "main_code.data mới chạy được detector/ground truth."
        )

    duong_dan_repo = str(V2U4REAL_REPO_DIR)
    if duong_dan_repo not in sys.path:
        sys.path.insert(0, duong_dan_repo)

    _va_matplotlib_get_cmap()
    _da_bootstrap = True
