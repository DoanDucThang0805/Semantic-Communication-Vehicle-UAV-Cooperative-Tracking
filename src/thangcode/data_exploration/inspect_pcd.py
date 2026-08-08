#!/usr/bin/env python3
"""In cấu trúc header và một số điểm mẫu của file PCD V2U4Real.

Script này thay thế hai script thử nghiệm trùng chức năng trước đây. Nó dùng
reader nhẹ của dự án để:

* in nguyên văn PCD header;
* báo định dạng, số điểm, miền tọa độ và các field;
* giải mã ``rgb`` packed-float thành ba kênh R/G/B;
* in động mọi field thay vì hard-code schema.

Ví dụ::

    python inspect_pcd.py --split val --agent 1 --n 10
    python inspect_pcd.py /path/to/timestamp.pcd --n 20

Tọa độ x/y/z là tọa độ điểm phản xạ trong hệ LiDAR local của agent, đơn vị mét.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from thangcode.utils.pcd_io import (  # noqa: E402
    decode_rgb_float,
    read_pcd,
    summarize,
)

DATASET_ROOT = ROOT / "data" / "v2u4real_dataset"


def default_sample(split: str, agent: int, sensor: str) -> Path:
    """Chọn deterministic file ở giữa danh sách của split/agent/sensor.

    Việc chọn phần tử giữa giúp script chạy không cần đối số nhưng vẫn ổn định
    giữa các lần chạy, miễn nội dung dataset không thay đổi.
    """
    candidates = sorted(DATASET_ROOT.glob(f"{split}/*/{agent}/{sensor}/*.pcd"))
    if not candidates:
        raise FileNotFoundError(
            f"Không tìm thấy PCD cho split={split}, agent={agent}, sensor={sensor}"
        )
    return candidates[len(candidates) // 2]


def raw_header(path: Path) -> list[str]:
    """Đọc các dòng header PCD, kết thúc tại dòng ``DATA``."""
    lines = []
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"PCD kết thúc trước dòng DATA: {path}")
            text = line.decode("ascii", errors="replace").rstrip("\r\n")
            lines.append(text)
            if text.strip().startswith("DATA"):
                return lines


def preview_columns(cloud) -> list[tuple[str, np.ndarray, str]]:
    """Tạo danh sách cột có nhãn và format để in point preview.

    Field ``rgb`` được mở thành ba cột r/g/b. Field có ``COUNT > 1`` được mở
    thành ``field[0]``, ``field[1]``, ... để không làm mất thành phần nào.
    """
    columns: list[tuple[str, np.ndarray, str]] = []
    for name in cloud.fields:
        if name == "rgb":
            rgb = decode_rgb_float(cloud.points[name])
            columns.extend(
                [
                    ("r", rgb[:, 0], ">4d"),
                    ("g", rgb[:, 1], ">4d"),
                    ("b", rgb[:, 2], ">4d"),
                ]
            )
            continue
        values = cloud.points[name]
        if values.ndim > 1:
            for index in range(values.shape[1]):
                columns.append((f"{name}[{index}]", values[:, index], ">10.3f"))
        else:
            columns.append((name, values, ">10.3f"))
    return columns


def main() -> None:
    """Parse CLI, đọc PCD và in báo cáo không làm thay đổi dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="File PCD cần đọc.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--agent", type=int, choices=(1, 2), default=1)
    parser.add_argument("--sensor", default="ouster")
    parser.add_argument("--n", type=int, default=15, help="Số điểm đầu tiên cần in.")
    args = parser.parse_args()
    if args.n < 0:
        parser.error("--n phải không âm")

    path = (args.path or default_sample(args.split, args.agent, args.sensor)).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    print(f"File: {path}")
    print(f"Dung lượng: {path.stat().st_size / 1024:.1f} KiB")
    print("\n=== PCD header nguyên bản ===")
    print("\n".join(raw_header(path)))

    cloud = read_pcd(path)
    print("\n=== Thống kê đã parse ===")
    for key, value in summarize(cloud).items():
        print(f"{key}: {value}")

    columns = preview_columns(cloud)
    count = min(args.n, cloud.n_points)
    print(f"\n=== {count} điểm đầu tiên ===")
    print(f"{'idx':>6}" + "".join(f" {label:>10}" for label, _, _ in columns))
    for row_index in range(count):
        row = f"{row_index:>6}"
        for _, values, number_format in columns:
            row += f" {format(values[row_index], number_format)}"
        print(row)
    print(f"\nTổng số điểm: {cloud.n_points:,}")


if __name__ == "__main__":
    main()
