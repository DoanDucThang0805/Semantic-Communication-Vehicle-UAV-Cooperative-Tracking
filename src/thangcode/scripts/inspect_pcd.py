#!/usr/bin/env python3
"""In cấu trúc và nội dung một file point cloud ``.pcd`` của V2U4Real.

Script trả lời câu hỏi "file PCD thật sự chứa những gì":

* in nguyên văn PCD header;
* báo định dạng, số điểm, miền tọa độ x/y/z;
* giải mã trường ``rgb`` đóng gói kiểu PCL thành 3 kênh R/G/B;
* in **mọi** field có trong file, không hard-code schema x/y/z/rgb.

Tọa độ x/y/z là vị trí điểm phản xạ trong hệ LiDAR local của agent, đơn vị mét.

Ví dụ::

    python src/thangcode/scripts/inspect_pcd.py --split val --agent 1 --n 10
    python src/thangcode/scripts/inspect_pcd.py /đường/dẫn/timestamp.pcd --n 20
    python src/thangcode/scripts/inspect_pcd.py --agent 2 --plot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thangcode.dataset import (  # noqa: E402
    OUTPUT_ROOT,
    PointCloud,
    decode_rgb_float,
    read_pcd,
    sample_pcd,
    summarize,
)

OUT = OUTPUT_ROOT / "pcd"


def raw_header(path: Path) -> list[str]:
    """Đọc các dòng header PCD, kết thúc tại dòng ``DATA``."""
    lines: list[str] = []
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"PCD kết thúc trước dòng DATA: {path}")
            text = line.decode("ascii", errors="replace").rstrip("\r\n")
            lines.append(text)
            if text.strip().startswith("DATA"):
                return lines


def preview_columns(cloud: PointCloud) -> list[tuple[str, np.ndarray, str]]:
    """Tạo danh sách cột (nhãn, dữ liệu, định dạng) để in bảng điểm.

    Trường ``rgb`` được mở thành 3 cột r/g/b. Trường có ``COUNT > 1`` được mở
    thành ``field[0]``, ``field[1]``, ... để không bỏ sót thành phần nào.
    """
    columns: list[tuple[str, np.ndarray, str]] = []
    for name in cloud.fields:
        if name == "rgb":
            rgb = decode_rgb_float(cloud.points[name])
            columns.extend(
                [("r", rgb[:, 0], ">4d"), ("g", rgb[:, 1], ">4d"), ("b", rgb[:, 2], ">4d")]
            )
            continue
        values = cloud.points[name]
        if values.ndim > 1:
            for index in range(values.shape[1]):
                columns.append((f"{name}[{index}]", values[:, index], ">10.3f"))
        else:
            columns.append((name, values, ">10.3f"))
    return columns


def save_overview_plot(cloud: PointCloud, path: Path) -> Path:
    """Lưu hình top-down (màu theo độ cao) và histogram khoảng cách."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xyz = cloud.as_xyz()
    xyz = xyz[np.isfinite(xyz).all(axis=1)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].scatter(xyz[:, 0], xyz[:, 1], s=0.3, c=xyz[:, 2], cmap="viridis")
    axes[0].set(xlabel="x (m)", ylabel="y (m)", title="Top-down (màu = độ cao z)")
    axes[0].axis("equal")
    axes[0].grid(alpha=0.2)

    axes[1].hist(np.linalg.norm(xyz, axis=1), bins=80)
    axes[1].set(
        xlabel="Khoảng cách tới cảm biến (m)", ylabel="Số điểm",
        title="Phân bố khoảng cách",
    )
    fig.suptitle(path.name)
    fig.tight_layout()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{path.stem}_overview.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="File PCD cần đọc.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--agent", type=int, choices=(1, 2), default=1)
    parser.add_argument("--n", type=int, default=15, help="Số điểm đầu tiên cần in.")
    parser.add_argument("--plot", action="store_true", help="Lưu thêm hình tổng quan.")
    args = parser.parse_args()
    if args.n < 0:
        parser.error("--n phải không âm")

    path = args.path
    if path is None:
        path = sample_pcd(args.split, args.agent)
        if path is None:
            raise SystemExit(
                f"Không tìm thấy PCD cho split={args.split}, agent={args.agent}"
            )
    path = path.resolve()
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
    print(f"\n=== Toàn bộ {len(cloud.fields)} field trong file: {cloud.fields} ===")
    print(f"\n=== {count} điểm đầu tiên ===")
    print(f"{'idx':>6}" + "".join(f" {label:>10}" for label, _, _ in columns))
    for row_index in range(count):
        row = f"{row_index:>6}"
        for _, values, number_format in columns:
            row += f" {format(values[row_index], number_format)}"
        print(row)
    print(f"\nTổng số điểm: {cloud.n_points:,}")

    if args.plot:
        print(f"Hình tổng quan: {save_overview_plot(cloud, path)}")


if __name__ == "__main__":
    main()
