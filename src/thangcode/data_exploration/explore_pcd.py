#!/usr/bin/env python3
"""Khám phá hai point cloud Ouster mẫu của agent 1 và agent 2.

Với mỗi agent trên official val, script chọn deterministic file ở giữa danh
sách, đọc header và dữ liệu PCD, sau đó tạo:

* hình chiếu top-down x/y với màu biểu diễn độ cao z;
* histogram khoảng cách 3D từ điểm tới gốc LiDAR;
* ``pcd_summary.json`` chứa schema, miền tọa độ, p99 range và thống kê RGB.

Script không xử lý M1/Ruby vì pipeline thí nghiệm chính được khóa ở Ouster.
Output được ghi vào ``data_exploration/pcd``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from thangcode.utils.pcd_io import read_pcd, summarize  # noqa: E402

DATASET_ROOT = ROOT / "data" / "v2u4real_dataset"
OUT = ROOT / "data_exploration" / "pcd"
OUT.mkdir(parents=True, exist_ok=True)


def pick_sample(split: str, agent: int) -> Path | None:
    """Chọn file ở giữa danh sách PCD Ouster đã sort để kết quả tái lập được."""
    candidates = sorted(DATASET_ROOT.glob(f"{split}/*/{agent}/ouster/*.pcd"))
    return candidates[len(candidates) // 2] if candidates else None


def explore_one(path: Path, label: str) -> dict:
    """Phân tích một PCD, lưu hình top-down/range và trả về summary dictionary."""
    cloud = read_pcd(path)
    info = summarize(cloud)
    info["file"] = str(path.relative_to(ROOT))

    xyz = cloud.as_xyz()
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].scatter(xyz[:, 0], xyz[:, 1], s=0.3, c=xyz[:, 2], cmap="viridis")
    axes[0].set(xlabel="x (m)", ylabel="y (m)", title=f"{label} — top-down (color=z)")
    axes[0].axis("equal")
    axes[0].grid(alpha=0.2)

    ranges = np.linalg.norm(xyz, axis=1)
    axes[1].hist(ranges, bins=80)
    axes[1].set(xlabel="Distance from sensor (m)", ylabel="Point count",
                title="Range distribution")
    fig.suptitle(path.name)
    fig.tight_layout()
    out_png = OUT / f"{label}.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    info["plot"] = str(out_png.relative_to(ROOT))
    return info


def main() -> None:
    """Phân tích một sample val cho mỗi agent và ghi JSON tổng hợp."""
    results = {}
    for split in ("val",):
        for agent in (1, 2):
            path = pick_sample(split, agent)
            if path is None:
                print(f"No Ouster sample found for {split}/agent{agent}")
                continue
            label = f"{split}_agent{agent}"
            print(f"=== {label}: {path} ===")
            info = explore_one(path, label)
            for key, value in info.items():
                print(f"  {key}: {value}")
            results[label] = info
    (OUT / "pcd_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDone. Outputs in {OUT}")


if __name__ == "__main__":
    main()
