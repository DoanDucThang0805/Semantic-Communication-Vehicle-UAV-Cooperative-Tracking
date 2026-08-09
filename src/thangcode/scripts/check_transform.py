#!/usr/bin/env python3
"""Kiểm chứng bước transform: đưa point cloud UAV về hệ tọa độ của xe.

Các bước:

1. Đọc ``lidar_pose`` của xe và UAV tại cùng 1 timestamp.
2. Tính ma trận chuyển hệ ``pose_to_pose(uav_pose, ego_pose)``.
3. Áp lên toàn bộ point cloud UAV.
4. **Kiểm chứng định lượng**: nếu 2 file YAML có chung object ID (vật thể mà
   cả 2 agent cùng nhìn thấy), so tâm object của UAV sau transform với tâm
   object của xe cùng ID. Lệch nhỏ (dưới ~1 m) nghĩa là transform đúng; nếu
   sai hệ quy chiếu thì sẽ lệch hàng chục mét.
5. Vẽ overlay top-down 2 point cloud để kiểm tra thêm bằng mắt.

Ví dụ::

    python src/thangcode/scripts/check_transform.py
    python src/thangcode/scripts/check_transform.py --split train \\
        --sequence 2025-07-17-16-12_1 --timestamp 1752740121.4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thangcode.core import pose_to_pose, transform_points  # noqa: E402
from thangcode.dataset import (  # noqa: E402
    OUTPUT_ROOT,
    load_yaml,
    parse_objects,
    paired_frames,
    read_pcd,
    sequences,
)

OUT = OUTPUT_ROOT / "transform"


def resolve_frame(split: str, sequence: str | None, timestamp: str | None):
    """Chọn frame cần kiểm tra; mặc định lấy frame đầu tiên ghép cặp được."""
    candidate_sequences = [sequence] if sequence else sequences(split)
    for name in candidate_sequences:
        frames = paired_frames(split, name)
        if not frames:
            continue
        if timestamp is None:
            return frames[0]
        for frame in frames:
            if frame.timestamp == timestamp:
                return frame
    raise SystemExit(f"Không tìm được frame phù hợp trong split={split}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--sequence")
    parser.add_argument("--timestamp")
    args = parser.parse_args()

    frame = resolve_frame(args.split, args.sequence, args.timestamp)
    print(f"Sequence: {frame.split}/{frame.sequence}  timestamp: {frame.timestamp}")
    print(f"Ego PCD: {frame.ego_pcd}")
    print(f"UAV PCD: {frame.uav_pcd}")

    ego_content = load_yaml(frame.ego_yaml)
    uav_content = load_yaml(frame.uav_yaml)
    ego_pose = ego_content["lidar_pose"]
    uav_pose = uav_content["lidar_pose"]
    print(f"\nego lidar_pose: {ego_pose}")
    print(f"uav lidar_pose: {uav_pose}")

    transform = pose_to_pose(uav_pose, ego_pose)
    print(f"\nMa trận pose_to_pose(uav, ego):\n{transform}")

    ego_xyz = read_pcd(frame.ego_pcd).as_xyz()
    uav_xyz = read_pcd(frame.uav_pcd).as_xyz()
    uav_xyz_in_ego = transform_points(uav_xyz, transform)

    print(f"\nSố điểm ego: {len(ego_xyz):,}")
    print(f"Số điểm UAV: {len(uav_xyz):,}")
    print(
        "UAV z-range TRƯỚC transform (hệ riêng UAV):",
        np.round([np.nanmin(uav_xyz[:, 2]), np.nanmax(uav_xyz[:, 2])], 2).tolist(),
    )
    print(
        "UAV z-range SAU transform (hệ ego):",
        np.round(
            [np.nanmin(uav_xyz_in_ego[:, 2]), np.nanmax(uav_xyz_in_ego[:, 2])], 2
        ).tolist(),
    )

    ego_objects = {obj.object_id: obj for obj in parse_objects(ego_content)}
    uav_objects = {obj.object_id: obj for obj in parse_objects(uav_content)}
    shared_ids = sorted(set(ego_objects) & set(uav_objects))
    print(f"\n=== Kiểm chứng bằng {len(shared_ids)} object ID chung ===")
    if not shared_ids:
        print("Frame này không có object chung -- không kiểm chứng định lượng được.")
    for object_id in shared_ids:
        uav_center_in_ego = transform_points(
            uav_objects[object_id].center.reshape(1, 3), transform
        )[0]
        ego_center = ego_objects[object_id].center
        error_m = float(np.linalg.norm(uav_center_in_ego - ego_center))
        print(
            f"id={object_id}: UAV sau transform={np.round(uav_center_in_ego, 2).tolist()} "
            f"vs ego={np.round(ego_center, 2).tolist()} -> lệch {error_m:.3f} m"
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ego_finite = ego_xyz[np.isfinite(ego_xyz).all(axis=1)]
    uav_finite = uav_xyz_in_ego[np.isfinite(uav_xyz_in_ego).all(axis=1)]

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(ego_finite[:, 0], ego_finite[:, 1], s=0.3, c="#4da6ff", label="Ego (hệ gốc)")
    ax.scatter(
        uav_finite[:, 0], uav_finite[:, 1], s=0.3, c="#ff7043",
        label="UAV (đã transform về hệ ego)",
    )
    for obj in ego_objects.values():
        ax.scatter([obj.center[0]], [obj.center[1]], marker="x", s=60, c="#222222")
        ax.annotate(
            f"{obj.object_id}:{obj.class_name}",
            (obj.center[0], obj.center[1]), fontsize=8,
        )
    ax.set(
        xlabel="x hệ ego (m)", ylabel="y hệ ego (m)",
        title=f"Overlay ego + UAV(transformed) -- {frame.sequence} @ {frame.timestamp}",
    )
    ax.legend(markerscale=15)
    ax.axis("equal")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"overlay_{frame.sequence}_{frame.timestamp}.png"
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    print(f"\nOverlay plot: {out_path}")


if __name__ == "__main__":
    main()
