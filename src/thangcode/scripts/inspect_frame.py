#!/usr/bin/env python3
"""Ghép một frame PCD với metadata YAML của nó và xem nội dung annotation.

Mỗi thời điểm đo của một agent có 2 file cùng tên timestamp::

    <sequence>/<agent>/ouster/1752740121.4.pcd
    <sequence>/<agent>/yaml/ouster/1752740121.4.yaml

Vai trò khác nhau: PCD chứa các điểm phản xạ LiDAR ``(x, y, z, rgb)``; YAML
chứa pose cảm biến, tốc độ ego, calibration camera và bounding box trong
trường ``vehicles``.

Điểm quan trọng: điểm XYZ trong PCD và ``vehicles[*].location`` trong YAML
thuộc **cùng hệ tọa độ LiDAR local** của agent đó, nên có thể đặt box trực
tiếp lên point cloud cùng timestamp mà không cần biến đổi gì. ``lidar_pose``
chỉ cần khi muốn đổi sang hệ world hoặc hệ của agent còn lại.

Ví dụ::

    python src/thangcode/scripts/inspect_frame.py
    python src/thangcode/scripts/inspect_frame.py /đường/dẫn/timestamp.pcd
    python src/thangcode/scripts/inspect_frame.py --plot
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thangcode.dataset import (  # noqa: E402
    OUTPUT_ROOT,
    AnnotatedObject,
    decode_rgb_float,
    load_yaml,
    matching_yaml_path,
    parse_objects,
    points_inside_box,
    read_pcd,
    sample_pcd,
)

OUT = OUTPUT_ROOT / "frame"

# Màu hiển thị theo class, miền [0, 1]. Chỉ là quy ước trực quan hoá của
# script, không phải màu thật của vật thể trong PCD.
CLASS_COLORS = {
    "car": (1.0, 0.15, 0.15),
    "truck": (1.0, 0.65, 0.0),
    "cyclist": (0.1, 0.75, 0.2),
    "pedestrian": (0.85, 0.1, 0.85),
}
DEFAULT_COLOR = (0.1, 0.5, 0.8)


def class_color(class_name: str) -> tuple[float, float, float]:
    """Màu vẽ bounding box theo class."""
    return CLASS_COLORS.get(class_name.lower(), DEFAULT_COLOR)


def save_top_down_plot(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    objects: list[AnnotatedObject],
    output: Path,
) -> None:
    """Lưu hình chiếu từ trên xuống của point cloud kèm bounding box.

    Trục ngang là x, trục dọc là y của hệ LiDAR. Mỗi box 3D được chiếu thành
    hình chữ nhật có hướng trên mặt phẳng xy.

    Để file hình không quá nặng, tối đa khoảng 100.000 điểm được vẽ. Việc lấy
    mẫu chỉ ảnh hưởng hình minh hoạ, không ảnh hưởng phép đếm điểm trong box.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid_indices = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    step = max(1, math.ceil(len(valid_indices) / 100_000))
    selected = valid_indices[::step]

    fig, ax = plt.subplots(figsize=(9, 8))
    if rgb is None:
        points = ax.scatter(
            xyz[selected, 0], xyz[selected, 1], c=xyz[selected, 2],
            cmap="viridis", s=0.3, linewidths=0,
        )
        fig.colorbar(points, ax=ax, label="z (m)")
    else:
        ax.scatter(
            xyz[selected, 0], xyz[selected, 1],
            c=rgb[selected].astype(float) / 255.0, s=0.3, linewidths=0,
        )

    unit_corners = np.array(
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]]
    )
    for obj in objects:
        cosine, sine = math.cos(obj.yaw_rad), math.sin(obj.yaw_rad)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        corners = unit_corners * (obj.dimensions[:2] / 2.0) @ rotation.T + obj.center[:2]
        color = class_color(obj.class_name)
        ax.plot(corners[:, 0], corners[:, 1], color=color, linewidth=1.8)
        ax.text(
            obj.center[0], obj.center[1],
            f"{obj.object_id}: {obj.class_name}", color=color, fontsize=8,
        )

    ax.scatter([0.0], [0.0], marker="x", s=80, c="white", linewidths=2)
    ax.annotate("LiDAR origin", (0.0, 0.0), color="white", fontsize=8)
    ax.set(
        xlabel="x trong hệ LiDAR (m)", ylabel="y trong hệ LiDAR (m)",
        title="V2U4Real: PCD + bounding box từ YAML (top-down)",
        facecolor="#151515",
    )
    ax.axis("equal")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pcd", nargs="?", type=Path, help="File PCD cần xem.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--agent", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--yaml", dest="yaml_path", type=Path, help="Ghi đè việc tự tìm YAML."
    )
    parser.add_argument("--plot", action="store_true", help="Lưu hình top-down.")
    args = parser.parse_args()

    pcd_path = args.pcd or sample_pcd(args.split, args.agent)
    if pcd_path is None:
        raise SystemExit(f"Không tìm thấy PCD cho split={args.split}, agent={args.agent}")
    pcd_path = pcd_path.resolve()
    yaml_file = (
        args.yaml_path.resolve() if args.yaml_path else matching_yaml_path(pcd_path)
    )
    if not pcd_path.is_file():
        raise FileNotFoundError(f"Không thấy file PCD: {pcd_path}")
    if not yaml_file.is_file():
        raise FileNotFoundError(
            f"Không thấy YAML tương ứng: {yaml_file}\n"
            "PCD và YAML phải trùng tên timestamp."
        )

    cloud = read_pcd(pcd_path)
    xyz = cloud.as_xyz().astype(np.float32, copy=False)
    rgb = decode_rgb_float(cloud.points["rgb"]) if "rgb" in cloud.points else None
    content = load_yaml(yaml_file)
    objects = parse_objects(content)

    print("=== Cặp file của một frame ===")
    print(f"PCD:       {pcd_path}")
    print(f"YAML:      {yaml_file}")
    print(f"Timestamp: {pcd_path.stem}")
    print(f"Agent:     {pcd_path.parent.parent.name}")
    print(f"Sensor:    {pcd_path.parent.name}")
    print(f"Số điểm:   {cloud.n_points:,}")
    print(f"Fields:    {cloud.fields}")

    print("\n=== Metadata trong YAML ===")
    print(f"ego_speed:  {content.get('ego_speed', 'không có')}")
    print(f"lidar_pose: {content.get('lidar_pose', 'không có')}")
    print(f"cameras:    {sorted(k for k in content if str(k).startswith('camera'))}")
    print(f"objects:    {len(objects)}")

    print("\n=== Annotation trong hệ LiDAR của agent này ===")
    if not objects:
        print("Không có object hợp lệ.")
    for obj in objects:
        speed = "n/a" if obj.speed_mps is None else f"{obj.speed_mps:.2f} m/s"
        print(
            f"id={obj.object_id:<8} class={obj.class_name:<12} "
            f"center={np.round(obj.center, 3).tolist()} "
            f"size={np.round(obj.dimensions, 3).tolist()} "
            f"yaw={math.degrees(obj.yaw_rad):.2f}° "
            f"speed={speed:<12} points_in_box={points_inside_box(xyz, obj)}"
        )

    print(
        "\nDiễn giải: điểm PCD và box ở trên dùng chung hệ LiDAR của agent này."
        "\nlidar_pose chỉ cần khi muốn đổi sang hệ world hoặc hệ của agent kia."
    )

    if args.plot:
        out_path = OUT / f"{pcd_path.parents[2].name}_agent{pcd_path.parents[1].name}_{pcd_path.stem}.png"
        save_top_down_plot(xyz, rgb, objects, out_path)
        print(f"\nHình top-down: {out_path}")


if __name__ == "__main__":
    main()
