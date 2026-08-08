#!/usr/bin/env python3
"""Khám phá cách ghép một frame PCD với metadata YAML trong V2U4Real.

Mỗi thời điểm đo của một agent thường có hai file liên quan::

    <sequence>/<agent>/ouster/1752740121.4.pcd
    <sequence>/<agent>/yaml/ouster/1752740121.4.yaml

Hai file được ghép bằng phần tên timestamp giống nhau, ở ví dụ trên là
``1752740121.4``. Vai trò của chúng khác nhau:

* PCD chứa các điểm phản xạ LiDAR ``(x, y, z, rgb)``.
* YAML chứa pose của LiDAR, tốc độ ego, calibration camera và annotation
  bounding box trong trường ``vehicles``.

Các điểm XYZ trong PCD và ``vehicles[*].location`` của YAML thuộc cùng hệ tọa
độ LiDAR local của agent. Vì vậy có thể đặt bounding box từ YAML trực tiếp lên
point cloud cùng timestamp. ``lidar_pose`` chỉ cần dùng khi muốn đổi dữ liệu
sang hệ world hoặc sang hệ LiDAR của agent còn lại.

Script hỗ trợ ba chế độ:

1. Mặc định: in cấu trúc cặp file, metadata và số điểm nằm trong từng box.
2. ``--plot-output``: lưu hình top-down an toàn bằng Matplotlib.
3. ``--visualize``: mở Open3D khi phiên bản native tương thích; nếu không,
   tự fallback sang hình top-down để tránh segmentation fault.

Ví dụ::

    python explore_pcd_yaml.py
    python explore_pcd_yaml.py /path/to/timestamp.pcd
    python explore_pcd_yaml.py /path/to/timestamp.pcd --plot-output frame.png
    python explore_pcd_yaml.py /path/to/timestamp.pcd --visualize
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from thangcode.utils.pcd_io import decode_rgb_float, read_pcd  # noqa: E402

DEFAULT_PCD = (
    ROOT
    / "data/v2u4real_dataset/train/2025-07-17-16-12_1/1/ouster"
    / "1752740121.4.pcd"
)


@dataclass(frozen=True)
class AnnotatedObject:
    """Biểu diễn tối giản của một object annotation trong YAML.

    Attributes:
        object_id: ID annotation trong frame/sequence. ID này là metadata nhãn,
            không phải track ID do detector sinh ra.
        class_name: Loại vật thể, ví dụ ``Car``, ``Truck`` hoặc ``Cyclist``.
        center: Tâm bounding box ``[x, y, z]`` trong hệ LiDAR local, đơn vị mét.
        dimensions: Kích thước đầy đủ ``[length, width, height]``, đơn vị mét.
        yaw_rad: Góc quay quanh trục z, tính bằng radian.
        speed_mps: Tốc độ annotation, đơn vị m/s; ``None`` nếu YAML không có.
    """

    object_id: str
    class_name: str
    center: np.ndarray
    dimensions: np.ndarray
    yaw_rad: float
    speed_mps: float | None


def load_xyz_rgb(path: Path):
    """Đọc PCD và tách tọa độ XYZ cùng màu RGB đã giải mã.

    Hàm dùng reader nội bộ của dự án để tránh phụ thuộc thêm vào pypcd4. RGB
    trả về ``None`` nếu schema PCD không có field này.

    Returns:
        Tuple ``(cloud, xyz, rgb)`` với ``xyz`` shape ``(N, 3)`` và ``rgb``
        shape ``(N, 3)`` dtype uint8 hoặc ``None``.
    """
    cloud = read_pcd(path)
    missing = {"x", "y", "z"} - set(cloud.fields)
    if missing:
        raise ValueError(f"PCD is missing required fields: {sorted(missing)}")
    xyz = cloud.as_xyz().astype(np.float32, copy=False)
    rgb = (
        decode_rgb_float(cloud.points["rgb"])
        if "rgb" in cloud.points
        else None
    )
    return cloud, xyz, rgb


def matching_yaml_path(pcd_path: Path) -> Path:
    """Tạo đường dẫn YAML tương ứng từ đường dẫn PCD.

    Quy tắc ghép của dataset là giữ nguyên agent, loại LiDAR và timestamp::

        <agent>/ouster/<timestamp>.pcd
        <agent>/yaml/ouster/<timestamp>.yaml

    Args:
        pcd_path: Đường dẫn tới một file PCD của agent.

    Returns:
        Đường dẫn YAML dự kiến. Hàm chỉ tạo đường dẫn; việc kiểm tra file tồn
        tại được thực hiện trong :func:`main` để có thông báo lỗi rõ hơn.
    """
    sensor = pcd_path.parent.name
    agent_root = pcd_path.parent.parent
    return agent_root / "yaml" / sensor / f"{pcd_path.stem}.yaml"


def load_yaml(path: Path) -> dict:
    """Đọc YAML và bảo đảm nút gốc là một mapping/dictionary.

    ``yaml.safe_load`` được dùng để không thực thi các Python object tùy ý có
    thể xuất hiện trong YAML không đáng tin cậy.

    Args:
        path: File YAML cần đọc.

    Returns:
        Dictionary chứa toàn bộ metadata của một frame.

    Raises:
        ValueError: Nếu nội dung gốc của YAML không phải dictionary.
    """
    with path.open("r", encoding="utf-8") as stream:
        content = yaml.safe_load(stream)
    if not isinstance(content, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return content


def parse_objects(content: dict) -> list[AnnotatedObject]:
    """Chuyển trường ``vehicles`` trong YAML thành danh sách object dễ dùng.

    Một annotation V2U4Real có dạng khái quát::

        vehicles:
          '38':
            location: [x, y, z]
            center: [dx, dy, dz]
            extent: [length, width, height]
            angle: [roll, yaw, pitch]
            obj_type: Car
            speed: 21.7

    Tâm box thực tế được tính bằng ``location + center``. Theo convention đang
    được V2U4Real/OpenCOOD và module ``rba_v2u.v2u4real`` của dự án sử dụng,
    yaw nằm ở ``angle[1]`` và YAML lưu góc theo độ, nên hàm đổi nó sang radian.

    Annotation thiếu các vector bắt buộc hoặc có shape khác ba phần tử sẽ được
    bỏ qua thay vì làm hỏng toàn bộ frame khám phá.

    Args:
        content: Dictionary đã đọc từ YAML của một frame.

    Returns:
        Danh sách :class:`AnnotatedObject` hợp lệ trong frame.

    Raises:
        ValueError: Nếu trường ``vehicles`` tồn tại nhưng không phải mapping.
    """
    objects = []
    vehicles = content.get("vehicles", {}) or {}
    if not isinstance(vehicles, dict):
        raise ValueError("YAML field 'vehicles' must be a mapping")

    for object_id, item in vehicles.items():
        if not isinstance(item, dict):
            continue
        try:
            location = np.asarray(item["location"], dtype=float)
            center_offset = np.asarray(
                item.get("center", [0.0, 0.0, 0.0]), dtype=float
            )
            dimensions = np.asarray(item["extent"], dtype=float)
            angles = np.asarray(item["angle"], dtype=float)
        except (KeyError, TypeError, ValueError):
            continue
        if any(array.shape != (3,) for array in (location, center_offset, dimensions, angles)):
            continue

        speed = item.get("speed")
        objects.append(
            AnnotatedObject(
                object_id=str(object_id),
                class_name=str(item.get("obj_type", "unknown")),
                center=location + center_offset,
                dimensions=dimensions,
                # V2U4Real/OpenCOOD stores yaw in angle[1], in degrees.
                yaw_rad=math.radians(float(angles[1])),
                speed_mps=None if speed is None else float(speed),
            )
        )
    return objects


def points_inside_box(xyz: np.ndarray, obj: AnnotatedObject) -> int:
    """Đếm số điểm LiDAR nằm trong một bounding box có hướng yaw.

    ``xyz`` đang nằm trong hệ LiDAR. Bounding box cũng nằm trong hệ LiDAR nhưng
    có thể quay quanh trục z. Để kiểm tra một điểm có nằm trong box hay không:

    1. Loại các điểm có NaN/Inf.
    2. Trừ tâm box để đưa gốc về tâm vật thể.
    3. Quay ngược ``-yaw`` để các cạnh box song song với trục x/y/z.
    4. Kiểm tra ``abs(local_xyz) <= dimensions / 2``.

    Số điểm trong box là một kiểm tra trực quan hữu ích cho việc ghép PCD/YAML,
    nhưng không phải metric detector: vật thể có thể bị che khuất hoặc có ít
    phản xạ nên box đúng vẫn có rất ít điểm.

    Args:
        xyz: Mảng point cloud shape ``(N, 3)``, đơn vị mét.
        obj: Annotation box cần kiểm tra.

    Returns:
        Số điểm hữu hạn nằm bên trong bounding box.
    """
    valid_xyz = xyz[np.isfinite(xyz).all(axis=1)]
    cosine = math.cos(obj.yaw_rad)
    sine = math.sin(obj.yaw_rad)
    local_to_lidar = np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )
    # For row vectors, multiplying by R performs the inverse of R @ p used
    # for column vectors: local = R.T @ (point_lidar - center).
    local = (valid_xyz - obj.center) @ local_to_lidar
    half_size = obj.dimensions / 2.0
    inside = np.all(np.abs(local) <= half_size + 1e-9, axis=1)
    return int(inside.sum())


def class_color(class_name: str) -> tuple[float, float, float]:
    """Chọn màu hiển thị bounding box theo class.

    Màu trả về thuộc miền ``[0, 1]`` theo yêu cầu của Open3D. Đây chỉ là quy
    ước trực quan hóa của script, không phải màu thật của vật thể trong PCD.
    """
    colors = {
        "car": (1.0, 0.15, 0.15),
        "truck": (1.0, 0.65, 0.0),
        "cyclist": (0.1, 1.0, 0.2),
        "pedestrian": (1.0, 0.1, 1.0),
    }
    return colors.get(class_name.lower(), (0.1, 0.8, 1.0))


def default_plot_path(pcd_path: Path) -> Path:
    """Tạo tên ảnh kết quả có chứa sequence, agent và timestamp.

    Ảnh được đặt trong ``data_exploration/pcd_yaml`` thay vì ghi cạnh dữ liệu
    gốc. Điều này giúp thư mục dataset luôn chỉ chứa dữ liệu cảm biến ban đầu.
    """
    sequence = pcd_path.parents[2].name
    agent = pcd_path.parents[1].name
    return (
        ROOT
        / "data_exploration/pcd_yaml"
        / f"{sequence}_agent{agent}_{pcd_path.stem}.png"
    )


def save_top_down_plot(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    objects: list[AnnotatedObject],
    output: Path,
) -> None:
    """Lưu hình chiếu từ trên xuống của point cloud và bounding box.

    Đây là phương án trực quan hóa ổn định, không phụ thuộc OpenGL/Open3D. Trục
    ngang là x và trục dọc là y của hệ LiDAR. Mỗi bounding box 3D được chiếu
    thành hình chữ nhật có hướng trên mặt phẳng xy; ID và class được ghi cạnh
    tâm box.

    Để file hình không quá nặng, tối đa khoảng 100.000 điểm được vẽ. Việc lấy
    mẫu chỉ ảnh hưởng hình minh họa, không ảnh hưởng phép đếm ``points_in_box``.

    Args:
        xyz: Tọa độ point cloud shape ``(N, 3)``.
        rgb: Màu point cloud shape ``(N, 3)`` hoặc ``None``.
        objects: Danh sách annotation box từ YAML.
        output: Đường dẫn PNG cần tạo.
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
            xyz[selected, 0],
            xyz[selected, 1],
            c=xyz[selected, 2],
            cmap="viridis",
            s=0.3,
            linewidths=0,
        )
        fig.colorbar(points, ax=ax, label="z (m)")
    else:
        ax.scatter(
            xyz[selected, 0],
            xyz[selected, 1],
            c=rgb[selected].astype(float) / 255.0,
            s=0.3,
            linewidths=0,
        )

    local_corners = np.array(
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]]
    )
    for obj in objects:
        corners = local_corners * (obj.dimensions[:2] / 2.0)
        cosine = math.cos(obj.yaw_rad)
        sine = math.sin(obj.yaw_rad)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        corners_lidar = corners @ rotation.T + obj.center[:2]
        color = class_color(obj.class_name)
        ax.plot(
            corners_lidar[:, 0],
            corners_lidar[:, 1],
            color=color,
            linewidth=1.8,
        )
        ax.text(
            obj.center[0],
            obj.center[1],
            f"{obj.object_id}: {obj.class_name}",
            color=color,
            fontsize=8,
        )

    ax.scatter([0.0], [0.0], marker="x", s=80, c="white", linewidths=2)
    ax.annotate("LiDAR origin", (0.0, 0.0), color="white", fontsize=8)
    ax.set(
        xlabel="x trong hệ LiDAR (m)",
        ylabel="y trong hệ LiDAR (m)",
        title="V2U4Real: PCD + YAML bounding boxes (top-down)",
        facecolor="#151515",
    )
    ax.axis("equal")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def visualize(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    objects: list[AnnotatedObject],
) -> None:
    """Hiển thị point cloud, gốc LiDAR và các annotation box bằng Open3D.

    Hệ trục nhỏ tại ``(0, 0, 0)`` biểu diễn gốc cảm biến LiDAR. Point cloud dùng
    RGB giải mã từ PCD nếu có. Bounding box được dựng từ center, dimensions và
    yaw trong YAML, với màu do :func:`class_color` quy định.

    Open3D được import bên trong hàm để chế độ chỉ in thông tin vẫn chạy được
    trên máy/server không cài Open3D hoặc không có giao diện đồ họa.

    Args:
        xyz: Tọa độ point cloud shape ``(N, 3)``.
        rgb: Màu đã giải mã shape ``(N, 3)``, dtype uint8; hoặc ``None``.
        objects: Các object annotation cần vẽ.

    Raises:
        RuntimeError: Nếu gọi ``--visualize`` nhưng chưa cài Open3D.
    """
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "Open3D is required for --visualize; install it with: pip install open3d"
        ) from exc

    # Open3D 0.18 có lỗi native đã biết với NumPy >= 2.0. Vì segmentation
    # fault xảy ra bên C++, Python không thể bắt lỗi bằng try/except. Chặn tổ
    # hợp này trước khi tạo geometry để tiến trình không bị crash.
    open3d_version = tuple(
        int(part) for part in o3d.__version__.split(".")[:2]
    )
    numpy_major = int(np.__version__.split(".")[0])
    if open3d_version < (0, 19) and numpy_major >= 2:
        raise RuntimeError(
            f"Open3D {o3d.__version__} is incompatible with NumPy "
            f"{np.__version__} for native visualization. Upgrade to "
            "Open3D >= 0.19, or use --plot-output for safe PNG output."
        )

    valid = np.isfinite(xyz).all(axis=1)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz[valid].astype(np.float64))
    if rgb is not None:
        cloud.colors = o3d.utility.Vector3dVector(
            rgb[valid].astype(np.float64) / 255.0
        )

    geometries: list = [cloud]
    geometries.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0))
    for obj in objects:
        rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(
            np.array([0.0, 0.0, obj.yaw_rad])
        )
        box = o3d.geometry.OrientedBoundingBox(
            obj.center.astype(float), rotation, obj.dimensions.astype(float)
        )
        box.color = class_color(obj.class_name)
        geometries.append(box)

    o3d.visualization.draw_geometries(
        geometries,
        window_name="V2U4Real PCD + YAML annotations",
    )


def main() -> None:
    """Đọc tham số CLI, ghép PCD/YAML, in báo cáo và tùy chọn trực quan hóa.

    Khi không truyền ``--yaml``, YAML được tự động suy ra từ đường dẫn PCD bằng
    :func:`matching_yaml_path`. Tùy chọn ``--yaml`` dành cho trường hợp muốn
    thử một file metadata khác hoặc dataset có layout không chuẩn.
    """
    parser = argparse.ArgumentParser(
        description="Pair one V2U4Real PCD with YAML and inspect its annotations."
    )
    parser.add_argument("pcd", nargs="?", type=Path, default=DEFAULT_PCD)
    parser.add_argument(
        "--yaml",
        dest="yaml_path",
        type=Path,
        help="Override automatic YAML pairing.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Open an interactive Open3D window when versions are compatible.",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        help=(
            "Save a safe top-down PNG with bounding boxes. If omitted while "
            "Open3D is incompatible, an automatic output path is used."
        ),
    )
    args = parser.parse_args()

    pcd_path = args.pcd.resolve()
    yaml_path = (
        args.yaml_path.resolve()
        if args.yaml_path is not None
        else matching_yaml_path(pcd_path)
    )
    if not pcd_path.is_file():
        raise FileNotFoundError(f"PCD file not found: {pcd_path}")
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"Matching YAML not found: {yaml_path}\n"
            "PCD and YAML must normally have the same timestamp filename."
        )

    cloud, xyz, rgb = load_xyz_rgb(pcd_path)
    content = load_yaml(yaml_path)
    objects = parse_objects(content)

    print("=== Paired frame ===")
    print(f"PCD:       {pcd_path}")
    print(f"YAML:      {yaml_path}")
    print(f"Timestamp: {pcd_path.stem}")
    print(f"Agent:     {pcd_path.parent.parent.name}")
    print(f"Sensor:    {pcd_path.parent.name}")
    print(f"Points:    {cloud.n_points:,}")
    print(f"Fields:    {cloud.fields}")

    print("\n=== YAML frame metadata ===")
    print(f"ego_speed:  {content.get('ego_speed', 'not present')}")
    print(f"lidar_pose: {content.get('lidar_pose', 'not present')}")
    camera_names = sorted(key for key in content if str(key).startswith("camera"))
    print(f"cameras:    {camera_names}")
    print(f"objects:    {len(objects)}")

    print("\n=== Object annotations in this LiDAR frame ===")
    if not objects:
        print("No valid objects found.")
    for obj in objects:
        point_count = points_inside_box(xyz, obj)
        speed = "n/a" if obj.speed_mps is None else f"{obj.speed_mps:.2f} m/s"
        print(
            f"id={obj.object_id:<8} class={obj.class_name:<12} "
            f"center={np.round(obj.center, 3).tolist()} "
            f"size={np.round(obj.dimensions, 3).tolist()} "
            f"yaw={math.degrees(obj.yaw_rad):.2f} deg "
            f"speed={speed:<12} points_in_box={point_count}"
        )

    print(
        "\nInterpretation: PCD XYZ and vehicle boxes above share the agent-local "
        "LiDAR frame. lidar_pose is only needed to transform them to world or "
        "to another agent's frame."
    )
    if args.plot_output is not None:
        plot_path = args.plot_output.resolve()
        save_top_down_plot(xyz, rgb, objects, plot_path)
        print(f"Top-down plot: {plot_path}")

    if args.visualize:
        try:
            visualize(xyz, rgb, objects)
        except RuntimeError as exc:
            # Chỉ fallback cho lỗi môi trường đã được phát hiện trước khi gọi
            # native renderer. Các lỗi dữ liệu/lập trình khác vẫn cần lộ ra.
            if "incompatible with NumPy" not in str(exc):
                raise
            fallback = (
                args.plot_output.resolve()
                if args.plot_output is not None
                else default_plot_path(pcd_path)
            )
            if args.plot_output is None:
                save_top_down_plot(xyz, rgb, objects, fallback)
            print(f"Open3D visualization skipped: {exc}")
            print(f"Safe top-down plot: {fallback}")


if __name__ == "__main__":
    main()
