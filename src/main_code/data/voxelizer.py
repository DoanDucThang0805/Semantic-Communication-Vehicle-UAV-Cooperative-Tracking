"""voxelizer.py — Gom điểm vào lưới pillar, thay thế spconv trên máy ARM.

Thuộc: Nhóm 1, WI-1.1a (việc con bắt buộc của WI-1.1, work_breakdown.md).

Vai trò:
    Cài lại bằng NumPy đúng phép biến đổi mà `spconv.utils.Point2VoxelCPU3d`
    thực hiện, vì `spconv` **không có wheel cho aarch64** (đã kiểm chứng:
    `pip download spconv` báo "No matching distribution found") trong khi máy
    chạy thí nghiệm là ARM (NVIDIA GB10). Không có module này thì
    `SpVoxelPreprocessor` — và do đó cả `LateFusionDataset` — không import
    được, chặn toàn bộ WI-1.1.

    **Vì sao đây là thay thế tương đương, không phải xấp xỉ:** spconv ở đây
    không tham gia tính toán mạng. Model PointPillar chỉ gồm `PillarVFE` +
    `PointPillarScatter` + `BaseBEVBackbone`, toàn bộ là tích chập 2D thường
    của PyTorch. spconv chỉ làm đúng một việc: gom điểm vào lưới ô — một
    phép biến đổi tất định chạy trên CPU (chính tên `Point2VoxelCPU3d` đã
    nói vậy). Vì thế kết quả trùng khớp chứ không sai số.

    **Bốn quy ước phải khớp chính xác** (sai một cái là detector cho kết quả
    rác, xác nhận bằng cách đọc trực tiếp mã nguồn official):
      1. `voxel_coords` theo thứ tự **`[z, y, x]`** — đảo so với xyz. Xác
         nhận ở `PillarVFE.forward`: `coords[:, 3]` nhân `voxel_x`,
         `coords[:, 2]` nhân `voxel_y`, `coords[:, 1]` nhân `voxel_z`; và
         comment "zyx order" trong `PointPillarScatter`. Cột batch index
         được `collate_batch_list` chèn thêm vào TRƯỚC, nên hàm ở đây trả về
         đúng 3 cột.
      2. Điểm nằm ngoài `coors_range` bị loại (biên dưới đóng, biên trên mở).
      3. Mỗi ô giữ tối đa `max_points_per_voxel` điểm, theo **thứ tự điểm
         xuất hiện** trong point cloud; điểm thừa bị bỏ.
      4. Số ô chặn ở `max_num_voxels`, ưu tiên ô nào **được chạm tới trước**.
         Ô bị cắt thì mọi điểm của nó bị bỏ, nhưng ô đã nhận vẫn tiếp tục
         nhận thêm điểm.

Phụ thuộc module nội bộ:
    Không có — module thuần NumPy, cố ý không phụ thuộc `opencood` để test
    được kể cả khi môi trường detector chưa sẵn sàng.

Không được phụ thuộc ngược:
    Chỉ `main_code.data` (cụ thể là WI-1.1 `detector_export.py`) dùng module
    này. Các subpackage khác không cần biết tới voxel hoá.

Ràng buộc dữ liệu:
    Không tự đặt ra hằng số nào — mọi tham số (kích thước ô, miền không gian,
    giới hạn điểm/ô) đều lấy từ mục `preprocess` trong config của checkpoint
    chính thức qua `PillarVoxelizer.from_hypes()`.

Tác dụng phụ:
    Không có — hàm thuần, không sửa mảng đầu vào, không ghi đĩa.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VoxelizedFrame:
    """Kết quả voxel hoá một point cloud, đúng khuôn `PillarVFE` mong đợi.

    Ràng buộc:
        Ba mảng có cùng số hàng đầu tiên (số ô). Tên các trường trùng khớp
        tên khoá mà `SpVoxelPreprocessor.preprocess()` trả về để WI-1.1 thay
        thế được trực tiếp.
    """

    voxel_features: np.ndarray
    """`(n_voxels, max_points_per_voxel, num_point_features)`, float32. Các
    điểm trong từng ô; chỗ trống đệm 0."""

    voxel_coords: np.ndarray
    """`(n_voxels, 3)`, int32. Chỉ số ô theo thứ tự **`[z, y, x]`** (chưa có
    cột batch index — cột đó do bước collate chèn thêm)."""

    voxel_num_points: np.ndarray
    """`(n_voxels,)`, int32. Số điểm THẬT trong từng ô (không tính phần đệm),
    dùng để tính trung bình điểm trong `PillarVFE`."""

    def __len__(self) -> int:
        """Số ô (pillar) không rỗng của frame này."""
        return int(self.voxel_coords.shape[0])

    def to_opencood_dict(self) -> dict[str, np.ndarray]:
        """Chuyển thành dict đúng khuôn `SpVoxelPreprocessor.preprocess()`.

        Trả về:
            Dict 3 khoá `voxel_features`, `voxel_coords`, `voxel_num_points`
            — dùng thay thế trực tiếp cho output của preprocessor chính thức.
        """
        return {
            "voxel_features": self.voxel_features,
            "voxel_coords": self.voxel_coords,
            "voxel_num_points": self.voxel_num_points,
        }


class PillarVoxelizer:
    """Bộ voxel hoá thuần NumPy, thay `spconv.utils.Point2VoxelCPU3d`."""

    def __init__(
        self,
        voxel_size: list[float],
        coors_range: list[float],
        max_points_per_voxel: int,
        max_num_voxels: int,
        num_point_features: int = 4,
    ) -> None:
        """Khởi tạo bộ voxel hoá.

        Tham số:
            voxel_size: Kích thước ô `[vx, vy, vz]`, đơn vị mét.
            coors_range: Miền không gian
                `[x_min, y_min, z_min, x_max, y_max, z_max]`, đơn vị mét.
            max_points_per_voxel: Số điểm tối đa giữ trong một ô.
            max_num_voxels: Số ô tối đa của một frame.
            num_point_features: Số kênh mỗi điểm. PointPillar dùng 4
                (x, y, z, intensity).

        Ngoại lệ:
            ValueError: nếu `voxel_size`/`coors_range` sai độ dài, hoặc có
                giá trị không dương ở `voxel_size`, hoặc miền không gian có
                cạnh không dương.
        """
        if len(voxel_size) != 3:
            raise ValueError(f"voxel_size phải có 3 phần tử, nhận {len(voxel_size)}.")
        if len(coors_range) != 6:
            raise ValueError(f"coors_range phải có 6 phần tử, nhận {len(coors_range)}.")

        self.voxel_size = np.asarray(voxel_size, dtype=np.float32)
        self.coors_range = np.asarray(coors_range, dtype=np.float32)
        if np.any(self.voxel_size <= 0):
            raise ValueError(f"voxel_size phải dương, nhận {voxel_size}.")

        kich_thuoc_mien = self.coors_range[3:6] - self.coors_range[0:3]
        if np.any(kich_thuoc_mien <= 0):
            raise ValueError(
                f"coors_range phải có max > min ở cả 3 trục, nhận {coors_range}."
            )

        self.max_points_per_voxel = int(max_points_per_voxel)
        self.max_num_voxels = int(max_num_voxels)
        self.num_point_features = int(num_point_features)

        # Làm tròn (không phải floor) để khớp đúng cách opencood tính
        # grid_size trong SpVoxelPreprocessor.__init__.
        self.grid_size = np.round(kich_thuoc_mien / self.voxel_size).astype(np.int64)

    @classmethod
    def from_hypes(
        cls, hypes: dict[str, Any], train: bool = False
    ) -> "PillarVoxelizer":
        """Dựng bộ voxel hoá từ config của checkpoint chính thức.

        Đọc đúng mục `preprocess` mà `SpVoxelPreprocessor.__init__` dùng, nên
        không có tham số nào bị đặt lại bằng tay ở phía main_code.

        Tham số:
            hypes: Dict cấu hình đọc từ checkpoint
                (`main_code.data.checkpoint_loader.load_detector_hypes`).
            train: False (mặc định) dùng `max_voxel_test`, True dùng
                `max_voxel_train` — giống nhánh rẽ trong
                `SpVoxelPreprocessor.__init__`. Toàn bộ dự án chỉ suy luận,
                không huấn luyện lại detector, nên luôn để False.

        Trả về:
            PillarVoxelizer đã cấu hình khớp checkpoint.

        Ngoại lệ:
            KeyError: nếu `hypes` thiếu khoá `preprocess` hoặc các khoá con
                bắt buộc — biên hệ thống, báo rõ thay vì chạy với mặc định.
        """
        preprocess = hypes["preprocess"]
        args = preprocess["args"]
        return cls(
            voxel_size=args["voxel_size"],
            coors_range=preprocess["cav_lidar_range"],
            max_points_per_voxel=args["max_points_per_voxel"],
            max_num_voxels=(
                args["max_voxel_train"] if train else args["max_voxel_test"]
            ),
        )

    def _frame_rong(self) -> VoxelizedFrame:
        """Tạo kết quả rỗng đúng shape/dtype khi không còn điểm nào hợp lệ."""
        return VoxelizedFrame(
            voxel_features=np.zeros(
                (0, self.max_points_per_voxel, self.num_point_features),
                dtype=np.float32,
            ),
            voxel_coords=np.zeros((0, 3), dtype=np.int32),
            voxel_num_points=np.zeros((0,), dtype=np.int32),
        )

    def __call__(self, points: np.ndarray) -> VoxelizedFrame:
        """Voxel hoá một point cloud.

        Cài đặt vectorised hoàn toàn bằng NumPy (không vòng lặp Python trên
        từng điểm) vì hàm này chạy trên khoảng 22.000 point cloud
        (11.197 frame x 2 agent) ở WI-1.1.

        Tham số:
            points: `(n_points, >= 3)`. Ba cột đầu là x, y, z; các cột sau là
                đặc trưng bổ sung (PointPillar dùng thêm intensity). Nếu có
                nhiều cột hơn `num_point_features` thì phần dư bị cắt.

        Trả về:
            VoxelizedFrame với 3 mảng đúng khuôn `PillarVFE` mong đợi. Số ô
            có thể bằng 0 nếu mọi điểm đều nằm ngoài `coors_range`.

        Ngoại lệ:
            ValueError: nếu `points` không phải mảng 2 chiều có ít nhất 3 cột.

        Tác dụng phụ:
            Không có — không sửa mảng `points` truyền vào.
        """
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(
                f"Point cloud phải có shape (n_points, >= 3), nhận {points.shape}."
            )
        points = points[:, : self.num_point_features]

        # Quy ước 2: biên dưới đóng, biên trên mở.
        ben_trong = np.all(
            (points[:, :3] >= self.coors_range[0:3])
            & (points[:, :3] < self.coors_range[3:6]),
            axis=1,
        )
        points = points[ben_trong]
        if points.shape[0] == 0:
            return self._frame_rong()

        chi_so_xyz = np.floor(
            (points[:, :3] - self.coors_range[0:3]) / self.voxel_size
        ).astype(np.int64)
        # Chặn biên phòng sai số dấu phẩy động ngay sát mép miền.
        np.clip(chi_so_xyz, 0, self.grid_size - 1, out=chi_so_xyz)

        # Gộp 3 chỉ số thành một khoá phẳng để nhóm bằng np.unique.
        khoa_phang = (
            chi_so_xyz[:, 2] * self.grid_size[1] * self.grid_size[0]
            + chi_so_xyz[:, 1] * self.grid_size[0]
            + chi_so_xyz[:, 0]
        )
        _, diem_dau_tien, chi_muc_nguoc = np.unique(
            khoa_phang, return_index=True, return_inverse=True
        )
        chi_muc_nguoc = chi_muc_nguoc.ravel()

        # Quy ước 4: đánh số ô theo thứ tự ô được CHẠM TỚI TRƯỚC, không theo
        # thứ tự khoá tăng dần mà np.unique trả về.
        thu_tu_cham = np.argsort(diem_dau_tien, kind="stable")
        thu_hang_cua_o = np.empty(thu_tu_cham.shape[0], dtype=np.int64)
        thu_hang_cua_o[thu_tu_cham] = np.arange(thu_tu_cham.shape[0])
        o_cua_diem = thu_hang_cua_o[chi_muc_nguoc]

        so_o = min(thu_tu_cham.shape[0], self.max_num_voxels)

        # Quy ước 3: xếp điểm theo ô, GIỮ NGUYÊN thứ tự xuất hiện trong ô
        # (sort ổn định) rồi tính vị trí chỗ ngồi của từng điểm trong ô.
        thu_tu_diem = np.argsort(o_cua_diem, kind="stable")
        o_da_sap = o_cua_diem[thu_tu_diem]
        so_diem_moi_o = np.bincount(o_da_sap, minlength=thu_tu_cham.shape[0])
        vi_tri_bat_dau = np.concatenate(([0], np.cumsum(so_diem_moi_o)[:-1]))
        cho_ngoi = np.arange(o_da_sap.shape[0]) - vi_tri_bat_dau[o_da_sap]

        giu_lai = (o_da_sap < so_o) & (cho_ngoi < self.max_points_per_voxel)

        voxel_features = np.zeros(
            (so_o, self.max_points_per_voxel, self.num_point_features),
            dtype=np.float32,
        )
        voxel_features[o_da_sap[giu_lai], cho_ngoi[giu_lai]] = points[
            thu_tu_diem[giu_lai]
        ]
        voxel_num_points = np.minimum(
            so_diem_moi_o[:so_o], self.max_points_per_voxel
        ).astype(np.int32)

        # Quy ước 1: toạ độ ô theo [z, y, x], lấy từ điểm đầu tiên chạm vào ô.
        diem_dai_dien = diem_dau_tien[thu_tu_cham][:so_o]
        voxel_coords = chi_so_xyz[diem_dai_dien][:, ::-1].astype(np.int32)

        return VoxelizedFrame(
            voxel_features=voxel_features,
            voxel_coords=voxel_coords,
            voxel_num_points=voxel_num_points,
        )
