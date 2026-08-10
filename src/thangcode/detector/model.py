"""Kiến trúc mạng PointPillar, viết lại cho ``thangcode``.

Viết riêng để gói này không import gì từ repo ``V2U4Real``. Tên các thuộc tính
(``pillar_vfe``, ``backbone``, ``cls_head``, ``reg_head``, ``pfn_layers``,
``blocks``, ``deblocks``) **phải giữ nguyên**, vì chúng chính là khoá trong
file trọng số của checkpoint chính thức -- đổi tên là checkpoint không nạp
được.

Ba tầng nối tiếp nhau:

1. :class:`PillarVFE` -- mỗi ô (pillar) chứa tối đa 32 điểm; tầng này rút gọn
   chúng thành **một** vector đặc trưng 64 chiều. Mỗi điểm được bổ sung toạ độ
   tương đối so với tâm cụm và so với tâm ô, nên mạng biết điểm nằm đâu trong ô.
2. :class:`PointPillarScatter` -- rải các vector đó về đúng vị trí trên ảnh
   BEV (nhìn từ trên xuống), biến dữ liệu thưa thành ảnh 2D dày đặc.
3. :class:`BaseBEVBackbone` -- mạng tích chập 2D thường trên ảnh BEV, gồm 3
   nhánh với độ phân giải giảm dần rồi được upsample và ghép lại.

Cuối cùng hai đầu 1x1 conv cho ra bản đồ phân loại (``psm``) và bản đồ hồi quy
hộp (``rm``).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PFNLayer(nn.Module):
    """Một tầng của mạng đặc trưng pillar: tuyến tính -> chuẩn hoá -> max."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_norm: bool = True,
        last_layer: bool = False,
    ):
        super().__init__()
        self.last_vfe = last_layer
        self.use_norm = use_norm
        if not last_layer:
            out_channels = out_channels // 2

        if use_norm:
            self.linear = nn.Linear(in_channels, out_channels, bias=False)
            self.norm = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)
        else:
            self.linear = nn.Linear(in_channels, out_channels, bias=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.linear(inputs)
        if self.use_norm:
            x = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = F.relu(x)
        x_max = torch.max(x, dim=1, keepdim=True)[0]
        if self.last_vfe:
            return x_max
        # Tầng không phải cuối: ghép đặc trưng điểm với đặc trưng gộp của ô,
        # để tầng sau thấy được cả chi tiết lẫn ngữ cảnh.
        return torch.cat([x, x_max.repeat(1, inputs.shape[1], 1)], dim=2)


class PillarVFE(nn.Module):
    """Rút gọn các điểm trong mỗi ô thành một vector đặc trưng."""

    def __init__(
        self,
        model_cfg: dict,
        num_point_features: int,
        voxel_size: list[float],
        point_cloud_range: list[float],
    ):
        super().__init__()
        self.use_norm = model_cfg["use_norm"]
        self.with_distance = model_cfg["with_distance"]
        self.use_absolute_xyz = model_cfg["use_absolute_xyz"]

        # Mỗi điểm được nối thêm: lệch so với tâm cụm (3) và lệch so với tâm ô (3).
        num_point_features += 6 if self.use_absolute_xyz else 3
        if self.with_distance:
            num_point_features += 1

        self.num_filters = model_cfg["num_filters"]
        num_filters = [num_point_features] + list(self.num_filters)
        self.pfn_layers = nn.ModuleList(
            [
                PFNLayer(
                    num_filters[i],
                    num_filters[i + 1],
                    self.use_norm,
                    last_layer=(i >= len(num_filters) - 2),
                )
                for i in range(len(num_filters) - 1)
            ]
        )

        self.voxel_x, self.voxel_y, self.voxel_z = voxel_size
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

    @staticmethod
    def _padding_mask(actual_num: torch.Tensor, max_num: int) -> torch.Tensor:
        """Đánh dấu vị trí là điểm thật, phân biệt với phần đệm 0."""
        actual = torch.unsqueeze(actual_num, 1)
        limits = torch.arange(max_num, dtype=torch.int, device=actual_num.device).view(1, -1)
        return actual.int() > limits

    def forward(self, batch: dict) -> dict:
        features_in = batch["voxel_features"]
        num_points = batch["voxel_num_points"]
        coords = batch["voxel_coords"]

        # Lệch so với tâm cụm các điểm thật trong ô.
        points_mean = features_in[:, :, :3].sum(dim=1, keepdim=True) / num_points.type_as(
            features_in
        ).view(-1, 1, 1)
        f_cluster = features_in[:, :, :3] - points_mean

        # Lệch so với tâm hình học của ô. coords là [batch, z, y, x].
        f_center = torch.zeros_like(features_in[:, :, :3])
        f_center[:, :, 0] = features_in[:, :, 0] - (
            coords[:, 3].to(features_in.dtype).unsqueeze(1) * self.voxel_x + self.x_offset
        )
        f_center[:, :, 1] = features_in[:, :, 1] - (
            coords[:, 2].to(features_in.dtype).unsqueeze(1) * self.voxel_y + self.y_offset
        )
        f_center[:, :, 2] = features_in[:, :, 2] - (
            coords[:, 1].to(features_in.dtype).unsqueeze(1) * self.voxel_z + self.z_offset
        )

        parts = (
            [features_in, f_cluster, f_center]
            if self.use_absolute_xyz
            else [features_in[..., 3:], f_cluster, f_center]
        )
        if self.with_distance:
            parts.append(torch.norm(features_in[:, :, :3], 2, 2, keepdim=True))
        features = torch.cat(parts, dim=-1)

        # Zero hoá phần đệm để nó không ảnh hưởng phép max ở PFNLayer.
        mask = self._padding_mask(num_points, features.shape[1])
        features = features * torch.unsqueeze(mask, -1).type_as(features)

        for layer in self.pfn_layers:
            features = layer(features)
        # Chỉ bỏ chiều "điểm trong ô" (đã bị max gộp còn 1), không dùng
        # squeeze() trần: với frame chỉ có đúng một ô, squeeze() sẽ bóp luôn cả
        # chiều số ô và làm hỏng shape ở bước scatter.
        batch["pillar_features"] = features.squeeze(1)
        return batch


class PointPillarScatter(nn.Module):
    """Rải đặc trưng của các ô thưa về đúng ô lưới trên ảnh BEV."""

    def __init__(self, model_cfg: dict):
        super().__init__()
        self.num_bev_features = model_cfg["num_features"]
        self.nx, self.ny, self.nz = model_cfg["grid_size"]
        if self.nz != 1:
            raise ValueError(f"PointPillar chỉ hỗ trợ một lớp theo z, nhận nz={self.nz}")

    def forward(self, batch: dict) -> dict:
        pillar_features, coords = batch["pillar_features"], batch["voxel_coords"]
        batch_size = int(coords[:, 0].max().item()) + 1

        spatial_maps = []
        for batch_index in range(batch_size):
            canvas = torch.zeros(
                self.num_bev_features,
                self.nz * self.nx * self.ny,
                dtype=pillar_features.dtype,
                device=pillar_features.device,
            )
            selected = coords[:, 0] == batch_index
            this_coords = coords[selected, :]
            # coords là [batch, z, y, x] -> chỉ số phẳng theo hàng y, cột x.
            indices = (
                this_coords[:, 1] + this_coords[:, 2] * self.nx + this_coords[:, 3]
            ).long()
            canvas[:, indices] = pillar_features[selected, :].t()
            spatial_maps.append(canvas)

        stacked = torch.stack(spatial_maps, 0)
        batch["spatial_features"] = stacked.view(
            batch_size, self.num_bev_features * self.nz, self.ny, self.nx
        )
        return batch


class BaseBEVBackbone(nn.Module):
    """Mạng tích chập 2D trên ảnh BEV: nhiều nhánh, upsample rồi ghép lại."""

    def __init__(self, model_cfg: dict, input_channels: int):
        super().__init__()
        layer_nums = model_cfg["layer_nums"]
        layer_strides = model_cfg["layer_strides"]
        num_filters = model_cfg["num_filters"]
        upsample_strides = model_cfg["upsample_strides"]
        num_upsample_filters = model_cfg["num_upsample_filter"]

        if not (len(layer_nums) == len(layer_strides) == len(num_filters)):
            raise ValueError("layer_nums/layer_strides/num_filters phải cùng độ dài")
        if len(upsample_strides) != len(num_upsample_filters):
            raise ValueError("upsample_strides và num_upsample_filter phải cùng độ dài")

        in_channels = [input_channels, *num_filters[:-1]]
        self.blocks = nn.ModuleList()
        self.deblocks = nn.ModuleList()

        for index, num_layers in enumerate(layer_nums):
            layers: list[nn.Module] = [
                nn.ZeroPad2d(1),
                nn.Conv2d(
                    in_channels[index], num_filters[index], kernel_size=3,
                    stride=layer_strides[index], padding=0, bias=False,
                ),
                nn.BatchNorm2d(num_filters[index], eps=1e-3, momentum=0.01),
                nn.ReLU(),
            ]
            for _ in range(num_layers):
                layers += [
                    nn.Conv2d(
                        num_filters[index], num_filters[index],
                        kernel_size=3, padding=1, bias=False,
                    ),
                    nn.BatchNorm2d(num_filters[index], eps=1e-3, momentum=0.01),
                    nn.ReLU(),
                ]
            self.blocks.append(nn.Sequential(*layers))
            self.deblocks.append(
                nn.Sequential(
                    nn.ConvTranspose2d(
                        num_filters[index], num_upsample_filters[index],
                        upsample_strides[index], stride=upsample_strides[index],
                        bias=False,
                    ),
                    nn.BatchNorm2d(num_upsample_filters[index], eps=1e-3, momentum=0.01),
                    nn.ReLU(),
                )
            )
        self.num_bev_features = sum(num_upsample_filters)

    def forward(self, batch: dict) -> dict:
        x = batch["spatial_features"]
        ups = []
        for block, deblock in zip(self.blocks, self.deblocks):
            x = block(x)
            ups.append(deblock(x))
        batch["spatial_features_2d"] = torch.cat(ups, dim=1) if len(ups) > 1 else ups[0]
        return batch


class PointPillar(nn.Module):
    """Toàn bộ detector: pillar -> BEV -> tích chập -> hai đầu dự đoán."""

    def __init__(self, args: dict):
        super().__init__()
        self.pillar_vfe = PillarVFE(
            args["pillar_vfe"],
            num_point_features=4,
            voxel_size=args["voxel_size"],
            point_cloud_range=args["lidar_range"],
        )
        self.scatter = PointPillarScatter(args["point_pillar_scatter"])
        self.backbone = BaseBEVBackbone(args["base_bev_backbone"], 64)
        self.cls_head = nn.Conv2d(128 * 3, args["anchor_number"], kernel_size=1)
        self.reg_head = nn.Conv2d(128 * 3, 7 * args["anchor_num"], kernel_size=1)

    def forward(self, data_dict: dict) -> dict:
        processed = data_dict["processed_lidar"]
        batch = {
            "voxel_features": processed["voxel_features"],
            "voxel_coords": processed["voxel_coords"],
            "voxel_num_points": processed["voxel_num_points"],
        }
        batch = self.backbone(self.scatter(self.pillar_vfe(batch)))
        spatial = batch["spatial_features_2d"]
        return {"psm": self.cls_head(spatial), "rm": self.reg_head(spatial)}
