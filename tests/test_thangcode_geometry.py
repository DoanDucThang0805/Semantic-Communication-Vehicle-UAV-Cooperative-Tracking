"""Đối sánh ``thangcode.core.geometry`` (tự viết) với ``rba_v2u.geometry``.

``thangcode`` cố tình không import từ ``src/rba_v2u`` (xem docstring của
``src/thangcode/core/geometry.py``). Test này là nơi duy nhất import cả hai
để xác nhận bản tự viết cho đúng cùng con số với bản pipeline gốc đã được xác
minh qua ``tests/test_core.py::test_pose_convention`` và qua nguồn V2U4Real
chính thức (ghi trong MANIFEST.md).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.geometry import (  # noqa: E402
    pose_to_pose as official_pose_to_pose,
    transform_center_yaw,
)
from thangcode.core.geometry import (  # noqa: E402
    pose_to_pose as thangcode_pose_to_pose,
    transform_points,
)

# Repo V2U4Real chính thức (clone riêng, không phải một phần của dự án này).
V2U4REAL_REPO = ROOT / "V2U4Real"
HAS_V2U4REAL_REPO = (V2U4REAL_REPO / "opencood" / "utils" / "transformation_utils.py").is_file()

# Cặp pose ego/UAV thật, lấy từ
# data/v2u4real_dataset/train/2025-07-17-16-12_1/{1,2}/yaml/ouster/1752740121.4.yaml
REAL_EGO_POSE = [82.842055141, 569.5851939971, 5.0334432026,
                  -179.1640918341, -100.7948127716, 1.3734211618]
REAL_UAV_POSE = [74.7412897257, 544.443688552, -44.5597816474,
                  -178.6403056671, -97.1801467465, 2.1883094413]


class ThangcodeGeometryMatchesOfficial(unittest.TestCase):
    """Bản tự viết trong thangcode phải cho đúng cùng số với bản pipeline gốc."""

    def test_matches_official_on_canonical_test_case(self):
        """Case test gốc: dịch chuyển thuần túy 10m theo x, không xoay."""
        official = official_pose_to_pose([10, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0])
        thangcode = thangcode_pose_to_pose([10, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(official, thangcode, atol=1e-12)

        official_center, official_yaw = transform_center_yaw(
            np.array([1.0, 2.0, 0.0]), 0.0, official
        )
        thangcode_center = transform_points(
            np.array([[1.0, 2.0, 0.0]]), thangcode
        )[0]
        np.testing.assert_allclose(official_center, thangcode_center, atol=1e-12)
        self.assertAlmostEqual(official_yaw, 0.0)

    def test_matches_official_on_real_dataset_pose(self):
        """Cặp pose ego/UAV thật từ dataset -- không phải case tổng hợp."""
        official = official_pose_to_pose(REAL_UAV_POSE, REAL_EGO_POSE)
        thangcode = thangcode_pose_to_pose(REAL_UAV_POSE, REAL_EGO_POSE)
        np.testing.assert_allclose(official, thangcode, atol=1e-9)

    def test_transform_points_matches_transform_center_yaw_batched(self):
        """``transform_points`` (nhiều điểm) phải khớp ``transform_center_yaw`` (1 điểm)."""
        transform = official_pose_to_pose(REAL_UAV_POSE, REAL_EGO_POSE)
        points = np.array([[1.0, 2.0, 0.5], [-3.0, 4.0, -1.0], [0.0, 0.0, 0.0]])
        batched = transform_points(points, transform)
        for i, point in enumerate(points):
            expected_center, _ = transform_center_yaw(point, 0.0, transform)
            np.testing.assert_allclose(batched[i], expected_center, atol=1e-9)

    @unittest.skipUnless(
        HAS_V2U4REAL_REPO,
        "V2U4Real chưa được clone vào thư mục V2U4Real/ -- bỏ qua đối sánh với source gốc.",
    )
    def test_matches_official_v2u4real_opencood_source(self):
        """Đối sánh trực tiếp với ``opencood.utils.transformation_utils.x1_to_x2``.

        Đây là bản chính thức thật của V2U4Real (không phải ``rba_v2u``, vốn
        chỉ là bản re-implementation trong chính dự án này). ``x_to_world``/
        ``x1_to_x2`` dùng đúng convention ZYX/NED, xác nhận độc lập rằng
        ``thangcode.core.geometry`` tính đúng theo nguồn gốc thật.
        """
        sys.path.insert(0, str(V2U4REAL_REPO))
        from opencood.utils.transformation_utils import x1_to_x2

        official_v2u4real = x1_to_x2(REAL_UAV_POSE, REAL_EGO_POSE)
        thangcode = thangcode_pose_to_pose(REAL_UAV_POSE, REAL_EGO_POSE)
        np.testing.assert_allclose(official_v2u4real, thangcode, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
