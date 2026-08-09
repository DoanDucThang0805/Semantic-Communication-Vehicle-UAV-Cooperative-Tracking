"""Kiểm tra association và Kalman tracker của ``thangcode.core``.

Các test dùng dữ liệu tổng hợp có đáp án biết trước, để khẳng định hành vi
đúng theo lý thuyết chứ không chỉ "chạy không lỗi".
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thangcode.core.association import associate_objects  # noqa: E402
from thangcode.core.tracking import (  # noqa: E402
    NEVER_UPDATED_EXTERNALLY,
    KalmanTracker,
)


class AssociationTests(unittest.TestCase):
    """Ghép cặp phải đúng 1-1, tôn trọng ngưỡng và giữ lại phần không khớp."""

    def test_matches_nearest_pairs_one_to_one(self):
        ego = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
        uav = np.array([[20.4, 0.0, 0.0], [0.5, 0.0, 0.0]])
        result = associate_objects(ego, uav, gate_m=5.0)

        self.assertEqual(result.n_matched, 2)
        pairs = {(ego_index, uav_index) for ego_index, uav_index, _ in result.matches}
        self.assertEqual(pairs, {(0, 1), (1, 0)})
        self.assertEqual(result.unmatched_ego, [])
        self.assertEqual(result.unmatched_uav, [])

    def test_gate_rejects_far_pairs(self):
        """Chỉ còn 1 lựa chọn nhưng quá xa thì vẫn phải từ chối ghép."""
        ego = np.array([[0.0, 0.0, 0.0]])
        uav = np.array([[50.0, 0.0, 0.0]])
        result = associate_objects(ego, uav, gate_m=5.0)

        self.assertEqual(result.n_matched, 0)
        self.assertEqual(result.unmatched_ego, [0])
        self.assertEqual(result.unmatched_uav, [0])

    def test_uav_only_object_is_reported_as_unmatched(self):
        """Vật thể chỉ UAV thấy chính là giá trị của hợp tác -- không được mất."""
        ego = np.array([[0.0, 0.0, 0.0]])
        uav = np.array([[0.3, 0.0, 0.0], [80.0, 60.0, 0.0]])
        result = associate_objects(ego, uav, gate_m=5.0)

        self.assertEqual(result.n_matched, 1)
        self.assertEqual(result.unmatched_uav, [1])

    def test_empty_input_does_not_crash(self):
        result = associate_objects(np.zeros((0, 3)), np.array([[1.0, 1.0, 0.0]]))
        self.assertEqual(result.n_matched, 0)
        self.assertEqual(result.unmatched_uav, [0])


class KalmanTrackerTests(unittest.TestCase):
    """Bộ lọc phải học được vận tốc và phản ánh đúng độ bất định."""

    def test_learns_constant_velocity_from_positions_only(self):
        """Chỉ đo vị trí, nhưng sau vài frame phải suy ra được vận tốc."""
        tracker = KalmanTracker(dt=0.1)
        speed_mps = 5.0
        for step in range(40):
            tracker.predict()
            tracker.update(
                [{"x": speed_mps * step * 0.1, "y": 0.0, "sigma_pos": 0.5}],
                external=False,
            )

        self.assertEqual(len(tracker.tracks), 1)
        track = tracker.tracks[0]
        self.assertAlmostEqual(float(track.velocity[0]), speed_mps, delta=0.5)
        self.assertAlmostEqual(float(track.velocity[1]), 0.0, delta=0.5)

    def test_uncertainty_grows_without_observation_and_shrinks_after_update(self):
        """Đây là cơ chế khiến tin từ UAV có giá trị khi xe mất dấu lâu."""
        tracker = KalmanTracker(dt=0.1)
        tracker.update([{"x": 0.0, "y": 0.0, "sigma_pos": 0.5}], external=False)
        initial_std = tracker.tracks[0].position_std_m

        for _ in range(5):
            tracker.predict()
        drifted_std = tracker.tracks[0].position_std_m
        self.assertGreater(drifted_std, initial_std)

        tracker.update([{"x": 0.1, "y": 0.0, "sigma_pos": 0.5}], external=False)
        self.assertLess(tracker.tracks[0].position_std_m, drifted_std)

    def test_external_flag_tracks_time_since_uav_message(self):
        """``frames_since_external`` là đặc trưng cốt lõi của receiver belief."""
        tracker = KalmanTracker(dt=0.1)
        tracker.update([{"x": 0.0, "y": 0.0, "sigma_pos": 0.5}], external=False)
        self.assertEqual(
            tracker.tracks[0].frames_since_external, NEVER_UPDATED_EXTERNALLY
        )

        tracker.update([{"x": 0.05, "y": 0.0, "sigma_pos": 0.5}], external=True)
        self.assertEqual(tracker.tracks[0].frames_since_external, 0)

        for _ in range(3):
            tracker.predict()
        self.assertEqual(tracker.tracks[0].frames_since_external, 3)

    def test_track_is_removed_after_too_many_missed_frames(self):
        tracker = KalmanTracker(dt=0.1, max_missed_frames=3)
        tracker.update([{"x": 0.0, "y": 0.0, "sigma_pos": 0.5}], external=False)
        for _ in range(5):
            tracker.predict()
        tracker.update([], external=False)
        self.assertEqual(len(tracker.tracks), 0)

    def test_distant_observation_spawns_new_track_instead_of_hijacking(self):
        tracker = KalmanTracker(dt=0.1, gate_m=5.0)
        tracker.update([{"x": 0.0, "y": 0.0, "sigma_pos": 0.5}], external=False)
        tracker.predict()
        tracker.update([{"x": 60.0, "y": 0.0, "sigma_pos": 0.5}], external=False)

        self.assertEqual(len(tracker.tracks), 2)
        self.assertEqual({t.track_id for t in tracker.tracks}, {1, 2})


if __name__ == "__main__":
    unittest.main()
