"""Kiểm tra ``thangcode.core.utility``.

Trọng tâm là 2 nhóm bất biến:

* **Chống rò rỉ đáp án** -- đặc trưng tuyệt đối không được chứa thông tin chỉ
  có nhờ biết ground truth. Đây là gate G0 của bản thảo, hỏng là toàn bộ kết
  quả mất giá trị.
* **Utility phải phản ánh đúng trực giác** -- tin kéo ước lượng lại gần sự
  thật thì utility dương; tin đẩy ra xa thì âm.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thangcode.core.tracking import NEVER_UPDATED_EXTERNALLY, KalmanTracker  # noqa: E402
from thangcode.core.utility import (  # noqa: E402
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    MISS_PENALTY_M,
    ChannelState,
    assert_no_leakage,
    candidate_features,
    counterfactual_utility,
    is_beneficial,
)


def _tracker_with_track_at(x: float, y: float) -> KalmanTracker:
    """Tracker có sẵn đúng một track tại vị trí cho trước."""
    tracker = KalmanTracker(dt=0.1)
    tracker.update([{"x": x, "y": y, "sigma_pos": 0.5}], external=False)
    return tracker


class LeakageGuardTests(unittest.TestCase):
    """Gate G0: không trường nào từ ground truth được vào đặc trưng."""

    def test_declared_feature_columns_are_clean(self):
        assert_no_leakage(FEATURE_COLUMNS)

    def test_forbidden_column_is_rejected(self):
        for forbidden in sorted(FORBIDDEN_FEATURE_COLUMNS):
            with self.assertRaises(ValueError):
                assert_no_leakage(FEATURE_COLUMNS + [forbidden])

    def test_generated_features_match_declared_columns_exactly(self):
        """Đặc trưng sinh ra phải khớp đúng danh sách đã khai báo, không dư."""
        tracker = _tracker_with_track_at(0.0, 0.0)
        features = candidate_features(
            tracker.tracks[0],
            {"x": 1.0, "y": 0.0, "sigma_pos": 1.0},
            ChannelState(),
            tracker,
        )
        self.assertEqual(sorted(features), sorted(FEATURE_COLUMNS))

    def test_features_do_not_change_when_truth_changes(self):
        """Bằng chứng trực tiếp: đặc trưng độc lập hoàn toàn với đáp án.

        Cùng một tin, cùng một trạng thái xe, nhưng vị trí thật khác nhau ->
        utility phải khác, còn đặc trưng phải y hệt.

        Hai vị trí thật được đặt về hai phía đối nhau. Nếu đặt cùng phía trên
        cùng một trục thì utility sẽ bằng nhau: cập nhật Kalman dịch track đi
        một đoạn cố định, và mức giảm sai số chỉ phụ thuộc hình chiếu của đoạn
        dịch đó lên hướng tới sự thật, không phụ thuộc sự thật ở gần hay xa.
        """
        detection = {"x": 1.0, "y": 0.0, "sigma_pos": 1.0}
        tracker = _tracker_with_track_at(0.0, 0.0)
        track = tracker.tracks[0]

        features = candidate_features(track, detection, ChannelState(), tracker)
        # Sự thật cùng phía với tin -> tin kéo lại gần, utility dương.
        utility_same_side = counterfactual_utility(
            track, detection, np.array([1.0, 0.0]), tracker
        )
        # Sự thật ngược phía -> chính tin đó đẩy ra xa, utility âm.
        utility_opposite = counterfactual_utility(
            track, detection, np.array([-5.0, 0.0]), tracker
        )
        features_again = candidate_features(track, detection, ChannelState(), tracker)

        self.assertEqual(features, features_again)
        self.assertGreater(utility_same_side, 0.0)
        self.assertLess(utility_opposite, 0.0)


class FeatureContentTests(unittest.TestCase):
    """Đặc trưng phải mô tả đúng trạng thái xe."""

    def test_missing_track_uses_initial_uncertainty(self):
        """Chưa có track nghĩa là xe mù về vật thể -- phải thể hiện bằng số."""
        tracker = KalmanTracker(dt=0.1)
        features = candidate_features(
            None, {"x": 5.0, "y": 0.0, "sigma_pos": 1.0}, ChannelState(), tracker
        )
        self.assertEqual(features["track_age"], 0.0)
        self.assertEqual(features["time_since_external"], NEVER_UPDATED_EXTERNALLY)
        self.assertEqual(features["receiver_pos_std"], tracker.initial_position_std)

    def test_uncertainty_feature_grows_while_track_is_unobserved(self):
        """Càng lâu không thấy, đặc trưng bất định càng lớn -- tin càng đáng gửi."""
        tracker = _tracker_with_track_at(0.0, 0.0)
        detection = {"x": 0.5, "y": 0.0, "sigma_pos": 1.0}

        fresh = candidate_features(tracker.tracks[0], detection, ChannelState(), tracker)
        for _ in range(10):
            tracker.predict()
        stale = candidate_features(tracker.tracks[0], detection, ChannelState(), tracker)

        self.assertGreater(stale["receiver_pos_std"], fresh["receiver_pos_std"])
        self.assertGreater(stale["receiver_cov_trace"], fresh["receiver_cov_trace"])
        self.assertGreater(stale["time_since_external"], fresh["time_since_external"])

    def test_channel_state_is_carried_into_features(self):
        tracker = _tracker_with_track_at(0.0, 0.0)
        channel = ChannelState(snr_db=3.0, p_loss=0.25, delay_ms=60.0, agent_distance_m=42.0)
        features = candidate_features(
            tracker.tracks[0], {"x": 0.5, "y": 0.0, "sigma_pos": 1.0}, channel, tracker
        )
        self.assertEqual(features["snr_db"], 3.0)
        self.assertEqual(features["p_loss"], 0.25)
        self.assertEqual(features["agent_distance_m"], 42.0)
        self.assertAlmostEqual(features["delay_ratio"], 0.5)  # 60 / 120 ms


class CounterfactualUtilityTests(unittest.TestCase):
    """Utility phải đo đúng mức sai số giảm được."""

    def test_correcting_message_has_positive_utility(self):
        """Xe đang lệch, tin chỉ đúng chỗ -> phải có giá trị dương."""
        tracker = _tracker_with_track_at(0.0, 0.0)
        truth = np.array([5.0, 0.0])
        utility = counterfactual_utility(
            tracker.tracks[0], {"x": 5.0, "y": 0.0, "sigma_pos": 0.5}, truth, tracker
        )
        self.assertGreater(utility, 0.0)

    def test_misleading_message_has_negative_utility(self):
        """Xe đang đúng, tin kéo đi chỗ khác -> phải bị chấm điểm âm."""
        tracker = _tracker_with_track_at(0.0, 0.0)
        truth = np.array([0.0, 0.0])
        utility = counterfactual_utility(
            tracker.tracks[0], {"x": 8.0, "y": 0.0, "sigma_pos": 0.5}, truth, tracker
        )
        self.assertLess(utility, 0.0)

    def test_new_object_utility_uses_miss_penalty(self):
        """Vật thể xe chưa từng thấy: tin chính xác gần như thu về trọn vẹn phạt."""
        tracker = KalmanTracker(dt=0.1)
        truth = np.array([30.0, 10.0])
        utility = counterfactual_utility(
            None, {"x": 30.0, "y": 10.0, "sigma_pos": 0.5}, truth, tracker
        )
        self.assertAlmostEqual(utility, MISS_PENALTY_M, places=6)

    def test_utility_does_not_mutate_the_real_track(self):
        """Phép thử phản thực phải chạy trên bản sao, không đụng track thật."""
        tracker = _tracker_with_track_at(0.0, 0.0)
        track = tracker.tracks[0]
        state_before = track.state.copy()
        covariance_before = track.covariance.copy()

        counterfactual_utility(
            track, {"x": 9.0, "y": 4.0, "sigma_pos": 0.5}, np.array([9.0, 4.0]), tracker
        )

        np.testing.assert_allclose(track.state, state_before)
        np.testing.assert_allclose(track.covariance, covariance_before)

    def test_beneficial_label_uses_threshold(self):
        self.assertTrue(is_beneficial(0.5))
        self.assertFalse(is_beneficial(0.01))
        self.assertFalse(is_beneficial(-1.0))


if __name__ == "__main__":
    unittest.main()
