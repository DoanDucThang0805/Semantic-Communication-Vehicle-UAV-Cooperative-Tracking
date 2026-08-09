"""Kiểm tra ``thangcode.core.policy``.

Trọng tâm là tính **tái lập** và **so sánh công bằng**: mọi chính sách phải
gặp cùng điều kiện kênh cho cùng một tin, nếu không thì chênh lệch đo được có
thể chỉ là may rủi khác nhau chứ không phải do chính sách.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thangcode.core.policy import (  # noqa: E402
    InnovationPolicy,
    LearnedPolicy,
    NoCooperationPolicy,
    PeriodicPolicy,
    RandomPolicy,
    SendAllPolicy,
    SendContext,
    UncertaintyPolicy,
    deterministic_uniform,
    is_delivered,
    rule_based_policies,
)
from thangcode.core.utility import FEATURE_COLUMNS  # noqa: E402


def _features(**overrides) -> dict:
    """Bộ đặc trưng hợp lệ với giá trị trung tính, cho phép ghi đè từng trường."""
    base = {column: 0.0 for column in FEATURE_COLUMNS}
    base.update(overrides)
    return base


class DeterminismTests(unittest.TestCase):
    """Yếu tố ngẫu nhiên phải tái lập được và độc lập theo mục đích."""

    def test_same_context_gives_same_value(self):
        context = SendContext("seq-a", 12, 3)
        first = deterministic_uniform(context, seed=1, purpose="channel")
        second = deterministic_uniform(context, seed=1, purpose="channel")
        self.assertEqual(first, second)
        self.assertGreaterEqual(first, 0.0)
        self.assertLess(first, 1.0)

    def test_different_context_gives_different_value(self):
        a = deterministic_uniform(SendContext("seq-a", 12, 3), 1, "channel")
        b = deterministic_uniform(SendContext("seq-a", 12, 4), 1, "channel")
        self.assertNotEqual(a, b)

    def test_purposes_are_independent(self):
        """Mất gói và chọn ngẫu nhiên không được tương quan với nhau."""
        context = SendContext("seq-a", 12, 3)
        channel = deterministic_uniform(context, 1, "channel")
        policy = deterministic_uniform(context, 1, "random_policy")
        self.assertNotEqual(channel, policy)

    def test_channel_realisation_is_shared_across_policies(self):
        """Đây là điều kiện để so sánh ghép cặp công bằng.

        Cùng một tin thì kết quả giao gói phải giống nhau bất kể chính sách
        nào đã quyết định gửi nó.
        """
        context = SendContext("seq-a", 7, 2)
        outcomes = {
            is_delivered(context, p_loss=0.5, delay_ms=20.0, seed=42)
            for _ in range(5)
        }
        self.assertEqual(len(outcomes), 1)


class ChannelTests(unittest.TestCase):
    """Mô hình kênh: mất gói và trễ quá hạn."""

    def test_no_loss_always_delivers(self):
        context = SendContext("seq", 0, 0)
        self.assertTrue(is_delivered(context, p_loss=0.0, delay_ms=20.0, seed=1))

    def test_total_loss_never_delivers(self):
        context = SendContext("seq", 0, 0)
        self.assertFalse(is_delivered(context, p_loss=1.0, delay_ms=20.0, seed=1))

    def test_late_packet_is_dropped_even_without_loss(self):
        context = SendContext("seq", 0, 0)
        self.assertFalse(
            is_delivered(context, p_loss=0.0, delay_ms=500.0, seed=1, deadline_ms=120.0)
        )

    def test_loss_rate_matches_configured_probability(self):
        """Trên nhiều tin, tỷ lệ mất gói phải xấp xỉ ``p_loss``."""
        delivered = sum(
            is_delivered(SendContext("seq", index, 0), p_loss=0.3, delay_ms=20.0, seed=7)
            for index in range(4000)
        )
        self.assertAlmostEqual(delivered / 4000, 0.7, delta=0.03)


class RuleBasedPolicyTests(unittest.TestCase):
    """Mỗi baseline phải làm đúng điều tên nó nói."""

    def test_extreme_policies(self):
        context = SendContext("seq", 0, 0)
        self.assertFalse(NoCooperationPolicy().should_send(_features(), context))
        self.assertTrue(SendAllPolicy().should_send(_features(), context))

    def test_periodic_sends_only_on_multiples(self):
        policy = PeriodicPolicy(period=3)
        sent = [
            policy.should_send(_features(), SendContext("seq", frame, 0))
            for frame in range(6)
        ]
        self.assertEqual(sent, [True, False, False, True, False, False])

    def test_random_policy_hits_target_rate(self):
        policy = RandomPolicy(rate=0.3, seed=11)
        sent = sum(
            policy.should_send(_features(), SendContext("seq", index, 0))
            for index in range(4000)
        )
        self.assertAlmostEqual(sent / 4000, 0.3, delta=0.03)

    def test_uncertainty_policy_reacts_to_receiver_state_only(self):
        policy = UncertaintyPolicy(threshold_m=2.0)
        context = SendContext("seq", 0, 0)
        self.assertTrue(policy.should_send(_features(receiver_pos_std=3.0), context))
        self.assertFalse(policy.should_send(_features(receiver_pos_std=0.5), context))
        # Độ lệch lớn nhưng xe đang chắc chắn -> chính sách này vẫn im lặng.
        self.assertFalse(
            policy.should_send(
                _features(receiver_pos_std=0.5, innovation_norm=50.0), context
            )
        )

    def test_innovation_policy_reacts_to_disagreement_only(self):
        policy = InnovationPolicy(threshold_m=2.0)
        context = SendContext("seq", 0, 0)
        self.assertTrue(policy.should_send(_features(innovation_norm=5.0), context))
        self.assertFalse(policy.should_send(_features(innovation_norm=0.1), context))
        # Xe rất mơ hồ nhưng tin trùng khớp dự đoán -> chính sách này bỏ qua.
        self.assertFalse(
            policy.should_send(
                _features(innovation_norm=0.1, receiver_pos_std=9.0), context
            )
        )

    def test_rule_based_set_is_complete_and_named(self):
        names = [policy.name for policy in rule_based_policies()]
        self.assertEqual(
            names,
            ["no_coop", "all", "periodic_3", "random_30", "uncertainty", "innovation"],
        )


class LearnedPolicyTests(unittest.TestCase):
    """Chính sách học được phải tôn trọng ngưỡng và thứ tự cột."""

    class _StubModel:
        """Mô hình giả: trả về đúng giá trị cột đầu tiên."""

        def predict(self, frame):
            return np.asarray(frame)[:, 0]

    def test_threshold_decides_send(self):
        policy = LearnedPolicy(
            model=self._StubModel(),
            threshold=1.0,
            feature_columns=["receiver_cov_trace"],
        )
        context = SendContext("seq", 0, 0)
        self.assertTrue(policy.should_send(_features(receiver_cov_trace=2.0), context))
        self.assertFalse(policy.should_send(_features(receiver_cov_trace=0.5), context))

    def test_defaults_to_canonical_feature_order(self):
        policy = LearnedPolicy(model=self._StubModel(), threshold=0.0)
        self.assertEqual(policy.feature_columns, list(FEATURE_COLUMNS))

    def test_uses_declared_column_order_not_dict_order(self):
        """Đặc trưng là dict nên thứ tự khoá không đáng tin; phải theo khai báo."""
        policy = LearnedPolicy(
            model=self._StubModel(),
            threshold=0.0,
            feature_columns=["innovation_norm", "receiver_cov_trace"],
        )
        # Dict đưa vào theo thứ tự ngược lại với feature_columns.
        features = {"receiver_cov_trace": 99.0, "innovation_norm": 7.0}
        self.assertAlmostEqual(policy.predict_utility(features), 7.0)


if __name__ == "__main__":
    unittest.main()
