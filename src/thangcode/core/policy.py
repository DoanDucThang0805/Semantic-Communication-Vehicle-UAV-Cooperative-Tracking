"""Các chính sách quyết định UAV có nên gửi một tin hay không, và mô hình
kênh truyền quyết định tin đó có tới nơi hay không.

Đây là nơi đề tài trả lời câu hỏi thực dụng: **gửi cái gì, bỏ cái gì**. Mọi
chính sách đều nhận cùng một đầu vào (đặc trưng của tin, từ
``thangcode.core.utility``) và trả về một quyết định nhị phân, nhờ vậy so sánh
được công bằng với nhau.

Các chính sách hiện có:

* :class:`NoCooperationPolicy` -- không bao giờ gửi. Mốc dưới: xe tự xoay xở.
* :class:`SendAllPolicy`       -- gửi tất cả. Mốc trên về chất lượng, nhưng
  tốn băng thông nhất.
* :class:`PeriodicPolicy`      -- gửi mỗi k frame. Tiết kiệm nhưng mù quáng.
* :class:`RandomPolicy`        -- gửi ngẫu nhiên theo tỷ lệ cho trước.
* :class:`UncertaintyPolicy`   -- gửi khi xe đang mơ hồ về vật thể.
* :class:`InnovationPolicy`    -- gửi khi tin lệch nhiều so với dự đoán của xe.
* :class:`LearnedPolicy`       -- gửi khi mô hình dự đoán tin đủ giá trị. Đây
  là phương pháp mà đề tài đề xuất.

Hai chính sách áp chót là baseline "thông minh một nửa": mỗi cái chỉ nhìn một
nửa bức tranh. ``Uncertainty`` chỉ nhìn phía nhận (xe mơ hồ tới đâu),
``Innovation`` chỉ nhìn độ lệch. Chính sách học được nhìn cả hai cùng lúc với
điều kiện kênh, nên nếu nó không thắng được hai baseline này thì giả thuyết
của đề tài chưa được chứng minh.

Về tính tái lập: mọi yếu tố ngẫu nhiên (chọn ngẫu nhiên, mất gói) đều sinh từ
hàm băm của khoá frame chứ không phải bộ sinh ngẫu nhiên có trạng thái. Nhờ
vậy **cùng một tin sẽ gặp cùng một điều kiện kênh ở mọi chính sách**, nên
chênh lệch giữa các chính sách là do quyết định của chúng chứ không phải do
may rủi khác nhau -- đúng yêu cầu so sánh ghép cặp của bản thảo.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from .utility import DEADLINE_MS, FEATURE_COLUMNS


@dataclass(frozen=True)
class SendContext:
    """Định danh một tin ứng viên, đủ để tái lập mọi yếu tố ngẫu nhiên."""

    sequence: str
    frame_index: int
    candidate_index: int


def deterministic_uniform(context: SendContext, seed: int, purpose: str) -> float:
    """Sinh một số trong [0, 1) tái lập được từ khoá frame.

    Dùng hàm băm thay vì bộ sinh ngẫu nhiên có trạng thái, để giá trị chỉ phụ
    thuộc *tin nào* chứ không phụ thuộc thứ tự gọi. Nhờ đó chạy lại luôn ra
    cùng kết quả, và các chính sách khác nhau cùng gặp một điều kiện kênh.

    Args:
        context: Tin đang xét.
        seed: Hạt giống của thí nghiệm.
        purpose: Tách các mục đích khác nhau (``"channel"`` cho mất gói,
            ``"random_policy"`` cho việc chọn ngẫu nhiên) để chúng độc lập.
    """
    key = f"{seed}|{purpose}|{context.sequence}|{context.frame_index}|{context.candidate_index}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def is_delivered(
    context: SendContext,
    p_loss: float,
    delay_ms: float,
    seed: int,
    deadline_ms: float = DEADLINE_MS,
) -> bool:
    """Tin đã gửi có tới nơi kịp hạn không.

    Hai cách hỏng: mất gói (theo xác suất ``p_loss``) hoặc tới muộn hơn hạn
    chót ``deadline_ms``. Giá trị ngẫu nhiên lấy từ
    :func:`deterministic_uniform` nên giống nhau giữa các chính sách.
    """
    if delay_ms > deadline_ms:
        return False
    return deterministic_uniform(context, seed, "channel") >= p_loss


class Policy(Protocol):
    """Giao diện chung: nhìn đặc trưng của tin, quyết định có gửi hay không."""

    name: str

    def should_send(self, features: dict, context: SendContext) -> bool:
        """``True`` nếu UAV nên gửi tin này."""
        ...


@dataclass
class NoCooperationPolicy:
    """Không gửi gì. Mốc dưới: xe hoàn toàn tự xoay xở."""

    name: str = "no_coop"

    def should_send(self, features: dict, context: SendContext) -> bool:
        return False


@dataclass
class SendAllPolicy:
    """Gửi mọi tin. Mốc trên về chất lượng, tốn băng thông nhất."""

    name: str = "all"

    def should_send(self, features: dict, context: SendContext) -> bool:
        return True


@dataclass
class PeriodicPolicy:
    """Gửi toàn bộ tin mỗi ``period`` frame, các frame còn lại im lặng."""

    period: int = 3
    name: str = "periodic_3"

    def should_send(self, features: dict, context: SendContext) -> bool:
        return context.frame_index % self.period == 0


@dataclass
class RandomPolicy:
    """Gửi ngẫu nhiên với tỷ lệ ``rate``, tái lập được nhờ hàm băm.

    Baseline quan trọng: nếu chính sách học được không hơn việc chọn bừa ở
    cùng mức băng thông thì nó chưa học được gì thật sự.
    """

    rate: float = 0.3
    seed: int = 20260728
    name: str = "random_30"

    def should_send(self, features: dict, context: SendContext) -> bool:
        return deterministic_uniform(context, self.seed, "random_policy") < self.rate


@dataclass
class UncertaintyPolicy:
    """Gửi khi xe đang mơ hồ về vật thể (chỉ nhìn phía nhận)."""

    threshold_m: float = 2.0
    name: str = "uncertainty"

    def should_send(self, features: dict, context: SendContext) -> bool:
        return features["receiver_pos_std"] >= self.threshold_m


@dataclass
class InnovationPolicy:
    """Gửi khi tin lệch nhiều so với dự đoán của xe (chỉ nhìn độ lệch)."""

    threshold_m: float = 2.0
    name: str = "innovation"

    def should_send(self, features: dict, context: SendContext) -> bool:
        return features["innovation_norm"] >= self.threshold_m


@dataclass
class LearnedPolicy:
    """Gửi khi mô hình dự đoán tin đủ giá trị -- phương pháp đề tài đề xuất.

    Attributes:
        model: Bộ hồi quy đã huấn luyện, dự đoán utility từ đặc trưng.
        threshold: Ngưỡng utility dự đoán để quyết định gửi. Chọn trên tập
            validation, **không** được chọn trên tập test.
        feature_columns: Thứ tự cột phải khớp lúc huấn luyện.
    """

    model: object
    threshold: float
    feature_columns: list[str] = None  # type: ignore[assignment]
    name: str = "learned"

    def __post_init__(self) -> None:
        if self.feature_columns is None:
            self.feature_columns = list(FEATURE_COLUMNS)

    def predict_utility(self, features: dict) -> float:
        """Utility dự đoán cho một tin, tính bằng mét.

        Truyền DataFrame có tên cột (không phải mảng trần) để scikit-learn
        kiểm tra được thứ tự cột khớp với lúc huấn luyện -- nếu lệch thứ tự,
        mô hình vẫn chạy nhưng cho kết quả sai một cách âm thầm.
        """
        frame = pd.DataFrame(
            [[features[column] for column in self.feature_columns]],
            columns=self.feature_columns,
        )
        return float(self.model.predict(frame)[0])

    def should_send(self, features: dict, context: SendContext) -> bool:
        return self.predict_utility(features) >= self.threshold


def rule_based_policies(seed: int = 20260728) -> list[Policy]:
    """Bộ baseline không cần huấn luyện, dùng chung cho mọi thí nghiệm."""
    return [
        NoCooperationPolicy(),
        SendAllPolicy(),
        PeriodicPolicy(period=3),
        RandomPolicy(rate=0.3, seed=seed),
        UncertaintyPolicy(threshold_m=2.0),
        InnovationPolicy(threshold_m=2.0),
    ]
