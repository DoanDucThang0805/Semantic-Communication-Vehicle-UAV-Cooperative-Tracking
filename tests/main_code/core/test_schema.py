"""test_schema.py — Kiểm tra schema.py (WI-0.2).

Thuộc: Nhóm 0, WI-0.2 (work_breakdown.md).

Vai trò:
    Xác nhận hợp đồng cột feature (thứ tự, số lượng, ràng buộc G0) và các
    dataclass PolicyFeatures/CandidateRow hoạt động đúng như tài liệu mô tả.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.schema import (
    FEATURE_COLUMNS,
    UTILITY_TRAINING_SPLITS,
    CandidateRow,
    PolicyFeatures,
    validate_feature_columns,
    validate_split_for_utility_training,
)


def _sample_features() -> PolicyFeatures:
    """Tạo 1 PolicyFeatures mẫu với 16 giá trị tăng dần 1..16 để dễ kiểm tra thứ tự."""
    return PolicyFeatures(
        receiver_cov_trace=1.0,
        position_std=2.0,
        velocity_std=3.0,
        track_age=4.0,
        time_since_external_update=5.0,
        receiver_speed=6.0,
        innovation_norm=7.0,
        nis=8.0,
        candidate_sigma_pos=9.0,
        candidate_sigma_vel=10.0,
        candidate_confidence=11.0,
        sender_receiver_distance=12.0,
        snr_db=13.0,
        p_loss=14.0,
        delay_ratio=15.0,
        message_bits_ratio=16.0,
    )


def test_feature_columns_co_dung_16_cot_va_khong_trung() -> None:
    """FEATURE_COLUMNS phải có đúng 16 phần tử, không trùng tên."""
    assert len(FEATURE_COLUMNS) == 16
    assert len(set(FEATURE_COLUMNS)) == 16


def test_to_array_dung_thu_tu_feature_columns() -> None:
    """to_array() phải trả về mảng theo đúng thứ tự FEATURE_COLUMNS (1..16)."""
    array = _sample_features().to_array()
    assert array.shape == (16,)
    assert array.dtype == np.float64
    np.testing.assert_array_equal(array, np.arange(1, 17, dtype=np.float64))


def test_column_names_khop_feature_columns() -> None:
    """PolicyFeatures.column_names() phải trùng khớp FEATURE_COLUMNS."""
    assert PolicyFeatures.column_names() == FEATURE_COLUMNS


def test_validate_feature_columns_chap_nhan_dung_hop_dong() -> None:
    """validate_feature_columns không raise khi truyền đúng FEATURE_COLUMNS."""
    validate_feature_columns(FEATURE_COLUMNS)


def test_validate_feature_columns_phat_hien_leakage() -> None:
    """validate_feature_columns phải raise khi có cột GT lẫn vào feature (ràng buộc G0)."""
    leaked_columns = FEATURE_COLUMNS + ("ground_truth_x",)
    with pytest.raises(ValueError, match="G0"):
        validate_feature_columns(leaked_columns)


def test_validate_feature_columns_phat_hien_sai_thu_tu() -> None:
    """validate_feature_columns phải raise khi thứ tự cột bị đảo."""
    shuffled_columns = tuple(reversed(FEATURE_COLUMNS))
    with pytest.raises(ValueError):
        validate_feature_columns(shuffled_columns)


def test_validate_split_cho_phep_utility_train_va_calibration() -> None:
    """utility_train và utility_calibration phải được chấp nhận cho fit RF."""
    for split in UTILITY_TRAINING_SPLITS:
        validate_split_for_utility_training(split)


def test_validate_split_chan_val_eval_va_test() -> None:
    """val_eval/test phải bị chặn khi dùng để fit/hiệu chỉnh RF (mục 2.3)."""
    with pytest.raises(ValueError):
        validate_split_for_utility_training("val_eval")
    with pytest.raises(ValueError):
        validate_split_for_utility_training("test")


def test_candidate_row_cho_phep_nhan_none_khi_suy_luan_online() -> None:
    """CandidateRow phải cho phép các field nhãn là None (trường hợp val_eval/test)."""
    row = CandidateRow(
        sequence_id="seq_001",
        frame_id=10,
        candidate_id="cand_003",
        split="val_eval",
        features=_sample_features(),
    )
    assert row.loss_before is None
    assert row.utility is None


def test_candidate_row_phan_biet_utility_bang_0_voi_khong_tinh() -> None:
    """utility = 0.0 (trường hợp (c) mục 6.1 feature_plan.md) phải khác None."""
    row_zero_utility = CandidateRow(
        sequence_id="seq_001",
        frame_id=10,
        candidate_id="cand_003",
        split="utility_train",
        features=_sample_features(),
        loss_before=0.0,
        loss_after=0.0,
        utility=0.0,
        beneficial=False,
    )
    assert row_zero_utility.utility == 0.0
    assert row_zero_utility.utility is not None
