from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


GT_COLUMNS = [
    "split",
    "sequence_id",
    "frame_id",
    "timestamp",
    "object_id",
    "class_name",
    "x",
    "y",
    "z",
    "length",
    "width",
    "height",
    "yaw",
    "vx",
    "vy",
]

OBS_COLUMNS = [
    "split",
    "sequence_id",
    "frame_id",
    "timestamp",
    "agent_id",
    "source_object_id",
    "sender_track_id",
    "class_name",
    "x",
    "y",
    "z",
    "length",
    "width",
    "height",
    "yaw",
    "vx",
    "vy",
    "sigma_pos",
    "sigma_vel",
    "confidence",
    "agent_distance_m",
    "snr_db",
    "p_loss",
    "delay_ms",
    "delivery_u",
]


POLICY_FEATURE_COLUMNS = [
    "receiver_cov_trace",
    "receiver_pos_std",
    "receiver_vel_std",
    "track_age",
    "time_since_external",
    "innovation_norm",
    "nis",
    "candidate_sigma_pos",
    "candidate_sigma_vel",
    "candidate_confidence",
    "snr_db",
    "p_loss",
    "delay_ratio",
    "message_bits_ratio",
    "receiver_speed",
    "sender_receiver_distance",
]


FORBIDDEN_POLICY_COLUMNS = {
    "object_id",
    "source_object_id",
    "ground_truth_id",
    "oracle_gain",
    "utility_target",
    "beneficial",
}


def validate_tables(
    observations: pd.DataFrame, ground_truth: pd.DataFrame
) -> None:
    missing_obs = sorted(set(OBS_COLUMNS) - set(observations.columns))
    missing_gt = sorted(set(GT_COLUMNS) - set(ground_truth.columns))
    if missing_obs or missing_gt:
        raise ValueError(
            f"Missing canonical columns: observations={missing_obs}; "
            f"ground_truth={missing_gt}"
        )
    numeric_obs = [
        "x",
        "y",
        "vx",
        "vy",
        "sigma_pos",
        "sigma_vel",
        "confidence",
        "p_loss",
        "delay_ms",
        "delivery_u",
    ]
    numeric_gt = ["x", "y", "vx", "vy"]
    if not np.isfinite(observations[numeric_obs].to_numpy()).all():
        raise ValueError("Observations contain non-finite numeric values.")
    if not np.isfinite(ground_truth[numeric_gt].to_numpy()).all():
        raise ValueError("Ground truth contains non-finite numeric values.")
    if not observations["p_loss"].between(0.0, 1.0).all():
        raise ValueError("p_loss must lie in [0,1].")
    if not observations["delivery_u"].between(0.0, 1.0).all():
        raise ValueError("delivery_u must lie in [0,1].")


def assert_no_policy_leakage(feature_columns: list[str]) -> None:
    leaked = sorted(set(feature_columns) & FORBIDDEN_POLICY_COLUMNS)
    if leaked:
        raise ValueError(f"Ground-truth leakage in policy features: {leaked}")


@dataclass(frozen=True)
class BoxState:
    x: float
    y: float
    z: float
    length: float
    width: float
    height: float
    yaw: float
    vx: float
    vy: float
    class_name: str
