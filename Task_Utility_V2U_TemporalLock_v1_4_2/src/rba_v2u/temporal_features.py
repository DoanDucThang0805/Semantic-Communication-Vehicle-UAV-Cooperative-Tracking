"""One feature path for offline labels and online temporal decisions.

Only current decoded sender measurements and receiver state are accepted.
Box agreement is between two estimates, never between an estimate and GT.
"""
from __future__ import annotations

import numpy as np

from .tracker import frame_context_features
from .tracking_evaluation import oriented_box_iou_3d


BOX_FEATURE_COLUMNS = [
    "receiver_confidence", "confidence_difference", "receiver_box_iou",
    "box_z_difference", "box_length_log_ratio", "box_width_log_ratio",
    "box_height_log_ratio", "box_yaw_agreement", "innovation_longitudinal",
    "innovation_lateral", "position_variance_ratio",
]


def temporal_features(tracker, row: dict, helpers: list[dict], packet_bits: int) -> dict:
    features = tracker.feature_for(row, packet_bits / 1200.0)
    features.update(frame_context_features(row, helpers))
    extra = dict.fromkeys(BOX_FEATURE_COLUMNS, 0.0)
    track, _ = tracker.nearest_track(row)
    if track is not None:
        box = {name: float(getattr(track, name))
               for name in ("z", "length", "width", "height", "yaw")}
        box.update(x=float(track.x[0]), y=float(track.x[1]))
        delta = np.array([row["x"], row["y"]], dtype=float) - track.x[:2]
        c, s = np.cos(track.yaw), np.sin(track.yaw)
        extra.update(
            receiver_confidence=float(track.confidence),
            confidence_difference=float(row["confidence"]) - track.confidence,
            receiver_box_iou=oriented_box_iou_3d(row, box),
            box_z_difference=float(row["z"]) - track.z,
            box_yaw_agreement=float(np.cos(float(row["yaw"]) - track.yaw)),
            innovation_longitudinal=float(c * delta[0] + s * delta[1]),
            innovation_lateral=float(-s * delta[0] + c * delta[1]),
            position_variance_ratio=float(np.trace(track.P[:2, :2]) / 2)
            / max(float(row["sigma_pos"]) ** 2, 1e-12),
        )
        for name in ("length", "width", "height"):
            extra[f"box_{name}_log_ratio"] = float(np.log(
                max(float(row[name]), 1e-6) / max(float(getattr(track, name)), 1e-6)
            ))
    features.update(extra)
    return features
