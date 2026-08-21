from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .tracking_evaluation import oriented_box_iou_3d


TASK_UTILITY_FEATURE_COLUMNS = [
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
    "message_bits_ratio",
    "receiver_speed",
    "sender_receiver_distance",
]


@dataclass(frozen=True)
class TaskUtilityWeights:
    fn: float = 1.0
    fp: float = 1.0
    ids: float = 0.5
    localization: float = 1.0


@dataclass
class TokenBucket:
    rate_bps: float
    frame_dt: float
    capacity_bits: float
    packet_bits: int = 208
    initial_fraction: float = 0.0

    def __post_init__(self) -> None:
        self.rate_bps = float(self.rate_bps)
        self.frame_dt = float(self.frame_dt)
        self.capacity_bits = float(self.capacity_bits)
        self.packet_bits = int(self.packet_bits)
        self.initial_fraction = float(self.initial_fraction)
        if self.rate_bps < 0.0:
            raise ValueError("rate_bps must be non-negative")
        if self.frame_dt <= 0.0:
            raise ValueError("frame_dt must be positive")
        if self.capacity_bits < self.packet_bits:
            raise ValueError("token-bucket capacity must hold at least one packet")
        if not 0.0 <= self.initial_fraction <= 1.0:
            raise ValueError("initial_fraction must lie in [0,1]")
        self.tokens = self.capacity_bits * self.initial_fraction

    def replenish(self) -> None:
        self.tokens = min(
            self.capacity_bits,
            self.tokens + self.rate_bps * self.frame_dt,
        )

    def available_packets(self) -> int:
        return int(np.floor((self.tokens + 1e-12) / self.packet_bits))

    def consume(self, packets: int) -> None:
        bits = int(packets) * self.packet_bits
        if bits > self.tokens + 1e-8:
            raise ValueError("token bucket underflow")
        self.tokens = max(0.0, self.tokens - bits)


def stable_score(*parts: object, seed: int) -> float:
    digest = hashlib.sha256("|".join(map(str, (seed,) + parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _inside_range(table: pd.DataFrame, bounds) -> pd.Series:
    if bounds is None or table.empty:
        return pd.Series(True, index=table.index)
    x_min, y_min, x_max, y_max = map(float, bounds)
    return table["x"].between(x_min, x_max) & table["y"].between(y_min, y_max)


def filter_tracking_population(
    tracks: list[dict] | pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred = pd.DataFrame(tracks).copy()
    gt = ground_truth.copy()
    tracking_cfg = cfg.get("tracking_evaluation", {})
    pred_classes = tuple(str(v).lower() for v in tracking_cfg.get("prediction_classes", []))
    gt_classes = tuple(str(v).lower() for v in tracking_cfg.get("gt_classes", []))
    bounds = tracking_cfg.get(
        "evaluation_range_xy", cfg.get("dataset", {}).get("evaluation_range_xy")
    )
    if not pred.empty:
        pred["class_name"] = pred["class_name"].astype(str).str.lower()
        if pred_classes:
            pred = pred[pred["class_name"].isin(pred_classes)]
        pred = pred[_inside_range(pred, bounds)].copy()
    if not gt.empty:
        gt["class_name"] = gt["class_name"].astype(str).str.lower()
        if gt_classes:
            gt = gt[gt["class_name"].isin(gt_classes)]
        gt = gt[_inside_range(gt, bounds)].copy()
    return pred.reset_index(drop=True), gt.reset_index(drop=True)


def frame_tracking_components(
    tracks: list[dict] | pd.DataFrame,
    ground_truth: pd.DataFrame,
    previous_gt_to_track: dict[str, int] | None,
    cfg: dict,
) -> tuple[dict, dict[str, int]]:
    """Frame-level loss components using the paper's tracking surrogate.

    Identity inconsistency follows the same semantic direction as standard IDS:
    a ground-truth trajectory that was matched in the previous frame is counted
    when it is now matched to a different predicted track ID.  The mapping is
    used only for offline supervision/evaluation.
    """
    pred, gt = filter_tracking_population(tracks, ground_truth, cfg)
    previous_gt_to_track = dict(previous_gt_to_track or {})
    n_gt = int(len(gt))
    if gt.empty:
        return {
            "n_gt": 0,
            "fn": 0,
            "fp": int(len(pred)),
            "ids": 0,
            "localization": 0.0,
        }, {}
    if pred.empty:
        return {
            "n_gt": n_gt,
            "fn": n_gt,
            "fp": 0,
            "ids": 0,
            "localization": 0.0,
        }, {}

    ious = np.zeros((len(gt), len(pred)), dtype=float)
    for gi, (_, gt_row) in enumerate(gt.iterrows()):
        for pi, (_, pred_row) in enumerate(pred.iterrows()):
            ious[gi, pi] = oriented_box_iou_3d(gt_row, pred_row)
    min_iou = float(cfg.get("tracking_evaluation", {}).get("min_iou", 0.25))
    invalid = 1e9
    costs = np.where(ious >= min_iou, 1.0 - ious, invalid)
    gi, pi = linear_sum_assignment(costs)
    matches = [
        (int(g), int(p), float(ious[g, p]))
        for g, p in zip(gi, pi)
        if costs[g, p] < invalid
    ]

    mapping: dict[str, int] = {}
    ids = 0
    localization = 0.0
    for g, p, iou in matches:
        gt_id = str(gt.iloc[g]["object_id"])
        track_id = int(pred.iloc[p]["track_id"])
        mapping[gt_id] = track_id
        if gt_id in previous_gt_to_track and previous_gt_to_track[gt_id] != track_id:
            ids += 1
        localization += 1.0 - float(iou)
    return {
        "n_gt": n_gt,
        "fn": n_gt - len(matches),
        "fp": int(len(pred) - len(matches)),
        "ids": int(ids),
        "localization": float(localization),
    }, mapping


def task_loss(components: dict, weights: TaskUtilityWeights) -> float:
    denominator = max(1, int(components.get("n_gt", 0)))
    numerator = (
        weights.fn * float(components["fn"])
        + weights.fp * float(components["fp"])
        + weights.ids * float(components["ids"])
        + weights.localization * float(components["localization"])
    )
    return float(numerator / denominator)


def utility_from_gain_components(
    table: pd.DataFrame,
    weights: TaskUtilityWeights,
) -> np.ndarray:
    denom = np.maximum(1.0, table["n_gt"].to_numpy(dtype=float))
    utility = (
        weights.fn * table["gain_fn"].to_numpy(dtype=float)
        + weights.fp * table["gain_fp"].to_numpy(dtype=float)
        + weights.ids * table["gain_ids"].to_numpy(dtype=float)
        + weights.localization * table["gain_localization"].to_numpy(dtype=float)
    ) / denom
    return utility


def gaussian_kld_ecd(tracker, row: dict, eps: float = 1e-6) -> tuple[float, float]:
    """KLD/ECD-style value proxies in the common receiver frame.

    The sender covariance uses the same confidence-derived sigma_pos/sigma_vel
    already present in the canonical observation table.  For an unmatched
    candidate, both normalized scores are set to 1 because the receiver has no
    associated posterior for the object.
    """
    track, _ = tracker.nearest_track(row)
    if track is None:
        return 1.0, 1.0
    mu_s = np.array([row["x"], row["y"], row["vx"], row["vy"]], dtype=float)
    mu_r = np.asarray(track.x, dtype=float)
    sigma_s = np.diag(
        [
            max(float(row["sigma_pos"]) ** 2, eps),
            max(float(row["sigma_pos"]) ** 2, eps),
            max(float(row["sigma_vel"]) ** 2, eps),
            max(float(row["sigma_vel"]) ** 2, eps),
        ]
    )
    sigma_r = np.asarray(track.P, dtype=float) + eps * np.eye(4)
    inv_r = np.linalg.pinv(sigma_r)
    sign_r, logdet_r = np.linalg.slogdet(sigma_r)
    sign_s, logdet_s = np.linalg.slogdet(sigma_s)
    if sign_r <= 0 or sign_s <= 0:
        return 1.0, 1.0
    cov_term = 0.5 * (
        float(np.trace(inv_r @ sigma_s)) - 4.0 + float(logdet_r - logdet_s)
    )
    mean_delta = mu_r - mu_s
    mean_term = 0.5 * float(mean_delta.T @ inv_r @ mean_delta)
    ecd_raw = max(0.0, cov_term)
    kld_raw = max(0.0, cov_term + mean_term)
    return kld_raw / (1.0 + kld_raw), ecd_raw / (1.0 + ecd_raw)
