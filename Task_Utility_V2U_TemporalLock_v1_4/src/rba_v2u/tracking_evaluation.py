from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class TrackingEvalConfig:
    """V2U4Real/AB3DMOT-compatible vehicle tracking protocol."""

    gt_classes: tuple[str, ...] = ("car", "truck")
    prediction_classes: tuple[str, ...] = ("vehicle", "car", "truck")
    min_iou: float = 0.25
    recall_sample_points: int = 41
    evaluation_range_xy: tuple[float, float, float, float] | None = None


def _rectangle_corners(row: pd.Series) -> np.ndarray:
    length = float(row["length"])
    width = float(row["width"])
    yaw = float(row["yaw"])
    local = np.array(
        [
            [-length / 2.0, -width / 2.0],
            [length / 2.0, -width / 2.0],
            [length / 2.0, width / 2.0],
            [-length / 2.0, width / 2.0],
        ],
        dtype=float,
    )
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    return local @ rotation.T + np.array([float(row["x"]), float(row["y"])])


def _signed_area(polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return 0.0
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def _line_intersection(
    segment_start: np.ndarray,
    segment_end: np.ndarray,
    clip_start: np.ndarray,
    clip_end: np.ndarray,
) -> np.ndarray:
    segment = segment_end - segment_start
    clip = clip_end - clip_start
    denominator = segment[0] * clip[1] - segment[1] * clip[0]
    if abs(float(denominator)) < 1e-12:
        return segment_end.copy()
    delta = clip_start - segment_start
    t = (delta[0] * clip[1] - delta[1] * clip[0]) / denominator
    return segment_start + t * segment


def _clip_convex(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman intersection for counter-clockwise polygons."""
    output = subject.copy()
    for index in range(len(clip)):
        if len(output) == 0:
            break
        clip_start = clip[index - 1]
        clip_end = clip[index]
        input_polygon = output
        clipped: list[np.ndarray] = []

        def inside(point: np.ndarray) -> bool:
            edge = clip_end - clip_start
            relative = point - clip_start
            return float(edge[0] * relative[1] - edge[1] * relative[0]) >= -1e-10

        previous = input_polygon[-1]
        for current in input_polygon:
            current_inside = inside(current)
            previous_inside = inside(previous)
            if current_inside:
                if not previous_inside:
                    clipped.append(
                        _line_intersection(previous, current, clip_start, clip_end)
                    )
                clipped.append(current)
            elif previous_inside:
                clipped.append(
                    _line_intersection(previous, current, clip_start, clip_end)
                )
            previous = current
        output = np.asarray(clipped, dtype=float).reshape(-1, 2)
    return output


def oriented_box_iou_3d(a: pd.Series, b: pd.Series) -> float:
    """3D IoU for upright boxes represented by center, L/W/H and yaw."""
    dimensions = ("length", "width", "height")
    if any(float(a[name]) <= 0.0 or float(b[name]) <= 0.0 for name in dimensions):
        return 0.0
    rect_a = _rectangle_corners(a)
    rect_b = _rectangle_corners(b)
    if _signed_area(rect_a) < 0:
        rect_a = rect_a[::-1]
    if _signed_area(rect_b) < 0:
        rect_b = rect_b[::-1]
    intersection_polygon = _clip_convex(rect_a, rect_b)
    intersection_area = abs(_signed_area(intersection_polygon))
    z_low = max(
        float(a["z"]) - float(a["height"]) / 2.0,
        float(b["z"]) - float(b["height"]) / 2.0,
    )
    z_high = min(
        float(a["z"]) + float(a["height"]) / 2.0,
        float(b["z"]) + float(b["height"]) / 2.0,
    )
    intersection_volume = intersection_area * max(0.0, z_high - z_low)
    volume_a = float(a["length"] * a["width"] * a["height"])
    volume_b = float(b["length"] * b["width"] * b["height"])
    union = volume_a + volume_b - intersection_volume
    if union <= 0.0:
        return 0.0
    return float(np.clip(intersection_volume / union, 0.0, 1.0))


def _inside_range(table: pd.DataFrame, bounds: tuple[float, float, float, float] | None) -> pd.Series:
    if bounds is None:
        return pd.Series(True, index=table.index)
    x_min, y_min, x_max, y_max = map(float, bounds)
    return table["x"].between(x_min, x_max) & table["y"].between(y_min, y_max)


def _prepare_tables(
    tracks: pd.DataFrame, ground_truth: pd.DataFrame, cfg: TrackingEvalConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required_track = {
        "sequence_id", "frame_id", "track_id", "class_name", "x", "y", "z",
        "length", "width", "height", "yaw", "confidence",
    }
    required_gt = {
        "sequence_id", "frame_id", "object_id", "class_name", "x", "y", "z",
        "length", "width", "height", "yaw",
    }
    missing_track = sorted(required_track - set(tracks.columns))
    missing_gt = sorted(required_gt - set(ground_truth.columns))
    if missing_track or missing_gt:
        raise ValueError(
            f"Missing tracking columns: tracks={missing_track}; ground_truth={missing_gt}"
        )
    pred = tracks.copy()
    gt = ground_truth.copy()
    pred["class_name"] = pred["class_name"].astype(str).str.lower()
    gt["class_name"] = gt["class_name"].astype(str).str.lower()
    pred = pred[
        pred["class_name"].isin(cfg.prediction_classes)
        & _inside_range(pred, cfg.evaluation_range_xy)
    ].copy()
    gt = gt[
        gt["class_name"].isin(cfg.gt_classes)
        & _inside_range(gt, cfg.evaluation_range_xy)
    ].copy()
    if pred.duplicated(["sequence_id", "frame_id", "track_id"]).any():
        raise ValueError("Duplicate predicted track ID within a frame.")
    if gt.duplicated(["sequence_id", "frame_id", "object_id"]).any():
        raise ValueError("Duplicate ground-truth object ID within a frame.")
    pred["trajectory_score"] = pred.groupby(
        ["sequence_id", "track_id"], sort=False
    )["confidence"].transform("mean")
    return pred, gt


def _match_frame(
    pred_frame: pd.DataFrame, gt_frame: pd.DataFrame, min_iou: float
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    if pred_frame.empty or gt_frame.empty:
        return [], set(), set()
    ious = np.zeros((len(gt_frame), len(pred_frame)), dtype=float)
    for gt_index, (_, gt_row) in enumerate(gt_frame.iterrows()):
        for pred_index, (_, pred_row) in enumerate(pred_frame.iterrows()):
            ious[gt_index, pred_index] = oriented_box_iou_3d(gt_row, pred_row)
    matches = _match_iou_matrix(ious, min_iou)
    return matches, {item[0] for item in matches}, {item[1] for item in matches}


def _match_iou_matrix(
    ious: np.ndarray, min_iou: float
) -> list[tuple[int, int, float]]:
    """AB3DMOT matching: invalidate sub-threshold edges before Hungarian."""
    if ious.size == 0:
        return []
    invalid_cost = 1e9
    costs = np.where(ious >= min_iou, 1.0 - ious, invalid_cost)
    gt_indices, pred_indices = linear_sum_assignment(costs)
    matches = [
        (int(gt_index), int(pred_index), float(ious[gt_index, pred_index]))
        for gt_index, pred_index in zip(gt_indices, pred_indices)
        if costs[gt_index, pred_index] < invalid_cost
    ]
    return matches


def _build_frame_cache(pred: pd.DataFrame, gt: pd.DataFrame) -> list[dict]:
    """Compute each frame's pairwise 3D IoU once for all score thresholds."""
    frames: list[dict] = []
    sequences = sorted(
        set(gt["sequence_id"].astype(str)) | set(pred["sequence_id"].astype(str))
    )
    for sequence in sequences:
        seq_gt = gt[gt["sequence_id"].astype(str) == sequence]
        seq_pred = pred[pred["sequence_id"].astype(str) == sequence]
        frame_ids = sorted(
            set(seq_gt["frame_id"].astype(int)) | set(seq_pred["frame_id"].astype(int))
        )
        for frame_id in frame_ids:
            gt_frame = seq_gt[seq_gt["frame_id"] == frame_id].reset_index(drop=True)
            pred_frame = seq_pred[seq_pred["frame_id"] == frame_id].reset_index(drop=True)
            ious = np.zeros((len(gt_frame), len(pred_frame)), dtype=float)
            for gt_index, (_, gt_row) in enumerate(gt_frame.iterrows()):
                for pred_index, (_, pred_row) in enumerate(pred_frame.iterrows()):
                    ious[gt_index, pred_index] = oriented_box_iou_3d(gt_row, pred_row)
            frames.append(
                {
                    "sequence": sequence,
                    "frame_id": int(frame_id),
                    "ground_truth": gt_frame,
                    "predictions": pred_frame,
                    "ious": ious,
                }
            )
    return frames


def _evaluate_threshold(
    frame_cache: list[dict],
    n_gt: int,
    threshold: float,
    recall_target: float,
    min_iou: float,
) -> dict:
    assignments: dict[tuple[str, str], list[int]] = {}
    matched_scores: list[float] = []
    tp = fp = fn = 0
    iou_sum = 0.0
    for frame in frame_cache:
        gt_frame = frame["ground_truth"]
        all_predictions = frame["predictions"]
        keep = all_predictions["trajectory_score"].to_numpy(dtype=float) >= threshold
        pred_frame = all_predictions.loc[keep].reset_index(drop=True)
        ious = frame["ious"][:, keep]
        if len(gt_frame) and len(pred_frame):
            matches = _match_iou_matrix(ious, min_iou)
        else:
            matches = []
        matched_gt = {item[0] for item in matches}
        matched_pred = {item[1] for item in matches}
        tp += len(matches)
        fn += len(gt_frame) - len(matched_gt)
        fp += len(pred_frame) - len(matched_pred)
        matched_by_gt = {
            gt_index: (pred_index, iou) for gt_index, pred_index, iou in matches
        }
        for gt_index, gt_row in gt_frame.iterrows():
            key = (frame["sequence"], str(gt_row["object_id"]))
            assignment = -1
            if gt_index in matched_by_gt:
                pred_index, iou = matched_by_gt[gt_index]
                pred_row = pred_frame.iloc[pred_index]
                assignment = int(pred_row["track_id"])
                iou_sum += iou
                matched_scores.append(float(pred_row["trajectory_score"]))
            assignments.setdefault(key, []).append(assignment)

    id_switches = fragments = mostly_tracked = mostly_lost = partially_tracked = 0
    for trajectory in assignments.values():
        matched_flags = [track_id >= 0 for track_id in trajectory]
        ratio = sum(matched_flags) / max(len(trajectory), 1)
        if ratio > 0.8:
            mostly_tracked += 1
        elif ratio < 0.2:
            mostly_lost += 1
        else:
            partially_tracked += 1

        # Reproduce AB3DMOT's trajectory-level IDS/FRAG accounting. In
        # particular, an adjacent ID change is both an ID switch and a
        # fragmentation; a reacquisition after a miss is a fragmentation once
        # it continues into the next frame (or occurs at the trajectory end).
        last_matched_id = trajectory[0] if trajectory else -1
        for index in range(1, len(trajectory)):
            previous = trajectory[index - 1]
            current = trajectory[index]
            if (
                last_matched_id >= 0
                and previous >= 0
                and current >= 0
                and last_matched_id != current
            ):
                id_switches += 1
            if (
                index < len(trajectory) - 1
                and previous != current
                and last_matched_id >= 0
                and current >= 0
                and trajectory[index + 1] >= 0
            ):
                fragments += 1
            if current >= 0:
                last_matched_id = current
        if (
            len(trajectory) > 1
            and trajectory[-2] != trajectory[-1]
            and last_matched_id >= 0
            and trajectory[-1] >= 0
        ):
            fragments += 1

    n_trajectories = len(assignments)
    recall = tp / max(n_gt, 1)
    precision = tp / max(tp + fp, 1)
    mota = 1.0 - (fn + fp + id_switches) / max(n_gt, 1)
    motp = iou_sum / max(tp, 1)
    smota = float(
        np.clip(
            1.0
            - (
                fn + fp + id_switches - (1.0 - recall_target) * n_gt
            )
            / max(recall_target * n_gt, 1e-12),
            0.0,
            1.0,
        )
    )
    return {
        "threshold": float(threshold),
        "recall_target": float(recall_target),
        "recall": float(recall),
        "precision": float(precision),
        "mota": float(mota),
        "motp": float(motp),
        "smota": smota,
        "mt": mostly_tracked / max(n_trajectories, 1),
        "ml": mostly_lost / max(n_trajectories, 1),
        "pt": partially_tracked / max(n_trajectories, 1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "ids": int(id_switches),
        "frag": int(fragments),
        "n_gt": int(n_gt),
        "n_gt_trajectories": int(n_trajectories),
        "matched_track_scores": matched_scores,
    }


def _ab3dmot_thresholds(
    matched_scores: list[float], n_gt: int, sample_points: int
) -> tuple[list[float], list[float]]:
    """Port of AB3DMOT getThresholds (41 points, excluding recall zero)."""
    scores = sorted((float(score) for score in matched_scores), reverse=True)
    current_recall = 0.0
    thresholds: list[float] = []
    recalls: list[float] = []
    for index, score in enumerate(scores):
        left_recall = (index + 1) / max(float(n_gt), 1.0)
        right_recall = (
            (index + 2) / max(float(n_gt), 1.0)
            if index < len(scores) - 1
            else left_recall
        )
        if (
            right_recall - current_recall < current_recall - left_recall
            and index < len(scores) - 1
        ):
            continue
        thresholds.append(score)
        recalls.append(current_recall)
        current_recall += 1.0 / (sample_points - 1.0)
    return thresholds[1:], recalls[1:]


def evaluate_tracking(
    tracks: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: TrackingEvalConfig,
) -> tuple[dict, pd.DataFrame]:
    """Evaluate one policy using the official AB3DMOT metric definitions."""
    if cfg.recall_sample_points < 2:
        raise ValueError("recall_sample_points must be at least 2.")
    pred, gt = _prepare_tables(tracks, ground_truth, cfg)
    if gt.empty:
        raise ValueError("No ground-truth vehicle boxes remain after filtering.")
    frame_cache = _build_frame_cache(pred, gt)
    unfiltered = _evaluate_threshold(
        frame_cache, len(gt), -float("inf"), 1.0, cfg.min_iou
    )
    thresholds, recall_targets = _ab3dmot_thresholds(
        unfiltered["matched_track_scores"], len(gt), cfg.recall_sample_points
    )
    curve_rows = [
        _evaluate_threshold(
            frame_cache, len(gt), threshold, recall, cfg.min_iou
        )
        for threshold, recall in zip(thresholds, recall_targets)
    ]
    if curve_rows:
        best = max(curve_rows, key=lambda row: row["mota"])
    else:
        best = unfiltered
    denominator = float(cfg.recall_sample_points - 1)
    summary = {
        "AMOTA": 100.0 * sum(row["mota"] for row in curve_rows) / denominator,
        "AMOTP": 100.0 * sum(row["motp"] for row in curve_rows) / denominator,
        "sAMOTA": 100.0 * sum(row["smota"] for row in curve_rows) / denominator,
        "MOTA": 100.0 * best["mota"],
        "MOTP": 100.0 * best["motp"],
        "MT": 100.0 * best["mt"],
        "ML": 100.0 * best["ml"],
        "PT": 100.0 * best["pt"],
        "IDS": best["ids"],
        "FRAG": best["frag"],
        "FP": best["fp"],
        "FN": best["fn"],
        "TP": best["tp"],
        "Recall": 100.0 * best["recall"],
        "Precision": 100.0 * best["precision"],
        "best_threshold": best["threshold"],
        "n_gt_boxes": best["n_gt"],
        "n_gt_trajectories": best["n_gt_trajectories"],
        "n_recall_operating_points": len(curve_rows),
    }
    curve = pd.DataFrame(
        [
            {key: value for key, value in row.items() if key != "matched_track_scores"}
            for row in curve_rows
        ]
    )
    return summary, curve
