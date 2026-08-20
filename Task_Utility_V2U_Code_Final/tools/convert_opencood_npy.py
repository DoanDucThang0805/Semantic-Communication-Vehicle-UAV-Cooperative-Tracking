#!/usr/bin/env python3
"""Convert independent OpenCOOD prediction exports to the canonical schema.

Both the official ``%04d`` names and this repository's resumable ``%06d``
cache are accepted. The optional export index joins predictions to frames by
``(sequence_id, timestamp)`` instead of assuming two directory traversals have
the same numeric ordering.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rba_v2u.geometry import pose_to_pose
from rba_v2u.schema import OBS_COLUMNS, validate_tables
from rba_v2u.table_io import preferred_table_path, read_table, write_table
from rba_v2u.v2u4real import deterministic_uniform


def corners_to_state(corners: np.ndarray) -> dict:
    corners = np.asarray(corners, dtype=float).reshape(8, 3)
    center = corners.mean(axis=0)
    centered = corners[:, :2] - center[:2]
    covariance = centered.T @ centered
    values, vectors = np.linalg.eigh(covariance)
    major = vectors[:, int(np.argmax(values))]
    yaw = float(np.arctan2(major[1], major[0]))
    projected = centered @ np.column_stack([major, [-major[1], major[0]]])
    length, width = np.ptp(projected, axis=0)
    return {
        "x": float(center[0]), "y": float(center[1]), "z": float(center[2]),
        "length": float(length), "width": float(width),
        "height": float(np.ptp(corners[:, 2])), "yaw": yaw,
    }


def transform_corners(corners: np.ndarray, transform: np.ndarray) -> np.ndarray:
    flat = corners.reshape(-1, 3)
    homogeneous = np.column_stack([flat, np.ones(len(flat))])
    return (transform @ homogeneous.T).T[:, :3].reshape(corners.shape)


def load_predictions(folder: Path, global_index: int) -> tuple[np.ndarray, np.ndarray]:
    candidates = [
        (
            folder / f"{global_index:06d}_pred.npy",
            folder / f"{global_index:06d}_score.npy",
        ),
        (
            folder / f"{global_index:04d}_pred.npy",
            folder / f"{global_index:04d}_score.npy",
        ),
    ]
    for pred, score in candidates:
        if pred.exists() and score.exists():
            boxes = np.load(pred)
            scores = np.load(score).reshape(-1)
            if len(boxes) != len(scores):
                raise ValueError(
                    f"Prediction/score length mismatch: {pred} and {score}"
                )
            return boxes, scores
    return np.empty((0, 8, 3)), np.empty((0,))


def join_export_index(index: pd.DataFrame, export_path: Path | None) -> pd.DataFrame:
    result = index.copy()
    result["timestamp"] = result["timestamp"].astype(str)
    if export_path is None:
        result["prediction_index"] = result["global_index"].astype(int)
        result["prediction_coordinate_frame"] = pd.NA
        return result
    exported = read_table(
        export_path, string_columns=("sequence_id", "timestamp")
    )
    keys = ["sequence_id", "timestamp"]
    if exported.duplicated(keys).any():
        raise ValueError("export-index has duplicate (sequence_id, timestamp) keys")
    export_columns = keys + ["global_index"]
    if "coordinate_frame" in exported:
        export_columns.append("coordinate_frame")
    exported = exported[export_columns].rename(
        columns={
            "global_index": "prediction_index",
            "coordinate_frame": "prediction_coordinate_frame",
        }
    )
    result = result.merge(exported, on=keys, how="left", validate="one_to_one")
    missing = result["prediction_index"].isna()
    if missing.any():
        examples = result.loc[missing, keys].head(3).to_dict("records")
        raise ValueError(f"{int(missing.sum())} frames missing in export-index: {examples}")
    result["prediction_index"] = result["prediction_index"].astype(int)
    if "prediction_coordinate_frame" not in result:
        result["prediction_coordinate_frame"] = pd.NA
    return result


def match_offline_ids(states: list[dict], gt: pd.DataFrame, threshold: float = 5.0) -> list[str]:
    result = ["unmatched"] * len(states)
    if not states or gt.empty:
        return result
    a = np.array([[s["x"], s["y"]] for s in states])
    b = gt[["x", "y"]].to_numpy()
    cost = np.linalg.norm(a[:, None] - b[None], axis=2)
    invalid_cost = 1e9
    gated_cost = np.where(cost <= threshold, cost, invalid_cost)
    ii, jj = linear_sum_assignment(gated_cost)
    ids = gt["object_id"].astype(str).tolist()
    for i, j in zip(ii, jj):
        if gated_cost[i, j] < invalid_cost:
            result[int(i)] = ids[int(j)]
    return result


def add_causal_detector_velocities(
    observations: pd.DataFrame, frame_dt: float = 0.1
) -> pd.DataFrame:
    """Estimate sender-track velocity using current and previous frames only."""
    result = observations.copy()
    result["vx"] = 0.0
    result["vy"] = 0.0
    group_columns = ["sequence_id", "agent_id", "sender_track_id"]
    for _, group in result.groupby(group_columns, sort=False):
        ordered = group.sort_values("frame_id")
        if ordered["frame_id"].duplicated().any():
            raise ValueError("Duplicate sender track within a frame.")
        if len(ordered) < 2:
            continue
        frames = ordered["frame_id"].to_numpy(dtype=float)
        elapsed = np.diff(frames) * float(frame_dt)
        if np.any(elapsed <= 0.0):
            raise ValueError("Sender-track frames must be strictly increasing.")
        vx = np.zeros(len(ordered), dtype=float)
        vy = np.zeros(len(ordered), dtype=float)
        vx[1:] = np.diff(ordered["x"].to_numpy(dtype=float)) / elapsed
        vy[1:] = np.diff(ordered["y"].to_numpy(dtype=float)) / elapsed
        result.loc[ordered.index, "vx"] = vx
        result.loc[ordered.index, "vy"] = vy
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frame-index", type=Path, required=True)
    p.add_argument(
        "--export-index",
        type=Path,
        help="export_index.csv produced by export_late_fusion_agents.py",
    )
    p.add_argument("--vehicle-npy", type=Path, required=True)
    p.add_argument("--uav-npy", type=Path, required=True)
    p.add_argument(
        "--uav-frame", choices=["auto", "agent1", "agent2"], default="auto",
        help=(
            "Coordinate frame of cached UAV boxes. Auto requires and trusts "
            "export_index.csv metadata; official exporter caches agent1_ego."
        ),
    )
    p.add_argument("--ground-truth", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--format",
        choices=["auto", "parquet", "csv", "both"],
        default="auto",
        help="Auto prefers Parquet and falls back to compressed CSV.",
    )
    p.add_argument("--seed", type=int, default=20260728)
    p.add_argument(
        "--gt-classes", nargs="+", default=["car", "truck"],
        help="Offline-supervision GT classes; defaults to the vehicle benchmark.",
    )
    p.add_argument(
        "--evaluation-range-xy", nargs=4, type=float,
        default=[-15.0, -80.0, 100.0, 80.0],
        metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
    )
    args = p.parse_args()
    index = read_table(
        args.frame_index, string_columns=("sequence_id", "timestamp")
    )
    index = join_export_index(index, args.export_index)
    if args.uav_frame == "auto":
        if index["prediction_coordinate_frame"].isna().any():
            raise ValueError(
                "--uav-frame auto requires coordinate_frame in export-index."
            )
        coordinate_frames = set(
            index["prediction_coordinate_frame"].astype(str).str.lower()
        )
        unknown_frames = coordinate_frames - {"agent1", "agent1_ego", "agent2", "agent2_local"}
        if unknown_frames:
            raise ValueError(
                f"Unknown prediction coordinate frame(s): {sorted(unknown_frames)}"
            )
    gt = read_table(
        args.ground_truth, string_columns=("sequence_id", "timestamp", "object_id")
    )
    gt_classes = {str(value).lower() for value in args.gt_classes}
    x_min, y_min, x_max, y_max = args.evaluation_range_xy
    supervision_gt = gt[
        gt["class_name"].astype(str).str.lower().isin(gt_classes)
        & gt["x"].between(x_min, x_max)
        & gt["y"].between(y_min, y_max)
    ].copy()
    rows = []
    previous: dict[int, list[tuple[int, np.ndarray]]] = {1: [], 2: []}
    next_track = {1: 1, 2: 1}
    previous_sequence = None
    for frame in index.itertuples(index=False):
        if frame.sequence_id != previous_sequence:
            previous = {1: [], 2: []}
            next_track = {1: 1, 2: 1}
            previous_sequence = frame.sequence_id
        frame_gt = supervision_gt[
            (supervision_gt.sequence_id == frame.sequence_id)
            & (supervision_gt.frame_id == frame.frame_id)
        ]
        ego = yaml.safe_load(Path(frame.ego_yaml).read_text())
        uav = yaml.safe_load(Path(frame.uav_yaml).read_text())
        transform = pose_to_pose(uav["lidar_pose"], ego["lidar_pose"])
        for agent, folder in ((1, args.vehicle_npy), (2, args.uav_npy)):
            boxes, scores = load_predictions(folder, int(frame.prediction_index))
            cached_uav_frame = args.uav_frame
            if cached_uav_frame == "auto":
                cached_uav_frame = str(
                    frame.prediction_coordinate_frame
                ).lower()
            if agent == 2 and cached_uav_frame in {"agent2", "agent2_local"}:
                boxes = transform_corners(boxes, transform)
            states = [corners_to_state(box) for box in boxes]
            offline_ids = match_offline_ids(states, frame_gt)
            assigned_tracks: dict[int, int] = {}
            if states and previous[agent]:
                points = np.array([[state["x"], state["y"]] for state in states])
                prior_ids = [track_id for track_id, _ in previous[agent]]
                prior_points = np.array([point for _, point in previous[agent]])
                cost = np.linalg.norm(
                    prior_points[:, None, :] - points[None, :, :], axis=2
                )
                invalid_cost = 1e9
                gated_cost = np.where(cost <= 4.0, cost, invalid_cost)
                prior_indices, current_indices = linear_sum_assignment(gated_cost)
                for prior_index, current_index in zip(
                    prior_indices, current_indices
                ):
                    if gated_cost[prior_index, current_index] < invalid_cost:
                        assigned_tracks[int(current_index)] = prior_ids[
                            int(prior_index)
                        ]
            current = []
            for rank, (state, score, offline_id) in enumerate(zip(states, scores, offline_ids)):
                point = np.array([state["x"], state["y"]])
                if rank in assigned_tracks:
                    sender_tid = assigned_tracks[rank]
                else:
                    sender_tid = next_track[agent]
                    next_track[agent] += 1
                current.append((sender_tid, point))
                sigma_pos = max(0.25, 2.5 * (1.0 - float(score)))
                u = deterministic_uniform(frame.sequence_id, frame.frame_id, agent, rank, seed=args.seed)
                rows.append({
                    "split": frame.split, "sequence_id": frame.sequence_id,
                    "frame_id": int(frame.frame_id), "timestamp": frame.timestamp,
                    "agent_id": agent, "source_object_id": offline_id,
                    "sender_track_id": sender_tid, "class_name": "vehicle", **state,
                    "vx": 0.0, "vy": 0.0, "sigma_pos": sigma_pos,
                    "sigma_vel": max(0.5, sigma_pos), "confidence": float(score),
                    "agent_distance_m": 0.0 if agent == 1 else float(
                        np.linalg.norm(transform[:2, 3])
                    ),
                    "snr_db": 10.0, "p_loss": 0.0, "delay_ms": 20.0, "delivery_u": u,
                })
            previous[agent] = current
    observations = pd.DataFrame(rows, columns=OBS_COLUMNS)
    observations = add_causal_detector_velocities(observations, frame_dt=0.1)
    validate_tables(observations, gt)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.format == "auto":
        write_table(
            observations,
            preferred_table_path(args.output, "observations"),
        )
    if args.format in {"parquet", "both"}:
        write_table(observations, args.output / "observations.parquet")
    if args.format in {"csv", "both"}:
        write_table(observations, args.output / "observations.csv")
    (args.output / "mode.txt").write_text(
        "detector_export: source_object_id is offline evaluation metadata only\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(observations)} detector observations to {args.output}")


if __name__ == "__main__":
    main()
