from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    track_id: int
    x: np.ndarray
    P: np.ndarray
    age: int = 1
    missed: int = 0
    time_since_external: int = 10_000
    class_name: str = "unknown"
    z: float = 0.0
    length: float = 0.0
    width: float = 0.0
    height: float = 0.0
    yaw: float = 0.0
    confidence: float = 0.0


class CVTracker:
    """Constant-velocity Kalman tracker with geometric association only."""

    def __init__(
        self,
        dt: float,
        process_accel_std: float = 1.2,
        initial_position_std: float = 4.0,
        initial_velocity_std: float = 3.0,
        association_threshold_m: float = 5.0,
        max_missed_frames: int = 8,
    ):
        self.dt = float(dt)
        self.process_accel_std = float(process_accel_std)
        self.initial_position_std = float(initial_position_std)
        self.initial_velocity_std = float(initial_velocity_std)
        self.association_threshold_m = float(association_threshold_m)
        self.max_missed_frames = int(max_missed_frames)
        self.tracks: list[Track] = []
        self._next_id = 1

    def _FQ(self) -> tuple[np.ndarray, np.ndarray]:
        dt = self.dt
        F = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=float,
        )
        g = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        Q = (self.process_accel_std**2) * (g @ g.T)
        return F, Q

    def predict(self) -> None:
        F, Q = self._FQ()
        for track in self.tracks:
            track.x = F @ track.x
            track.P = F @ track.P @ F.T + Q
            track.age += 1
            track.missed += 1
            track.time_since_external += 1

    @staticmethod
    def _measurement(row: dict) -> tuple[np.ndarray, np.ndarray]:
        z = np.array([row["x"], row["y"], row["vx"], row["vy"]], dtype=float)
        R = np.diag(
            [
                float(row["sigma_pos"]) ** 2,
                float(row["sigma_pos"]) ** 2,
                float(row["sigma_vel"]) ** 2,
                float(row["sigma_vel"]) ** 2,
            ]
        )
        return z, R

    def _spawn(self, row: dict, external: bool) -> Track:
        z, R = self._measurement(row)
        P = np.diag(
            [
                max(R[0, 0], self.initial_position_std**2),
                max(R[1, 1], self.initial_position_std**2),
                max(R[2, 2], self.initial_velocity_std**2),
                max(R[3, 3], self.initial_velocity_std**2),
            ]
        )
        track = Track(
            self._next_id,
            z.copy(),
            P,
            missed=0,
            time_since_external=0 if external else 10_000,
            class_name=str(row.get("class_name", "unknown")),
            z=float(row.get("z", 0.0)),
            length=float(row.get("length", 0.0)),
            width=float(row.get("width", 0.0)),
            height=float(row.get("height", 0.0)),
            yaw=float(row.get("yaw", 0.0)),
            confidence=float(row.get("confidence", 0.0)),
        )
        self._next_id += 1
        self.tracks.append(track)
        return track

    def nearest_track(self, row: dict) -> tuple[Track | None, float]:
        if not self.tracks:
            return None, float("inf")
        point = np.array([row["x"], row["y"]], dtype=float)
        distances = [float(np.linalg.norm(t.x[:2] - point)) for t in self.tracks]
        idx = int(np.argmin(distances))
        if distances[idx] > self.association_threshold_m:
            return None, distances[idx]
        return self.tracks[idx], distances[idx]

    @staticmethod
    def _update_box_state(track: Track, row: dict) -> None:
        """Carry the latest measured 3D box through Kalman predictions."""
        track.class_name = str(row.get("class_name", track.class_name))
        for name in ("z", "length", "width", "height", "yaw", "confidence"):
            if name in row:
                setattr(track, name, float(row[name]))

    def feature_for(self, row: dict, message_bits_ratio: float) -> dict:
        """Return deployable receiver/sender features available at the decision instant.

        Version 1.4 keeps the original features and adds geometry/motion quantities
        needed by the temporal-value predictor.  No ground-truth state, object ID,
        future frame, oracle utility, or evaluation metric enters this dictionary.
        """
        track, innovation = self.nearest_track(row)
        candidate_xy = np.array([float(row["x"]), float(row["y"])], dtype=float)
        candidate_v = np.array([float(row["vx"]), float(row["vy"])], dtype=float)
        candidate_speed = float(np.linalg.norm(candidate_v))
        candidate_range = float(np.linalg.norm(candidate_xy))
        yaw = float(row.get("yaw", 0.0))
        if track is None:
            cov_trace = 2.0 * self.initial_position_std**2
            pos_std = self.initial_position_std
            vel_std = self.initial_velocity_std
            age = 0
            missed = self.max_missed_frames + 1
            since_external = 10_000
            speed = 0.0
            association_distance = innovation if np.isfinite(innovation) else 50.0
            relative_speed = candidate_speed
            nis = association_distance**2 / max(
                cov_trace + float(row["sigma_pos"]) ** 2, 1e-6
            )
            track_present = 0.0
        else:
            cov_trace = float(np.trace(track.P))
            pos_std = float(np.sqrt(max(np.trace(track.P[:2, :2]) / 2, 0)))
            vel_std = float(np.sqrt(max(np.trace(track.P[2:, 2:]) / 2, 0)))
            age = track.age
            missed = track.missed
            since_external = track.time_since_external
            speed = float(np.linalg.norm(track.x[2:]))
            association_distance = float(innovation)
            relative_speed = float(np.linalg.norm(candidate_v - track.x[2:]))
            nis = association_distance**2 / max(
                np.trace(track.P[:2, :2]) / 2 + float(row["sigma_pos"]) ** 2,
                1e-6,
            )
            track_present = 1.0
        return {
            "receiver_cov_trace": cov_trace,
            "receiver_pos_std": pos_std,
            "receiver_vel_std": vel_std,
            "track_age": float(age),
            "track_missed": float(missed),
            "time_since_external": float(since_external),
            "receiver_track_present": track_present,
            "association_distance_m": min(float(association_distance), 50.0),
            "innovation_norm": association_distance if np.isfinite(association_distance) else 50.0,
            "nis": min(float(nis), 1e6),
            "candidate_sigma_pos": float(row["sigma_pos"]),
            "candidate_sigma_vel": float(row["sigma_vel"]),
            "candidate_confidence": float(row["confidence"]),
            "candidate_speed": candidate_speed,
            "relative_speed": relative_speed,
            "candidate_range_m": candidate_range,
            "candidate_x": float(row["x"]),
            "candidate_y": float(row["y"]),
            "candidate_z": float(row.get("z", 0.0)),
            "candidate_length": float(row.get("length", 0.0)),
            "candidate_width": float(row.get("width", 0.0)),
            "candidate_height": float(row.get("height", 0.0)),
            "candidate_yaw_sin": float(np.sin(yaw)),
            "candidate_yaw_cos": float(np.cos(yaw)),
            "snr_db": float(row["snr_db"]),
            "p_loss": float(row["p_loss"]),
            "delay_ratio": float(row["delay_ms"]) / 120.0,
            "message_bits_ratio": float(message_bits_ratio),
            "receiver_speed": speed,
            "sender_receiver_distance": float(row["agent_distance_m"]),
        }

    def update_one(self, row: dict, external: bool, allow_spawn: bool = True) -> Track | None:
        track, _ = self.nearest_track(row)
        if track is None:
            return self._spawn(row, external) if allow_spawn else None
        z, R = self._measurement(row)
        S = track.P + R
        K = track.P @ np.linalg.inv(S)
        track.x = track.x + K @ (z - track.x)
        track.P = (np.eye(4) - K) @ track.P
        track.missed = 0
        self._update_box_state(track, row)
        if external:
            track.time_since_external = 0
        return track

    def update_batch(self, rows: list[dict], external: bool) -> None:
        if not rows:
            # ``predict`` increments ``missed`` before every frame.  Empty
            # detector frames must therefore still retire stale tracks.
            self.tracks = [
                t for t in self.tracks if t.missed <= self.max_missed_frames
            ]
            return
        if not self.tracks:
            for row in rows:
                self._spawn(row, external)
            return
        points = np.array([[row["x"], row["y"]] for row in rows], dtype=float)
        centers = np.array([track.x[:2] for track in self.tracks], dtype=float)
        cost = np.linalg.norm(centers[:, None, :] - points[None, :, :], axis=2)
        # The distance gate is part of association, not a post-hoc filter.
        # Otherwise one short invalid edge can make Hungarian sacrifice two
        # valid matches (and spuriously spawn a new track).
        invalid_cost = 1e9
        gated_cost = np.where(
            cost <= self.association_threshold_m, cost, invalid_cost
        )
        ti, oi = linear_sum_assignment(gated_cost)
        used_obs = set()
        for track_idx, obs_idx in zip(ti, oi):
            if gated_cost[track_idx, obs_idx] < invalid_cost:
                # Force the assigned track by applying the Kalman equations inline.
                track = self.tracks[int(track_idx)]
                z, R = self._measurement(rows[int(obs_idx)])
                K = track.P @ np.linalg.inv(track.P + R)
                track.x = track.x + K @ (z - track.x)
                track.P = (np.eye(4) - K) @ track.P
                track.missed = 0
                self._update_box_state(track, rows[int(obs_idx)])
                if external:
                    track.time_since_external = 0
                used_obs.add(int(obs_idx))
        for obs_idx, row in enumerate(rows):
            if obs_idx not in used_obs:
                self._spawn(row, external)
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed_frames]

    def snapshot(self) -> list[dict]:
        return [
            {
                "track_id": t.track_id,
                "x": float(t.x[0]),
                "y": float(t.x[1]),
                "vx": float(t.x[2]),
                "vy": float(t.x[3]),
                "cov_trace": float(np.trace(t.P)),
                "age": t.age,
                "missed": t.missed,
                "class_name": t.class_name,
                "z": t.z,
                "length": t.length,
                "width": t.width,
                "height": t.height,
                "yaw": t.yaw,
                "confidence": t.confidence,
            }
            for t in self.tracks
        ]


def frame_context_features(row: dict, helpers: list[dict]) -> dict:
    """Sender-side scene-context features for one candidate within its frame.

    v1.4.1 addition: motivated by an outlier sequence in the v1.4 OOF replay
    (2025-07-17-17-07_2, primary rate 140bps) whose candidates were unusually
    sparse (~7 GT objects/frame vs ~15 average) and close range (~3m vs ~8m
    average) -- a regime the per-candidate-only v1.4 features could not
    distinguish from a typical crowded, far-range frame. These two features
    let the model condition its ranking on how crowded the current frame is
    and how this candidate's range compares to its frame-mates, using only
    the raw detector observations already visible to the sender when it
    ranks candidates -- no ground truth, object ID, future frame, or oracle
    utility enters here.
    """
    count = len(helpers)
    this_distance = float(row["agent_distance_m"])
    if count <= 1:
        percentile = 0.5
    else:
        distances = [float(h["agent_distance_m"]) for h in helpers]
        closer = sum(1 for d in distances if d < this_distance)
        tied = sum(1 for d in distances if d == this_distance)
        percentile = (closer + 0.5 * tied) / count
    return {
        "frame_candidate_count": float(count),
        "candidate_distance_percentile_in_frame": float(percentile),
    }
