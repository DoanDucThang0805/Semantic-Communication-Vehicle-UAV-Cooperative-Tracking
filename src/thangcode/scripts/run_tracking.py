#!/usr/bin/env python3
"""Chạy tracking trên một sequence thật và so sánh "chỉ xe" với "xe + UAV".

Đây là bước kiểm chứng giả thuyết trung tâm của đề tài: nhận thêm quan sát từ
UAV có thực sự giúp xe theo dõi tốt hơn không?

Hai kịch bản chạy trên **cùng một sequence, cùng tham số**, chỉ khác nguồn
quan sát:

* ``ego_only`` -- xe chỉ dùng thứ nó tự nhìn thấy;
* ``ego_uav``  -- xe dùng cả tin UAV gửi sang (đã transform về hệ xe).

Chấm điểm bằng ``motmetrics``, thư viện chuẩn của cộng đồng multi-object
tracking (cùng họ quy ước với AB3DMOT mà tài liệu dự án trích dẫn). "Sự thật"
là annotation gộp của cả 2 agent -- một vật thể chỉ UAV nhìn thấy vẫn là vật
thể có thật, nên phải nằm trong tập chấm điểm.

Lưu ý phạm vi: quan sát ở đây lấy từ nhãn (annotation_proxy), chưa phải đầu ra
detector thật, nên con số dùng để kiểm tra logic chuỗi xử lý, không phải kết
quả khoa học cuối cùng.

Ví dụ::

    python src/thangcode/scripts/run_tracking.py
    python src/thangcode/scripts/run_tracking.py --sequence 2025-07-17-16-12_7 --max-frames 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import motmetrics as mm
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thangcode.core import KalmanTracker, pose_to_pose, transform_points  # noqa: E402
from thangcode.dataset import (  # noqa: E402
    OUTPUT_ROOT,
    FramePair,
    load_yaml,
    longest_sequence,
    object_centers,
    paired_frames,
    parse_objects,
)

OUT = OUTPUT_ROOT / "tracking"

# Độ bất định giả định của phép đo: UAV nhìn từ trên cao ít bị che khuất hơn
# nên đặt nhỉnh hơn xe một chút, theo tinh thần config gốc của dự án.
EGO_SIGMA_POS_M = 1.5
UAV_SIGMA_POS_M = 1.0

# Ngưỡng coi là "track khớp vật thể thật" khi chấm điểm (m).
MATCH_GATE_M = 5.0


def frame_observations(frame: FramePair) -> tuple[list[dict], list[dict], list[dict]]:
    """Đọc 1 frame, trả về (quan sát xe, quan sát UAV đã transform, sự thật)."""
    ego_content = load_yaml(frame.ego_yaml)
    uav_content = load_yaml(frame.uav_yaml)
    ego_objects = parse_objects(ego_content)
    uav_objects = parse_objects(uav_content)

    ego_observations = [
        {
            "x": obj.center[0], "y": obj.center[1],
            "sigma_pos": EGO_SIGMA_POS_M, "class_name": obj.class_name,
        }
        for obj in ego_objects
    ]

    uav_observations: list[dict] = []
    truth: dict[str, np.ndarray] = {
        obj.object_id: obj.center[:2] for obj in ego_objects
    }
    if uav_objects:
        transform = pose_to_pose(uav_content["lidar_pose"], ego_content["lidar_pose"])
        uav_centers = transform_points(object_centers(uav_objects), transform)
        for obj, center in zip(uav_objects, uav_centers):
            uav_observations.append(
                {
                    "x": center[0], "y": center[1],
                    "sigma_pos": UAV_SIGMA_POS_M, "class_name": obj.class_name,
                }
            )
            # Ego thắng khi trùng ID vì đó là phép đo trực tiếp, không qua
            # phép đổi hệ toạ độ.
            truth.setdefault(obj.object_id, center[:2])

    truth_rows = [
        {"object_id": key, "x": value[0], "y": value[1]}
        for key, value in truth.items()
    ]
    return ego_observations, uav_observations, truth_rows


def frame_distance_matrix(
    truth_rows: list[dict], snapshot: list[dict], gate_m: float = MATCH_GATE_M
) -> np.ndarray:
    """Ma trận khoảng cách sự-thật x track (mét) cho ``motmetrics``.

    Ô vượt ngưỡng ``gate_m`` được đặt ``nan`` -- quy ước của motmetrics để báo
    "cặp này không được phép ghép". Dùng khoảng cách Euclid (không bình
    phương) nên MOTP trả về trực tiếp bằng mét, dễ đọc.
    """
    truth_xy = np.array([[row["x"], row["y"]] for row in truth_rows])
    track_xy = np.array([[t["x"], t["y"]] for t in snapshot])
    distances = np.linalg.norm(truth_xy[:, None, :] - track_xy[None, :, :], axis=2)
    distances[distances > gate_m] = np.nan
    return distances


def run_scenario(frames: list[FramePair], use_uav: bool) -> dict:
    """Chạy tracking hết sequence cho 1 kịch bản, trả về chỉ số tổng hợp."""
    tracker = KalmanTracker(dt=0.1)
    accumulator = mm.MOTAccumulator(auto_id=True)
    belief_history: list[dict] = []

    for frame_index, frame in enumerate(frames):
        ego_observations, uav_observations, truth_rows = frame_observations(frame)

        tracker.predict()
        tracker.update(ego_observations, external=False)
        if use_uav:
            tracker.update(uav_observations, external=True)

        snapshot = tracker.belief_snapshot()
        accumulator.update(
            [row["object_id"] for row in truth_rows],
            [track["track_id"] for track in snapshot],
            frame_distance_matrix(truth_rows, snapshot)
            if truth_rows and snapshot
            else np.empty((len(truth_rows), len(snapshot))),
        )
        belief_history.append(
            {
                "frame": frame_index,
                "timestamp": frame.timestamp,
                "n_tracks": len(snapshot),
                "mean_position_std_m": (
                    float(np.mean([t["position_std_m"] for t in snapshot]))
                    if snapshot else float("nan")
                ),
            }
        )

    metrics = mm.metrics.create().compute(
        accumulator,
        metrics=[
            "mota", "motp", "recall", "precision",
            "num_switches", "num_misses", "num_false_positives",
            "mostly_tracked", "mostly_lost",
        ],
        name="scenario",
    ).iloc[0]

    return {
        # MOTP ở đây là khoảng cách trung bình của các cặp đã khớp, đơn vị mét
        # (vì ma trận đưa vào là khoảng cách Euclid, không bình phương).
        "mota": float(metrics["mota"]),
        "motp_m": float(metrics["motp"]),
        "recall": float(metrics["recall"]),
        "precision": float(metrics["precision"]),
        "num_switches": int(metrics["num_switches"]),
        "num_misses": int(metrics["num_misses"]),
        "num_false_positives": int(metrics["num_false_positives"]),
        "mostly_tracked": int(metrics["mostly_tracked"]),
        "mostly_lost": int(metrics["mostly_lost"]),
        "mean_tracks_per_frame": float(np.mean([b["n_tracks"] for b in belief_history])),
        "mean_position_std_m": float(
            np.nanmean([b["mean_position_std_m"] for b in belief_history])
        ),
        "_belief_history": belief_history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--sequence", help="Mặc định: sequence dài nhất của split.")
    parser.add_argument("--max-frames", type=int, default=300)
    args = parser.parse_args()

    sequence = args.sequence or longest_sequence(args.split)
    if sequence is None:
        raise SystemExit(f"Split {args.split} không có sequence nào ghép cặp được.")
    frames = paired_frames(args.split, sequence, limit=args.max_frames)
    if not frames:
        raise SystemExit(f"Không có frame ghép cặp nào trong {args.split}/{sequence}")

    print(f"Sequence: {args.split}/{sequence}")
    print(f"Số frame: {len(frames)}\n")

    scenarios = {
        "ego_only": run_scenario(frames, use_uav=False),
        "ego_uav": run_scenario(frames, use_uav=True),
    }

    print("=== So sánh 2 kịch bản ===")
    header = f"{'chỉ số':<28}{'ego_only':>14}{'ego_uav':>14}{'chênh lệch':>14}"
    print(header)
    print("-" * len(header))
    for key in (
        "mota", "motp_m", "recall", "precision", "num_switches",
        "num_misses", "mostly_tracked", "mostly_lost",
        "mean_tracks_per_frame", "mean_position_std_m",
    ):
        a = scenarios["ego_only"][key]
        b = scenarios["ego_uav"][key]
        print(f"{key:<28}{a:>14.4f}{b:>14.4f}{b - a:>+14.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    for name, result in scenarios.items():
        history = result.pop("_belief_history")
        pd.DataFrame(history).to_csv(OUT / f"belief_{name}_{sequence}.csv", index=False)

    (OUT / f"summary_{sequence}.json").write_text(
        json.dumps(
            {"split": args.split, "sequence": sequence,
             "n_frames": len(frames), "scenarios": scenarios},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nĐã lưu: {OUT}")
    print(
        "\nDiễn giải: MOTA/recall cao hơn và num_misses thấp hơn nghĩa là xe theo"
        "\ndõi được nhiều vật thể thật hơn -- phần chênh lệch là giá trị UAV mang lại."
    )


if __name__ == "__main__":
    main()
