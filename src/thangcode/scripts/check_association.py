#!/usr/bin/env python3
"""Kiểm chứng bước association: ghép object của UAV với object của xe.

Quy trình mỗi frame:

1. Đọc object annotation của xe và của UAV từ 2 file YAML cùng timestamp.
2. Transform tâm object UAV về hệ tọa độ xe.
3. Ghép cặp **chỉ bằng khoảng cách hình học**, không nhìn ID nhãn.
4. Chấm điểm: dùng ID nhãn (chỉ ở bước chấm điểm) để đếm ghép đúng/sai --
   cùng ID nghĩa là cùng vật thể ngoài đời.

Nhờ bước 4 mới biết thuật toán có thật sự hoạt động hay không, thay vì chỉ
tin vào cảm giác. Hai chỉ số báo cáo:

* **precision** = ghép đúng / tổng số cặp đã ghép;
* **recall**    = ghép đúng / số vật thể thật sự xuất hiện ở cả 2 agent.

Ví dụ::

    python src/thangcode/scripts/check_association.py
    python src/thangcode/scripts/check_association.py --gate-m 3.0 --limit 500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thangcode.core import DEFAULT_GATE_M, associate_objects, pose_to_pose, transform_points  # noqa: E402
from thangcode.dataset import (  # noqa: E402
    OUTPUT_ROOT,
    FramePair,
    iter_paired_frames,
    load_yaml,
    object_centers,
    parse_objects,
)

OUT = OUTPUT_ROOT / "association"


def evaluate_frame(frame: FramePair, gate_m: float) -> dict | None:
    """Ghép object 1 frame rồi chấm điểm bằng ID nhãn. ``None`` nếu frame rỗng."""
    ego_content = load_yaml(frame.ego_yaml)
    uav_content = load_yaml(frame.uav_yaml)
    ego_objects = parse_objects(ego_content)
    uav_objects = parse_objects(uav_content)
    if not ego_objects or not uav_objects:
        return None

    transform = pose_to_pose(uav_content["lidar_pose"], ego_content["lidar_pose"])
    ego_centers = object_centers(ego_objects)
    uav_centers_in_ego = transform_points(object_centers(uav_objects), transform)

    result = associate_objects(ego_centers, uav_centers_in_ego, gate_m=gate_m)

    # --- Chấm điểm bằng ID nhãn (chỉ dùng ở đây, không vào thuật toán) ---
    ego_ids = [obj.object_id for obj in ego_objects]
    uav_ids = [obj.object_id for obj in uav_objects]
    shared_ids = set(ego_ids) & set(uav_ids)

    correct = sum(
        1
        for ego_index, uav_index, _ in result.matches
        if ego_ids[ego_index] == uav_ids[uav_index]
    )

    return {
        "sequence_id": frame.sequence,
        "timestamp": frame.timestamp,
        "n_ego": len(ego_objects),
        "n_uav": len(uav_objects),
        "n_shared_id": len(shared_ids),
        "n_matched": result.n_matched,
        "n_correct": correct,
        "n_wrong": result.n_matched - correct,
        # Cặp lẽ ra ghép được (ID có ở cả 2 phía) nhưng thuật toán bỏ sót.
        "n_missed": len(shared_ids) - correct,
        "n_uav_only": len(result.unmatched_uav),
        "mean_distance_m": result.mean_distance_m,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--limit", type=int, default=300, help="Số frame tối đa.")
    parser.add_argument("--gate-m", type=float, default=DEFAULT_GATE_M)
    args = parser.parse_args()

    frames = iter_paired_frames(args.split, limit=args.limit)
    print(f"Đang xử lý {len(frames)} frame từ split={args.split}, gate={args.gate_m} m\n")

    rows = [
        stats
        for stats in (evaluate_frame(frame, args.gate_m) for frame in frames)
        if stats is not None
    ]
    if not rows:
        print("Không có frame nào đủ object ở cả 2 agent.")
        return

    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"association_{args.split}_gate{args.gate_m:g}.csv", index=False)

    total_matched = int(table.n_matched.sum())
    total_correct = int(table.n_correct.sum())
    total_shared = int(table.n_shared_id.sum())

    summary = {
        "split": args.split,
        "gate_m": args.gate_m,
        "n_frames": len(table),
        "n_pairs_matched": total_matched,
        "n_correct": total_correct,
        "n_wrong": int(table.n_wrong.sum()),
        "n_missed": int(table.n_missed.sum()),
        "precision": round(total_correct / total_matched, 4) if total_matched else None,
        "recall": round(total_correct / total_shared, 4) if total_shared else None,
        "mean_match_distance_m": round(float(table.mean_distance_m.mean()), 3),
        "mean_uav_only_per_frame": round(float(table.n_uav_only.mean()), 2),
    }

    print("=== Kết quả association (chấm bằng ID nhãn, thuật toán KHÔNG dùng ID) ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(
        "\nprecision = ghép đúng / tổng số cặp đã ghép"
        "\nrecall    = ghép đúng / số vật thể thật sự xuất hiện ở cả 2 agent"
    )

    (OUT / f"summary_{args.split}_gate{args.gate_m:g}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nĐã lưu: {OUT}")


if __name__ == "__main__":
    main()
