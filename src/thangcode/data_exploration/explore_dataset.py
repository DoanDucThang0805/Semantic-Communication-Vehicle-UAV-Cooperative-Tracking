#!/usr/bin/env python3
"""Tạo thống kê tổng quan có thể tái lập cho dataset V2U4Real đã tải.

Script chỉ đọc ``data/v2u4real_dataset`` và ghi bảng/hình vào
``data_exploration``. Các phép đọc YAML, tìm sequence và ghép timestamp tái sử
dụng code canonical của ``rba_v2u.v2u4real`` để tránh tạo convention thứ hai.

Các artifact chính:

* ``sequence_pair_rate.csv``: số frame Ouster và tỷ lệ ghép hai agent;
* ``class_distribution.csv/.png``: phân bố class theo split và agent;
* ``class_and_count_summary.json``: số YAML, object/frame và speed trung bình;
* ``objects_per_frame_distribution.png``: phân bố số annotation mỗi frame;
* ``sample_trajectory_<split>.png``: trajectory mẫu và khoảng cách hai agent;
* ``uav_ego_coverage_per_frame.csv``: giao/hiệu object ID giữa hai agent trên val.

Chạy từ repository root::

    python src/thangcode/data_exploration/explore_dataset.py
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.v2u4real import (  # noqa: E402
    audit_dataset,
    discover_sequences,
    load_yaml,
    yaml_map,
)

DATASET_ROOT = ROOT / "data" / "v2u4real_dataset"
OUT = ROOT / "data_exploration"
OUT.mkdir(parents=True, exist_ok=True)
LIDAR = "ouster"


def available_splits() -> list[str]:
    """Trả về các split train/val/test thực sự có trên đĩa."""
    return sorted(
        p.name for p in DATASET_ROOT.iterdir()
        if p.is_dir() and p.name in {"train", "val", "test"}
    )


def scale_and_pair_rate(splits: list[str]) -> pd.DataFrame:
    """Audit số frame Ouster và ghi tỷ lệ ghép timestamp theo sequence."""
    rows = []
    for split in splits:
        table, summary = audit_dataset(DATASET_ROOT, split, LIDAR)
        table["split"] = split
        rows.append(table)
        print(f"[{split}] n_sequences={summary['n_sequences']} "
              f"paired_frames={summary['paired_frames']} "
              f"pair_rate={summary['global_pair_rate']:.3f}")
    combined = pd.concat(rows, ignore_index=True)
    combined.to_csv(OUT / "sequence_pair_rate.csv", index=False)
    return combined


def class_and_count_stats(splits: list[str]) -> None:
    """Thống kê class, object/frame và raw speed trên mọi YAML Ouster có nhãn."""
    class_counter: Counter[tuple[str, int, str]] = Counter()
    per_frame_counts: dict[int, list[int]] = {1: [], 2: []}
    speed_samples: dict[str, list[float]] = {"1": [], "2": []}
    n_files = 0
    started = time.perf_counter()
    for split in splits:
        for sequence in discover_sequences(DATASET_ROOT, split):
            for agent in (1, 2):
                mapping = yaml_map(sequence, agent, LIDAR)
                for path in mapping.values():
                    content = load_yaml(path)
                    vehicles = content.get("vehicles", {}) or {}
                    per_frame_counts[agent].append(len(vehicles))
                    for obj in vehicles.values():
                        obj_type = str(obj.get("obj_type", "unknown"))
                        class_counter[(split, agent, obj_type)] += 1
                        speed = obj.get("speed")
                        if speed is not None:
                            speed_samples[str(agent)].append(float(speed))
                    n_files += 1
    elapsed = time.perf_counter() - started
    print(f"Scanned {n_files} YAML files in {elapsed:.1f}s")

    class_df = pd.DataFrame(
        [{"split": s, "agent_id": a, "class_name": c, "count": n}
         for (s, a, c), n in class_counter.items()]
    ).sort_values(["split", "agent_id", "count"], ascending=[True, True, False])
    class_df.to_csv(OUT / "class_distribution.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    pivot = (
        class_df.groupby(["class_name", "agent_id"])["count"]
        .sum()
        .unstack(fill_value=0)
    )
    pivot.plot(kind="bar", ax=ax)
    ax.set(xlabel="Object class", ylabel="Annotation count (all splits)",
           title="Class distribution by agent")
    ax.legend(title="agent_id")
    fig.tight_layout()
    fig.savefig(OUT / "class_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(per_frame_counts[1], bins=range(0, max(per_frame_counts[1] + [1]) + 2),
            alpha=0.6, label="agent 1 (ego)")
    ax.hist(per_frame_counts[2], bins=range(0, max(per_frame_counts[2] + [1]) + 2),
            alpha=0.6, label="agent 2 (uav)")
    ax.set(xlabel="Vehicles annotated per frame", ylabel="Frame count",
           title="Objects-per-frame distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "objects_per_frame_distribution.png", dpi=160)
    plt.close(fig)

    summary = {
        "n_yaml_files_scanned": n_files,
        "mean_objects_per_frame_agent1": (
            float(np.mean(per_frame_counts[1])) if per_frame_counts[1] else None
        ),
        "mean_objects_per_frame_agent2": (
            float(np.mean(per_frame_counts[2])) if per_frame_counts[2] else None
        ),
        "mean_speed_mps_agent1": (
            float(np.mean(speed_samples["1"])) if speed_samples["1"] else None
        ),
        "mean_speed_mps_agent2": (
            float(np.mean(speed_samples["2"])) if speed_samples["2"] else None
        ),
    }
    pd.Series(summary).to_json(OUT / "class_and_count_summary.json", indent=2)


def sample_trajectory(splits: list[str]) -> None:
    """Vẽ trajectory của sequence đầu tiên trong mỗi split có YAML hợp lệ."""
    for split in splits:
        sequences = discover_sequences(DATASET_ROOT, split)
        if not sequences:
            continue
        sequence = sequences[0]
        ego_map = yaml_map(sequence, 1, LIDAR)
        uav_map = yaml_map(sequence, 2, LIDAR)
        paired = sorted(set(ego_map) & set(uav_map), key=float)
        if len(paired) < 2:
            continue
        ego_xy, uav_xy, dist, times = [], [], [], []
        t0 = float(paired[0])
        for ts in paired:
            ego_pose = load_yaml(ego_map[ts])["lidar_pose"]
            uav_pose = load_yaml(uav_map[ts])["lidar_pose"]
            ego_xy.append(ego_pose[:2])
            uav_xy.append(uav_pose[:2])
            dist.append(
                float(
                    np.linalg.norm(
                        np.array(ego_pose[:2]) - np.array(uav_pose[:2])
                    )
                )
            )
            times.append(float(ts) - t0)
        ego_xy = np.array(ego_xy)
        uav_xy = np.array(uav_xy)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].plot(
            ego_xy[:, 0], ego_xy[:, 1], marker="o", ms=3, label="agent 1 (ego)"
        )
        axes[0].plot(
            uav_xy[:, 0], uav_xy[:, 1], marker="o", ms=3, label="agent 2 (uav)"
        )
        axes[0].set(xlabel="x (m)", ylabel="y (m)",
                    title=f"Trajectory — {split}/{sequence.name}")
        axes[0].legend()
        axes[0].axis("equal")
        axes[0].grid(alpha=0.25)

        axes[1].plot(times, dist)
        axes[1].set(xlabel="Time (s)", ylabel="Ego-UAV distance (m)",
                    title="Agent separation over time")
        axes[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / f"sample_trajectory_{split}.png", dpi=160)
        plt.close(fig)
        print(f"Sample trajectory figure written for {split}/{sequence.name} "
              f"({len(paired)} paired frames)")


def uav_ego_coverage(split: str = "val") -> pd.DataFrame:
    """Đo độ giao nhau annotation ID giữa ego và UAV trên từng frame.

    V2U4Real dùng ID nhất quán giữa hai agent trong một sequence. Với mỗi cặp
    YAML Ouster cùng timestamp, hàm tính:

    * ``n_ego`` và ``n_uav``: số ID quan sát bởi từng agent;
    * ``n_both``: số ID xuất hiện ở cả hai agent;
    * ``n_uav_only``: đối tượng chỉ UAV thấy, nguồn lợi ích hợp tác tiềm năng;
    * ``n_ego_only``: đối tượng chỉ ego thấy.

    Test không có YAML/annotation nên mặc định chỉ tạo bảng cho official val.
    """
    rows = []
    for sequence in discover_sequences(DATASET_ROOT, split):
        ego_map = yaml_map(sequence, 1, LIDAR)
        uav_map = yaml_map(sequence, 2, LIDAR)
        paired = sorted(set(ego_map) & set(uav_map), key=float)
        for frame_id, timestamp in enumerate(paired):
            ego_ids = set((load_yaml(ego_map[timestamp]).get("vehicles", {}) or {}))
            uav_ids = set((load_yaml(uav_map[timestamp]).get("vehicles", {}) or {}))
            both = ego_ids & uav_ids
            rows.append(
                {
                    "sequence_id": sequence.name,
                    "frame_id": frame_id,
                    "n_ego": len(ego_ids),
                    "n_uav": len(uav_ids),
                    "n_both": len(both),
                    "n_uav_only": len(uav_ids - ego_ids),
                    "n_ego_only": len(ego_ids - uav_ids),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "uav_ego_coverage_per_frame.csv", index=False)
    return table


def main() -> None:
    """Chạy toàn bộ khám phá tổng quan và ghi artifact vào ``data_exploration``."""
    splits = available_splits()
    print("Splits found on disk:", splits)
    scale_and_pair_rate(splits)
    class_and_count_stats(splits)
    sample_trajectory(splits)
    coverage = uav_ego_coverage("val")
    print(f"[val] coverage rows={len(coverage)}")
    print(f"Done. Outputs in {OUT}")


if __name__ == "__main__":
    main()
