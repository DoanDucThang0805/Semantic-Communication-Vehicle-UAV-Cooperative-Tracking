#!/usr/bin/env python3
"""Thống kê tổng quan, có thể tái lập, cho dataset V2U4Real đã tải.

Script chỉ đọc ``data/v2u4real_dataset`` và ghi bảng/hình vào
``data_exploration/dataset``. Các artifact chính:

* ``sequence_pair_rate.csv``          -- số frame Ouster và tỷ lệ ghép 2 agent;
* ``class_distribution.csv/.png``     -- phân bố class theo split và agent;
* ``objects_per_frame.png``           -- phân bố số annotation mỗi frame;
* ``summary.json``                    -- số YAML, object/frame, tốc độ trung bình;
* ``uav_ego_coverage.csv``            -- giao/hiệu object ID giữa 2 agent.

Bảng cuối là bằng chứng cho tiền đề của đề tài: cột ``n_uav_only`` cho biết
UAV nhìn thấy bao nhiêu vật thể mà xe hoàn toàn không thấy.

Chạy từ thư mục gốc repository::

    python src/thangcode/scripts/summarize_dataset.py
    python src/thangcode/scripts/summarize_dataset.py --splits val
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thangcode.dataset import (  # noqa: E402
    EGO_AGENT,
    OUTPUT_ROOT,
    UAV_AGENT,
    available_splits,
    load_yaml,
    paired_frames,
    parse_objects,
    sequences,
)

OUT = OUTPUT_ROOT / "dataset"


def pair_rate_table(splits: list[str]) -> pd.DataFrame:
    """Đếm frame ghép cặp được cho từng sequence của từng split."""
    rows = []
    for split in splits:
        for sequence in sequences(split):
            frames = paired_frames(split, sequence)
            rows.append(
                {
                    "split": split,
                    "sequence_id": sequence,
                    "paired_frames": len(frames),
                }
            )
        total = sum(row["paired_frames"] for row in rows if row["split"] == split)
        print(f"[{split}] sequences={len(sequences(split))} paired_frames={total}")
    return pd.DataFrame(rows)


def annotation_stats(splits: list[str]) -> tuple[pd.DataFrame, dict]:
    """Quét mọi YAML có nhãn để thống kê class, số object/frame và tốc độ."""
    class_counter: Counter[tuple[str, int, str]] = Counter()
    per_frame_counts: dict[int, list[int]] = {EGO_AGENT: [], UAV_AGENT: []}
    speeds: dict[int, list[float]] = {EGO_AGENT: [], UAV_AGENT: []}
    n_files = 0
    started = time.perf_counter()

    for split in splits:
        for sequence in sequences(split):
            for frame in paired_frames(split, sequence):
                for agent, yaml_file in (
                    (EGO_AGENT, frame.ego_yaml),
                    (UAV_AGENT, frame.uav_yaml),
                ):
                    objects = parse_objects(load_yaml(yaml_file))
                    per_frame_counts[agent].append(len(objects))
                    for obj in objects:
                        class_counter[(split, agent, obj.class_name)] += 1
                        if obj.speed_mps is not None:
                            speeds[agent].append(obj.speed_mps)
                    n_files += 1

    elapsed = time.perf_counter() - started
    print(f"Đã quét {n_files} file YAML trong {elapsed:.1f}s")

    class_table = pd.DataFrame(
        [
            {"split": split, "agent_id": agent, "class_name": name, "count": count}
            for (split, agent, name), count in class_counter.items()
        ]
    ).sort_values(["split", "agent_id", "count"], ascending=[True, True, False])

    summary = {
        "n_yaml_files_scanned": n_files,
        "scan_seconds": round(elapsed, 1),
        "mean_objects_per_frame_ego": _mean_or_none(per_frame_counts[EGO_AGENT]),
        "mean_objects_per_frame_uav": _mean_or_none(per_frame_counts[UAV_AGENT]),
        "mean_speed_mps_ego": _mean_or_none(speeds[EGO_AGENT]),
        "mean_speed_mps_uav": _mean_or_none(speeds[UAV_AGENT]),
    }
    _plot_class_distribution(class_table)
    _plot_objects_per_frame(per_frame_counts)
    return class_table, summary


def _mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _plot_class_distribution(class_table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    pivot = (
        class_table.groupby(["class_name", "agent_id"])["count"]
        .sum()
        .unstack(fill_value=0)
    )
    pivot.plot(kind="bar", ax=ax)
    ax.set(
        xlabel="Loại vật thể", ylabel="Số annotation (mọi split)",
        title="Phân bố class theo agent",
    )
    ax.legend(title="agent_id")
    fig.tight_layout()
    fig.savefig(OUT / "class_distribution.png", dpi=160)
    plt.close(fig)


def _plot_objects_per_frame(per_frame_counts: dict[int, list[int]]) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for agent, label in ((EGO_AGENT, "agent 1 (xe)"), (UAV_AGENT, "agent 2 (UAV)")):
        counts = per_frame_counts[agent]
        if counts:
            ax.hist(counts, bins=range(0, max(counts) + 2), alpha=0.6, label=label)
    ax.set(
        xlabel="Số vật thể được gắn nhãn mỗi frame", ylabel="Số frame",
        title="Phân bố số object mỗi frame",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "objects_per_frame.png", dpi=160)
    plt.close(fig)


def uav_ego_coverage(splits: list[str]) -> pd.DataFrame:
    """Đo mức giao nhau của annotation ID giữa 2 agent trên từng frame.

    V2U4Real dùng ID nhất quán giữa 2 agent trong cùng một sequence, nên với
    mỗi frame ghép cặp có thể tính:

    * ``n_both``     -- vật thể cả 2 agent cùng thấy;
    * ``n_uav_only`` -- vật thể **chỉ** UAV thấy, tức phần thông tin UAV có thể
      bổ sung cho xe (nguồn lợi ích của hợp tác);
    * ``n_ego_only`` -- vật thể chỉ xe thấy.
    """
    rows = []
    for split in splits:
        for sequence in sequences(split):
            for frame_id, frame in enumerate(paired_frames(split, sequence)):
                ego_ids = {obj.object_id for obj in parse_objects(load_yaml(frame.ego_yaml))}
                uav_ids = {obj.object_id for obj in parse_objects(load_yaml(frame.uav_yaml))}
                rows.append(
                    {
                        "split": split,
                        "sequence_id": sequence,
                        "frame_id": frame_id,
                        "n_ego": len(ego_ids),
                        "n_uav": len(uav_ids),
                        "n_both": len(ego_ids & uav_ids),
                        "n_uav_only": len(uav_ids - ego_ids),
                        "n_ego_only": len(ego_ids - uav_ids),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "val", "test"),
        help="Mặc định: mọi split có trên đĩa.",
    )
    args = parser.parse_args()

    splits = args.splits or available_splits()
    if not splits:
        raise SystemExit("Không tìm thấy dataset trong data/v2u4real_dataset")
    print("Split có trên đĩa:", splits)
    OUT.mkdir(parents=True, exist_ok=True)

    pair_rate_table(splits).to_csv(OUT / "sequence_pair_rate.csv", index=False)

    class_table, summary = annotation_stats(splits)
    class_table.to_csv(OUT / "class_distribution.csv", index=False)

    coverage = uav_ego_coverage(splits)
    coverage.to_csv(OUT / "uav_ego_coverage.csv", index=False)
    if not coverage.empty:
        total_uav = int(coverage.n_uav.sum())
        total_uav_only = int(coverage.n_uav_only.sum())
        summary["uav_detections"] = total_uav
        summary["uav_only_detections"] = total_uav_only
        summary["uav_only_ratio"] = (
            round(total_uav_only / total_uav, 4) if total_uav else None
        )
        summary["frames_with_uav_only_object"] = int((coverage.n_uav_only > 0).sum())
        summary["n_frames"] = int(len(coverage))

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Tóm tắt ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nĐã lưu: {OUT}")


if __name__ == "__main__":
    main()
