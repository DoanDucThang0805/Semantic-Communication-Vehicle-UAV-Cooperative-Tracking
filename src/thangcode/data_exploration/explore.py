#!/usr/bin/env python3
"""Ad-hoc exploration of the downloaded V2U4Real raw dataset.

Read-only: only reads data/v2u4real_dataset and writes tables/plots into
data_exploration/. Reuses rba_v2u.v2u4real for parsing so this does not
duplicate any canonical-conversion logic.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.v2u4real import audit_dataset, discover_sequences, load_yaml, yaml_map  # noqa: E402

DATASET_ROOT = ROOT / "data" / "v2u4real_dataset"
OUT = ROOT / "data_exploration"
OUT.mkdir(parents=True, exist_ok=True)
LIDAR = "ouster"


def available_splits() -> list[str]:
    return sorted(
        p.name for p in DATASET_ROOT.iterdir()
        if p.is_dir() and p.name in {"train", "val", "test"}
    )


def scale_and_pair_rate(splits: list[str]) -> pd.DataFrame:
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
                    try:
                        content = load_yaml(path)
                    except Exception:
                        continue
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
    pivot = class_df.groupby(["class_name", "agent_id"])["count"].sum().unstack(fill_value=0)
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
        "scan_seconds": round(elapsed, 1),
        "mean_objects_per_frame_agent1": float(np.mean(per_frame_counts[1])) if per_frame_counts[1] else None,
        "mean_objects_per_frame_agent2": float(np.mean(per_frame_counts[2])) if per_frame_counts[2] else None,
        "mean_speed_mps_agent1": float(np.mean(speed_samples["1"])) if speed_samples["1"] else None,
        "mean_speed_mps_agent2": float(np.mean(speed_samples["2"])) if speed_samples["2"] else None,
    }
    pd.Series(summary).to_json(OUT / "class_and_count_summary.json", indent=2)


def sample_trajectory(splits: list[str]) -> None:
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
            dist.append(float(np.linalg.norm(np.array(ego_pose[:2]) - np.array(uav_pose[:2]))))
            times.append(float(ts) - t0)
        ego_xy = np.array(ego_xy)
        uav_xy = np.array(uav_xy)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].plot(ego_xy[:, 0], ego_xy[:, 1], marker="o", ms=3, label="agent 1 (ego)")
        axes[0].plot(uav_xy[:, 0], uav_xy[:, 1], marker="o", ms=3, label="agent 2 (uav)")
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


def main() -> None:
    splits = available_splits()
    print("Splits found on disk:", splits)
    scale_and_pair_rate(splits)
    class_and_count_stats(splits)
    sample_trajectory(splits)
    print(f"Done. Outputs in {OUT}")


if __name__ == "__main__":
    main()
