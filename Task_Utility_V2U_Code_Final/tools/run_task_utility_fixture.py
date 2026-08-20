#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml


def build_tables(output: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(7)
    observations: list[dict] = []
    ground_truth: list[dict] = []
    for sequence_index, split in enumerate(("train", "val", "test")):
        sequence = f"task_fixture_{sequence_index:02d}"
        for frame_id in range(30):
            timestamp = f"{frame_id * 0.1:.3f}"
            objects = {
                "A": (8.0 + 0.4 * frame_id, -2.0 + sequence_index, 4.0),
                "B": (18.0 + 0.2 * frame_id, 4.0 - sequence_index, 2.0),
            }
            for object_id, (x, y, vx) in objects.items():
                ground_truth.append(
                    {
                        "split": split, "sequence_id": sequence, "frame_id": frame_id,
                        "timestamp": timestamp, "object_id": object_id, "class_name": "car",
                        "x": x, "y": y, "z": 0.8, "length": 4.2, "width": 1.8,
                        "height": 1.6, "yaw": 0.0, "vx": vx, "vy": 0.0,
                    }
                )
            common = {
                "split": split, "sequence_id": sequence, "frame_id": frame_id,
                "timestamp": timestamp, "class_name": "vehicle", "z": 0.8,
                "length": 4.2, "width": 1.8, "height": 1.6, "yaw": 0.0,
                "sigma_pos": 0.7, "sigma_vel": 0.8, "agent_distance_m": 30.0,
                "snr_db": 10.0, "p_loss": 0.0, "delay_ms": 20.0, "delivery_u": 0.9,
            }
            x, y, vx = objects["A"]
            row = common.copy()
            row.update(
                agent_id=1, source_object_id="A", sender_track_id=1,
                x=x + rng.normal(0, 0.2), y=y + rng.normal(0, 0.2),
                vx=vx, vy=0.0, confidence=0.9,
            )
            observations.append(row)
            if frame_id >= 20:
                x, y, vx = objects["B"]
                row = common.copy()
                row.update(
                    agent_id=1, source_object_id="B", sender_track_id=2,
                    x=x + rng.normal(0, 0.5), y=y + rng.normal(0, 0.5),
                    vx=vx, vy=0.0, confidence=0.75, sigma_pos=1.0,
                )
                observations.append(row)
            for sender_track_id, object_id in ((10, "A"), (11, "B")):
                x, y, vx = objects[object_id]
                row = common.copy()
                row.update(
                    agent_id=2, source_object_id=object_id,
                    sender_track_id=sender_track_id,
                    x=x + rng.normal(0, 0.3), y=y + rng.normal(0, 0.3),
                    vx=vx, vy=0.0, confidence=0.9,
                    sigma_pos=0.7 if object_id == "A" else 0.8,
                )
                observations.append(row)
            if frame_id % 7 == 0:
                row = common.copy()
                row.update(
                    agent_id=2, source_object_id="NO_GT", sender_track_id=99,
                    x=40.0 + frame_id * 0.1, y=-20.0, vx=0.0, vy=0.0,
                    confidence=0.3, sigma_pos=2.0, sigma_vel=2.0,
                )
                observations.append(row)
    obs_path = output / "observations.csv"
    gt_path = output / "ground_truth.csv"
    pd.DataFrame(observations).to_csv(obs_path, index=False)
    pd.DataFrame(ground_truth).to_csv(gt_path, index=False)
    return obs_path, gt_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    obs_path, gt_path = build_tables(args.output)
    config = yaml.safe_load((root / "configs/task_utility_final.yaml").read_text(encoding="utf-8"))
    config["data_mode"] = "annotation_proxy"
    config.pop("input_integrity", None)
    config["dataset"]["expected_sequence_counts"] = {
        "train": 1, "val": 1, "test": 1
    }
    config["utility_model"].update(
        {"n_estimators": 20, "max_depth": 5, "min_samples_leaf": 1, "n_jobs": 1}
    )
    config["statistics"]["bootstrap_samples"] = 100
    config["task_utility"]["id_weight_grid"] = [0.0, 0.5]
    config["task_utility"]["semantic_rate_sweep_bps"] = [100, 140, 300]
    config["task_utility"]["primary_rate_bps"] = 140
    config_path = args.output / "fixture_config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    command = [
        sys.executable, str(root / "tools/run_task_utility_experiments.py"),
        "--config", str(config_path),
        "--observations", str(obs_path),
        "--ground-truth", str(gt_path),
        "--output", str(args.output / "run"),
    ]
    subprocess.run(command, check=True)
    subprocess.run(
        [
            sys.executable,
            str(root / "tools/plot_task_utility_results.py"),
            "--experiment", str(args.output / "run"),
            "--output", str(args.output / "run" / "figures"),
        ],
        check=True,
    )
    print(f"Task-utility fixture PASS: {args.output / 'run'}")


if __name__ == "__main__":
    main()
