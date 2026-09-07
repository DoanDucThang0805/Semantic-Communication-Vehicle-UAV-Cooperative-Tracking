#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def object_box(x: float, y: float) -> dict:
    return {
        "location": [x, y, 0.8],
        "center": [0.0, 0.0, 0.0],
        "extent": [4.2, 1.8, 1.6],
        "angle": [0.0, 0.0, 0.0],
        "obj_type": "car",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    for sequence_index in range(3):
        sequence = f"fixture_{sequence_index:02d}"
        for frame in range(8):
            timestamp = f"{frame / 10:.3f}"
            a = object_box(8.0 + frame * 0.5, sequence_index * 2.0)
            b = object_box(18.0 + frame * 0.3, -4.0 + sequence_index)
            for agent in (1, 2):
                folder = args.output / "val" / sequence / str(agent) / "yaml" / "ouster"
                folder.mkdir(parents=True, exist_ok=True)
                content = {
                    "lidar_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "vehicles": {"A": a} if agent == 1 else {"A": a, "B": b},
                }
                (folder / f"{timestamp}.yaml").write_text(
                    yaml.safe_dump(content, sort_keys=False), encoding="utf-8"
                )
    print(args.output)


if __name__ == "__main__":
    main()
