#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--inputs",
        type=Path,
        nargs=3,
        metavar=("TRAIN_DIR", "VAL_DIR", "TEST_DIR"),
        required=True,
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    observations = []
    ground_truth = []
    for expected, folder in zip(("train", "val", "test"), args.inputs):
        obs = pd.read_csv(folder / "observations.csv", dtype={"source_object_id": str})
        gt = pd.read_csv(folder / "ground_truth.csv", dtype={"object_id": str})
        if set(obs["split"]) != {expected} or set(gt["split"]) != {expected}:
            raise ValueError(f"{folder} does not contain only split={expected}")
        observations.append(obs)
        ground_truth.append(gt)
    pd.concat(observations, ignore_index=True).to_csv(
        args.output / "observations.csv", index=False
    )
    pd.concat(ground_truth, ignore_index=True).to_csv(
        args.output / "ground_truth.csv", index=False
    )
    print(args.output)


if __name__ == "__main__":
    main()
