#!/usr/bin/env python3
"""Create non-destructive symlink views for independent agent detectors."""
from __future__ import annotations

import argparse
from pathlib import Path


def link_view(source: Path, target: Path, source_agent: str) -> None:
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Refusing to modify non-empty view: {target}")
    for split in ("train", "val", "test"):
        split_source = source / split
        if not split_source.is_dir():
            continue
        for sequence in sorted(split_source.iterdir()):
            agent = sequence / source_agent
            if not agent.is_dir():
                continue
            destination = target / split / sequence.name
            destination.mkdir(parents=True, exist_ok=True)
            # Rename the selected source to ID 1 so the official loader treats
            # it as ego. The original dataset remains untouched.
            (destination / "1").symlink_to(agent.resolve(), target_is_directory=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    link_view(args.dataset_root, args.output_root / "vehicle_only", "1")
    link_view(args.dataset_root, args.output_root / "uav_only", "2")
    print(args.output_root)


if __name__ == "__main__":
    main()
