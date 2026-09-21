#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    manifest = pd.read_csv(args.manifest)
    for split, rows in manifest.groupby("official_split"):
        view = args.output_root / split
        view.mkdir(parents=True, exist_ok=True)
        for sequence in sorted(rows.sequence_id.unique()):
            source = args.dataset_root / split / sequence
            if not source.is_dir():
                raise FileNotFoundError(source)
            destination = view / sequence
            if destination.exists():
                if destination.resolve() != source.resolve():
                    raise FileExistsError(destination)
                continue
            destination.symlink_to(source.resolve(), target_is_directory=True)
    print(args.output_root)


if __name__ == "__main__":
    main()
