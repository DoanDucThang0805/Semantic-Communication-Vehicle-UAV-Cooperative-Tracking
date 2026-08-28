#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

# Archive filenames are always "<physical_split>/<sequence>__agent-N.tar.zst",
# where physical_split is the split HF actually stored the archive under (what
# safe_extract_archive used to lay out the extracted tree). A manifest's
# official_split column can legitimately differ from that, e.g. when official
# val sequences are relabeled official_split="test" because official-test
# ships no YAML labels (see tools/remap_val_as_test.py) -- the extracted
# directory tree still lives under the physical "val/<sequence>" path.
ARCHIVE_SPLIT_RE = re.compile(r"^(train|val|test)/")


def physical_split(archive_path: str) -> str:
    match = ARCHIVE_SPLIT_RE.match(str(archive_path))
    if match is None:
        raise ValueError(f"Cannot determine physical split from archive path: {archive_path!r}")
    return match.group(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    manifest = pd.read_csv(args.manifest)
    manifest["_physical_split"] = manifest["archive_agent_1"].map(physical_split)
    for split, rows in manifest.groupby("official_split"):
        view = args.output_root / split
        view.mkdir(parents=True, exist_ok=True)
        for sequence, physical in sorted(
            rows[["sequence_id", "_physical_split"]].drop_duplicates().itertuples(index=False)
        ):
            source = args.dataset_root / physical / sequence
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
