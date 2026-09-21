from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rba_v2u.v2u4real import safe_extract_archive


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-root", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"])
    parser.add_argument("--profile", choices=["ouster-only", "full"],
                        default="ouster-only")
    args = parser.parse_args()
    download_root = Path(args.download_root)
    pattern = f"{args.split}/*.tar.zst" if args.split else "*/*.tar.zst"
    archives = sorted(download_root.glob(pattern))
    if not archives:
        raise FileNotFoundError(f"No archives match {download_root / pattern}")
    for archive in archives:
        print("Extracting", archive)
        report = safe_extract_archive(
            archive,
            Path(args.dataset_root),
            ouster_only=args.profile == "ouster-only",
        )
        print(report)


if __name__ == "__main__":
    main()
