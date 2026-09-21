from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    patterns = []
    for scene in args.scenes:
        patterns.extend(
            [
                f"{args.split}/{scene}__agent-1.tar.zst",
                f"{args.split}/{scene}__agent-2.tar.zst",
            ]
        )
    path = snapshot_download(
        repo_id="VJiaLi/V2U4Real",
        repo_type="dataset",
        local_dir=str(Path(args.output)),
        allow_patterns=patterns,
    )
    print(path)


if __name__ == "__main__":
    main()

