#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

ARCHIVE_RE = re.compile(
    r"^(?P<split>train|val|test)/(?P<sequence>.+)__agent-(?P<agent>[12])\.tar\.zst$"
)


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Audit the real V2U4Real Hugging Face repository without using the "
            "Datasets viewer/load_dataset path."
        )
    )
    p.add_argument("--repo-id", default="VJiaLi/V2U4Real")
    p.add_argument("--revision", default="main")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    info = HfApi().dataset_info(
        args.repo_id, revision=args.revision, files_metadata=True
    )
    resolved_revision = str(getattr(info, "sha", "") or args.revision)
    rows = []
    for sibling in info.siblings or []:
        name = str(sibling.rfilename)
        match = ARCHIVE_RE.match(name)
        if match is None:
            continue
        rows.append(
            {
                "official_split": match.group("split"),
                "sequence_id": match.group("sequence"),
                "agent_id": int(match.group("agent")),
                "remote_path": name,
                "size_bytes": int(getattr(sibling, "size", 0) or 0),
                "hf_revision": resolved_revision,
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        raise RuntimeError(
            "No train/val/test <sequence>__agent-{1,2}.tar.zst archives were found."
        )

    pairs = []
    incomplete = []
    for (split, sequence), group in table.groupby(
        ["official_split", "sequence_id"], sort=True
    ):
        agents = set(group.agent_id.astype(int))
        if agents != {1, 2}:
            incomplete.append(
                {"official_split": split, "sequence_id": sequence, "agents": sorted(agents)}
            )
            continue
        row1 = group[group.agent_id == 1].iloc[0]
        row2 = group[group.agent_id == 2].iloc[0]
        pairs.append(
            {
                "official_split": split,
                "sequence_id": sequence,
                "archive_agent_1": row1.remote_path,
                "archive_agent_2": row2.remote_path,
                "agent_1_bytes": int(row1.size_bytes),
                "agent_2_bytes": int(row2.size_bytes),
                "compressed_bytes": int(row1.size_bytes + row2.size_bytes),
                "hf_revision": resolved_revision,
            }
        )
    pair_table = pd.DataFrame(pairs)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "HF_archive_inventory.csv", index=False)
    pair_table.to_csv(args.output / "HF_sequence_pairs.csv", index=False)

    summary = {
        "checkpoint": "R0_HF_SOURCE_AUDIT",
        "repo_id": args.repo_id,
        "requested_revision": args.revision,
        "resolved_revision": resolved_revision,
        "archive_format": "<split>/<sequence>__agent-{1,2}.tar.zst",
        "n_archives": int(len(table)),
        "n_complete_sequence_pairs": int(len(pair_table)),
        "sequence_pairs_by_split": pair_table.official_split.value_counts().to_dict(),
        "compressed_gib_by_split": {
            str(k): float(v / 2**30)
            for k, v in pair_table.groupby("official_split")["compressed_bytes"].sum().items()
        },
        "incomplete_pairs": incomplete,
        "pass": len(incomplete) == 0 and set(pair_table.official_split) >= {"train", "val", "test"},
        "note": (
            "The public repository is archive/Xet based; use HfApi/hf_hub_download, "
            "not datasets.load_dataset or the Dataset Viewer."
        ),
    }
    (args.output / "R0_hf_source_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if not summary["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
