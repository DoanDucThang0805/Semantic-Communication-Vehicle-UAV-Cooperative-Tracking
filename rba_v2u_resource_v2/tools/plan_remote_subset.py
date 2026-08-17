#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rba_v2u.resource_plan import pair_archives, parse_archive, select_protocol


def main() -> None:
    p = argparse.ArgumentParser(
        description="Create a sequence-level V2U4Real download protocol."
    )
    p.add_argument("--profile", choices=["smoke", "pilot", "full-val-test"],
                   default="pilot")
    p.add_argument("--val-count", type=int)
    p.add_argument("--test-count", type=int)
    p.add_argument("--budget-gib", type=float)
    p.add_argument("--seed", type=int, default=20260728)
    p.add_argument("--repo-id", default="VJiaLi/V2U4Real")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(args.repo_id, files_metadata=True)
    entries = []
    for sibling in info.siblings or []:
        entry = parse_archive(sibling.rfilename, getattr(sibling, "size", 0))
        if entry is not None:
            entries.append(entry)
    inventory = pair_archives(entries)
    selected = select_protocol(
        inventory,
        profile=args.profile,
        seed=args.seed,
        val_count=args.val_count,
        test_count=args.test_count,
        budget_gib=args.budget_gib,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(args.output / "remote_inventory.csv", index=False)
    selected.to_csv(args.output / "protocol_manifest.csv", index=False)
    summary = {
        "repo_id": args.repo_id,
        "profile": args.profile,
        "seed": args.seed,
        "n_sequences": int(len(selected)),
        "by_official_split": selected.official_split.value_counts().to_dict(),
        "by_role": selected.role.value_counts().to_dict(),
        "compressed_gib": float(selected.compressed_gib.sum()),
        "sampling_unit": "complete sequence",
        "scientific_scope": (
            "full official val+test" if args.profile == "full-val-test"
            else "resource-constrained subset; do not compare as full benchmark"
        ),
    }
    (args.output / "CP0_resource_plan.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
