#!/usr/bin/env python3
"""Remap R0's HF_sequence_pairs.csv so official-val plays the test role.

The public V2U4Real Hugging Face release ships PCD point clouds for the
official ``test`` split without any YAML vehicle annotations, so it cannot be
audited, converted, or evaluated by this repository's ground-truth pipeline
(``audit_v2u4real.py``/``convert_v2u4real.py`` would fail on it). Official
``val`` is the only labeled held-out split, so it is relabeled to ``test``
here and fed back into ``plan_real_hf_protocol.py`` unmodified: that tool and
``build_real_hf_protocol.py`` only ever look at the ``official_split`` column
values ``train``/``test``, so no other code changes are required.

The original (unlabeled) official-test rows are dropped from the remapped
inventory and written separately for transparency; they must not be used for
anything that needs ground truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inventory", type=Path, required=True,
        help="R0/HF_sequence_pairs.csv (official_split in {train,val,test}).",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    inventory = pd.read_csv(args.inventory)
    required = {
        "official_split", "sequence_id", "archive_agent_1", "archive_agent_2",
        "compressed_bytes", "hf_revision",
    }
    missing = sorted(required - set(inventory.columns))
    if missing:
        raise ValueError(f"Inventory columns missing: {missing}")

    train_rows = inventory[inventory.official_split == "train"].copy()
    val_rows = inventory[inventory.official_split == "val"].copy()
    unlabeled_test_rows = inventory[inventory.official_split == "test"].copy()
    if val_rows.empty:
        raise ValueError("No official-val sequences found to remap as test.")

    val_rows["official_split"] = "test"
    val_rows["remap_note"] = "official-val relabeled as test (official-test has no YAML labels)"
    train_rows["remap_note"] = "unchanged official-train"
    remapped = pd.concat([train_rows, val_rows], ignore_index=True)
    remapped = remapped.sort_values(["official_split", "sequence_id"]).reset_index(drop=True)

    args.output.mkdir(parents=True, exist_ok=True)
    remapped.to_csv(args.output / "HF_sequence_pairs_valAsTest.csv", index=False)
    unlabeled_test_rows.to_csv(args.output / "HF_sequence_pairs_excluded_unlabeled_test.csv", index=False)

    summary = {
        "checkpoint": "REMAP_VAL_AS_TEST",
        "reason": "official-test ships PCD without YAML annotations; cannot be audited/converted/evaluated.",
        "n_train": int(len(train_rows)),
        "n_val_relabeled_as_test": int(len(val_rows)),
        "n_excluded_unlabeled_official_test": int(len(unlabeled_test_rows)),
        "output_inventory": "HF_sequence_pairs_valAsTest.csv",
        "note": (
            "Feed HF_sequence_pairs_valAsTest.csv into plan_real_hf_protocol.py --inventory "
            "unmodified; its official_split column now only contains train/test."
        ),
    }
    (args.output / "REMAP_VAL_AS_TEST.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
