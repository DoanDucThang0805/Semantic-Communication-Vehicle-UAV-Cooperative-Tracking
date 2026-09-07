#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd


def _sample(part: pd.DataFrame, count: int | None, rng: random.Random) -> pd.DataFrame:
    indices = list(part.index)
    rng.shuffle(indices)
    out = part.loc[indices]
    if count is not None:
        out = out.head(max(0, int(count)))
    return out.copy()


def _assign_train_val_roles(part: pd.DataFrame, validation_fraction: float) -> pd.DataFrame:
    out = part.copy().reset_index(drop=True)
    n = len(out)
    if n == 0:
        return out
    if n == 1:
        out["role"] = "train"
        return out
    n_val = max(1, int(round(n * float(validation_fraction))))
    n_val = min(n - 1, n_val)
    out["role"] = "train"
    out.loc[out.index[-n_val:], "role"] = "val"
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Create a leakage-safe protocol for the real Hugging Face V2U4Real data. "
            "Official train is split by complete sequence into train/validation; "
            "official test is reserved for confirmation. Official val is excluded "
            "because it has already been opened in the preceding study."
        )
    )
    p.add_argument("--inventory", type=Path, required=True,
                   help="R0/HF_sequence_pairs.csv")
    p.add_argument("--stage", choices=["development", "pilot-confirmation", "full-confirmation"],
                   default="development")
    p.add_argument("--train-count", type=int)
    p.add_argument("--test-count", type=int)
    p.add_argument("--validation-fraction", type=float, default=0.25)
    p.add_argument("--budget-gib", type=float)
    p.add_argument("--seed", type=int, default=20260728)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    if not 0.05 <= args.validation_fraction <= 0.5:
        raise ValueError("validation-fraction must be in [0.05, 0.5].")
    inventory = pd.read_csv(args.inventory)
    required = {
        "official_split", "sequence_id", "archive_agent_1", "archive_agent_2",
        "compressed_bytes", "hf_revision",
    }
    missing = sorted(required - set(inventory.columns))
    if missing:
        raise ValueError(f"Inventory columns missing: {missing}")
    revisions = set(inventory.hf_revision.astype(str))
    if len(revisions) != 1:
        raise ValueError("Inventory must be pinned to exactly one Hugging Face revision.")

    rng = random.Random(args.seed)
    train_all = inventory[inventory.official_split == "train"].copy()
    test_all = inventory[inventory.official_split == "test"].copy()
    if train_all.empty or test_all.empty:
        raise ValueError("Real-HF protocol requires both official train and official test pairs.")

    if args.stage == "development":
        train_count = args.train_count if args.train_count is not None else min(12, len(train_all))
        test_count = 0
    elif args.stage == "pilot-confirmation":
        train_count = args.train_count if args.train_count is not None else min(12, len(train_all))
        test_count = args.test_count if args.test_count is not None else min(4, len(test_all))
    else:
        train_count = args.train_count  # None means all
        test_count = args.test_count    # None means all

    train_sel = _sample(train_all, train_count, rng)
    train_sel = _assign_train_val_roles(train_sel, args.validation_fraction)
    test_sel = _sample(test_all, test_count, rng) if test_count != 0 else test_all.head(0).copy()
    if not test_sel.empty:
        test_sel["role"] = "test"
    selected = pd.concat([train_sel, test_sel], ignore_index=True)

    if args.budget_gib is not None:
        budget = int(float(args.budget_gib) * 2**30)
        keep = []
        used = 0
        # Keep complete sequence pairs only. Preserve at least one train and one val.
        anchors = []
        for role in ("train", "val", "test"):
            part = selected[selected.role == role]
            if not part.empty:
                anchors.append(part.index[0])
        order = anchors + [i for i in selected.index if i not in set(anchors)]
        for idx in order:
            size = int(selected.loc[idx, "compressed_bytes"])
            if used + size <= budget or not keep:
                keep.append(idx)
                used += size
        selected = selected.loc[sorted(set(keep))].copy().reset_index(drop=True)
        if selected[selected.role == "train"].empty or selected[selected.role == "val"].empty:
            raise ValueError("Budget removed train/validation support; raise --budget-gib.")

    selected["selection_seed"] = int(args.seed)
    selected["protocol_stage"] = args.stage
    selected["split_strategy"] = "official-train-test"
    selected["compressed_gib"] = selected.compressed_bytes / 2**30
    selected = selected.sort_values(["official_split", "role", "sequence_id"]).reset_index(drop=True)

    args.output.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output / "protocol_manifest.csv", index=False)
    summary = {
        "checkpoint": "R1_PROTOCOL_PLAN",
        "stage": args.stage,
        "seed": int(args.seed),
        "hf_revision": next(iter(revisions)),
        "n_sequences": int(len(selected)),
        "by_official_split": selected.official_split.value_counts().to_dict(),
        "by_role": selected.role.value_counts().to_dict(),
        "compressed_gib": float(selected.compressed_gib.sum()),
        "official_val_excluded": True,
        "reason_official_val_excluded": (
            "The preceding D1/D2 study already opened official validation sequences; "
            "they are not reused as fresh confirmation data."
        ),
        "test_opening_policy": (
            "development stage contains no official-test sequence; only open test after method lock"
        ),
        "pass": (
            not selected[selected.role == "train"].empty
            and not selected[selected.role == "val"].empty
            and (args.stage == "development" or not selected[selected.role == "test"].empty)
        ),
    }
    (args.output / "R1_protocol_plan.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if not summary["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
