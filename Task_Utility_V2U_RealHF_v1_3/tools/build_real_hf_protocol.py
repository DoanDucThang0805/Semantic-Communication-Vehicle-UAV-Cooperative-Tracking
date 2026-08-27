#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.schema import GT_COLUMNS, OBS_COLUMNS, validate_tables
from rba_v2u.table_io import preferred_table_path, read_table, write_table


def load_pair(observations: Path, ground_truth: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    obs = read_table(
        observations,
        string_columns=("sequence_id", "timestamp", "source_object_id"),
    )
    gt = read_table(
        ground_truth,
        string_columns=("sequence_id", "timestamp", "object_id"),
    )
    return obs, gt


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Build canonical Task-Utility tables for the real Hugging Face V2U4Real protocol. "
            "Official train may only map to train/val roles; official test may only map to test."
        )
    )
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--train-observations", type=Path, required=True)
    p.add_argument("--train-ground-truth", type=Path, required=True)
    p.add_argument("--test-observations", type=Path)
    p.add_argument("--test-ground-truth", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--also-csv", action="store_true")
    args = p.parse_args()

    if bool(args.test_observations) != bool(args.test_ground_truth):
        raise ValueError("Provide both test tables or neither.")

    manifest = pd.read_csv(args.manifest)
    if manifest.sequence_id.duplicated().any():
        raise ValueError("Manifest sequence_id values must be unique.")
    if set(manifest.split_strategy.astype(str)) != {"official-train-test"}:
        raise ValueError("This builder only accepts split_strategy=official-train-test.")
    bad_train = manifest[
        (manifest.official_split == "train") & (~manifest.role.isin(["train", "val"]))
    ]
    bad_test = manifest[(manifest.official_split == "test") & (manifest.role != "test")]
    bad_val = manifest[manifest.official_split == "val"]
    if not bad_train.empty or not bad_test.empty or not bad_val.empty:
        raise ValueError(
            "Protocol invariant violated: official train -> train/val, official test -> test, "
            "official val excluded."
        )

    parts = [load_pair(args.train_observations, args.train_ground_truth)]
    if args.test_observations is not None:
        parts.append(load_pair(args.test_observations, args.test_ground_truth))
    obs = pd.concat([x[0] for x in parts], ignore_index=True)
    gt = pd.concat([x[1] for x in parts], ignore_index=True)

    role_map = manifest.set_index("sequence_id")["role"].astype(str).to_dict()
    selected = set(role_map)
    obs = obs[obs.sequence_id.astype(str).isin(selected)].copy()
    gt = gt[gt.sequence_id.astype(str).isin(selected)].copy()
    present = set(obs.sequence_id.astype(str)) | set(gt.sequence_id.astype(str))
    missing = sorted(selected - present)
    if missing:
        raise ValueError(f"Selected sequences absent from converted tables: {missing[:8]}")

    obs["split"] = obs.sequence_id.astype(str).map(role_map)
    gt["split"] = gt.sequence_id.astype(str).map(role_map)
    obs = obs[OBS_COLUMNS].sort_values(
        ["sequence_id", "frame_id", "agent_id", "sender_track_id"]
    ).reset_index(drop=True)
    gt = gt[GT_COLUMNS].sort_values(
        ["sequence_id", "frame_id", "object_id"]
    ).reset_index(drop=True)
    validate_tables(obs, gt)

    p_out = args.output
    p_out.mkdir(parents=True, exist_ok=True)
    obs_path = preferred_table_path(p_out, "observations")
    gt_path = preferred_table_path(p_out, "ground_truth")
    write_table(obs, obs_path)
    write_table(gt, gt_path)
    if args.also_csv:
        write_table(obs, p_out / "observations.csv.gz")
        write_table(gt, p_out / "ground_truth.csv.gz")

    role_sets = {
        role: sorted(set(manifest.loc[manifest.role == role, "sequence_id"].astype(str)))
        for role in ("train", "val", "test")
    }
    overlaps = {
        "train_val": sorted(set(role_sets["train"]) & set(role_sets["val"])),
        "train_test": sorted(set(role_sets["train"]) & set(role_sets["test"])),
        "val_test": sorted(set(role_sets["val"]) & set(role_sets["test"])),
    }
    test_present = bool(role_sets["test"])
    report = {
        "checkpoint": "R4_CANONICAL_PROTOCOL",
        "pass": not any(overlaps.values()),
        "split_strategy": "official-train-test",
        "hf_revision": str(manifest.hf_revision.iloc[0]),
        "official_val_excluded": True,
        "test_present": test_present,
        "n_observations": int(len(obs)),
        "n_ground_truth": int(len(gt)),
        "sequences_by_role": {k: len(v) for k, v in role_sets.items()},
        "overlap": overlaps,
        "observation_table": obs_path.name,
        "ground_truth_table": gt_path.name,
        "evidence_label": "fresh_official_test_confirmation" if test_present else "development_only",
    }
    (p_out / "R4_protocol_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
