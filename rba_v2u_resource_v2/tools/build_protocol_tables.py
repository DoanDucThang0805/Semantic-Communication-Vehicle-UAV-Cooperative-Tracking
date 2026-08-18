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
    parser = argparse.ArgumentParser(
        description="Build leakage-safe train/val/test tables from selected sequences."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--val-observations", type=Path, required=True)
    parser.add_argument("--val-ground-truth", type=Path, required=True)
    parser.add_argument("--test-observations", type=Path)
    parser.add_argument("--test-ground-truth", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--also-csv", action="store_true")
    args = parser.parse_args()

    if bool(args.test_observations) != bool(args.test_ground_truth):
        raise ValueError("Provide both test tables or neither.")
    manifest = read_table(
        args.manifest, string_columns=("sequence_id", "official_split", "role")
    )
    if manifest["sequence_id"].duplicated().any():
        raise ValueError("Manifest sequence_id values must be unique.")
    allowed_roles = {"train", "val", "test"}
    unknown = set(manifest["role"]) - allowed_roles
    if unknown:
        raise ValueError(f"Unknown roles in manifest: {sorted(unknown)}")
    strategies = set(manifest.get("split_strategy", pd.Series(["official"])))
    if len(strategies) != 1:
        raise ValueError("Manifest must use exactly one split strategy.")
    split_strategy = next(iter(strategies))
    if split_strategy == "train-val-as-test":
        invalid_development = manifest[
            (manifest.official_split == "train")
            & (~manifest.role.isin(["train", "val"]))
        ]
        invalid_evaluation = manifest[
            (manifest.official_split == "val") & (manifest.role != "test")
        ]
        invalid_source = manifest[
            ~manifest.official_split.isin(["train", "val"])
        ]
        if (
            not invalid_development.empty
            or not invalid_evaluation.empty
            or not invalid_source.empty
        ):
            raise ValueError(
                "Remapped protocol requires official train -> train/val and "
                "official val -> test."
            )
    elif split_strategy == "official":
        invalid_test = manifest[
            (manifest.official_split == "test") & (manifest.role != "test")
        ]
        invalid_val = manifest[
            (manifest.official_split == "val") & (manifest.role == "test")
        ]
        if not invalid_test.empty or not invalid_val.empty:
            raise ValueError(
                "Official test may only be test; official val may only be train/val."
            )
    else:
        raise ValueError(f"Unknown split strategy: {split_strategy}")

    parts = [load_pair(args.val_observations, args.val_ground_truth)]
    if args.test_observations:
        parts.append(load_pair(args.test_observations, args.test_ground_truth))
    observations = pd.concat([part[0] for part in parts], ignore_index=True)
    ground_truth = pd.concat([part[1] for part in parts], ignore_index=True)

    role_map = manifest.set_index("sequence_id")["role"].to_dict()
    observations = observations[observations.sequence_id.isin(role_map)].copy()
    ground_truth = ground_truth[ground_truth.sequence_id.isin(role_map)].copy()
    present = set(observations.sequence_id) | set(ground_truth.sequence_id)
    missing_sequences = sorted(set(role_map) - present)
    if missing_sequences:
        raise ValueError(
            f"Selected sequences absent from converted tables: {missing_sequences[:5]}"
        )
    observations["split"] = observations.sequence_id.map(role_map)
    ground_truth["split"] = ground_truth.sequence_id.map(role_map)
    observations = observations[OBS_COLUMNS].sort_values(
        ["sequence_id", "frame_id", "agent_id", "sender_track_id"]
    )
    ground_truth = ground_truth[GT_COLUMNS].sort_values(
        ["sequence_id", "frame_id", "object_id"]
    )
    validate_tables(observations, ground_truth)

    args.output.mkdir(parents=True, exist_ok=True)
    observation_path = preferred_table_path(args.output, "observations")
    ground_truth_path = preferred_table_path(args.output, "ground_truth")
    write_table(observations, observation_path)
    write_table(ground_truth, ground_truth_path)
    if args.also_csv:
        write_table(observations, args.output / "observations.csv.gz")
        write_table(ground_truth, args.output / "ground_truth.csv.gz")
    role_sets = {
        role: sorted(set(manifest.loc[manifest.role == role, "sequence_id"]))
        for role in sorted(allowed_roles)
    }
    overlaps = {
        f"{a}_{b}": sorted(set(role_sets[a]) & set(role_sets[b]))
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    report = {
        "checkpoint": "CP3_PROTOCOL_TABLES",
        "pass": not any(overlaps.values()),
        "n_observations": int(len(observations)),
        "n_ground_truth": int(len(ground_truth)),
        "observation_table": observation_path.name,
        "ground_truth_table": ground_truth_path.name,
        "sequences_by_role": {key: len(value) for key, value in role_sets.items()},
        "overlap": overlaps,
        "evidence_label": (
            "full_official_val_test"
            if manifest["profile"].eq("full-val-test").all()
            else (
                "train_val_as_test_subset"
                if split_strategy == "train-val-as-test"
                else "selected_sequence_subset"
            )
        ),
        "split_strategy": split_strategy,
    }
    (args.output / "CP3_protocol_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
