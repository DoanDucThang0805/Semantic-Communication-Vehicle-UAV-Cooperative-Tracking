#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.experiment import run_experiment
from rba_v2u.table_io import read_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--data-mode",
        choices=["annotation_proxy", "detector_export"],
        required=True,
        help="Explicit evidence level; prevents proxy results being mislabeled.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching CP4/CP5 and completed per-policy CP6 files.",
    )
    parser.add_argument(
        "--evidence-profile",
        choices=["unspecified", "smoke", "pilot", "full-val-test"],
        default="unspecified",
    )
    parser.add_argument(
        "--split-strategy",
        choices=["official", "train-val-as-test"],
        default="official",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg["data_mode"] = args.data_mode
    cfg["evidence_profile"] = args.evidence_profile
    cfg["split_strategy"] = args.split_strategy
    gates = run_experiment(
        read_table(
            args.observations,
            string_columns=("sequence_id", "timestamp", "source_object_id"),
        ),
        read_table(
            args.ground_truth,
            string_columns=("sequence_id", "timestamp", "object_id"),
        ),
        cfg,
        args.output,
        resume=args.resume,
    )
    print(yaml.safe_dump(gates, sort_keys=False))


if __name__ == "__main__":
    main()
