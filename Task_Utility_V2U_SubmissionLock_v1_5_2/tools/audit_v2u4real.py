from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rba_v2u.v2u4real import audit_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--lidar", default="ouster")
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-pair-rate", type=float, default=0.95)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    table, summary = audit_dataset(
        Path(args.dataset_root), args.split, args.lidar
    )
    table.to_csv(output / "sequence_audit.csv", index=False)
    passed = (
        summary["n_sequences"] > 0
        and summary["global_pair_rate"] >= args.minimum_pair_rate
        and summary["missing_pcd_for_yaml"] == 0
        and summary["missing_yaml_for_pcd"] == 0
        and summary["duplicate_ids_within_frame"] == 0
        and summary["invalid_yaml_files"] == 0
        and summary["invalid_object_records"] == 0
    )
    summary["checkpoint"] = "CP1_DATA_AUDIT"
    summary["pass"] = bool(passed)
    (output / "checkpoint.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

