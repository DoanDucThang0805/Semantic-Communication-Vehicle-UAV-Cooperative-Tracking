from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rba_v2u.v2u4real import convert_annotations, save_conversion_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--lidar", default="ouster")
    parser.add_argument("--mode", choices=["annotation_proxy"], default="annotation_proxy")
    parser.add_argument("--frame-dt", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--packet-loss", type=float, default=0.0)
    parser.add_argument("--delay-ms", type=float, default=20.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    observations, ground_truth, frame_index = convert_annotations(
        Path(args.dataset_root),
        split=args.split,
        lidar=args.lidar,
        frame_dt=args.frame_dt,
        seed=args.seed,
        default_snr_db=args.snr_db,
        default_p_loss=args.packet_loss,
        default_delay_ms=args.delay_ms,
    )
    observations.to_csv(output / "observations.csv", index=False)
    ground_truth.to_csv(output / "ground_truth.csv", index=False)
    frame_index.to_csv(output / "frame_index.csv", index=False)
    save_conversion_report(
        observations, ground_truth, frame_index, output / "conversion_report.json"
    )
    print(output.resolve())


if __name__ == "__main__":
    main()

