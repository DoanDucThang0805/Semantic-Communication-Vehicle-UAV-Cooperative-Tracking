#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.experiment import replay_policy
from rba_v2u.table_io import read_table
from rba_v2u.tracking_evaluation import TrackingEvalConfig, evaluate_tracking


DEFAULT_POLICIES = [
    "no_coop",
    "all",
    "periodic_3",
    "random_30",
    "uncertainty",
    "innovation",
    "learned",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export policy trajectories and run V2U4Real/AB3DMOT metrics."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policies", nargs="+", choices=DEFAULT_POLICIES, default=DEFAULT_POLICIES)
    parser.add_argument(
        "--force-replay",
        action="store_true",
        help="Regenerate trajectory tables even when cached Parquet files exist.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    observations = read_table(
        args.observations,
        string_columns=("sequence_id", "timestamp", "source_object_id"),
    )
    ground_truth = read_table(
        args.ground_truth,
        string_columns=("sequence_id", "timestamp", "object_id"),
    )
    test_observations = observations[observations["split"] == "test"].copy()
    test_ground_truth = ground_truth[ground_truth["split"] == "test"].copy()
    if test_observations.empty or test_ground_truth.empty:
        raise ValueError("Tracking evaluation requires non-empty split=test tables.")

    bundle = joblib.load(args.model)
    model = bundle["model"]
    learned_threshold = float(bundle["report"]["learned_threshold"])
    codec = ObjectSemanticCodec(CodecConfig(**cfg["codec"]))

    tracking_cfg_raw = cfg.get("tracking_evaluation", {})
    range_xy = tracking_cfg_raw.get(
        "evaluation_range_xy", cfg.get("dataset", {}).get("evaluation_range_xy")
    )
    tracking_cfg = TrackingEvalConfig(
        gt_classes=tuple(tracking_cfg_raw.get("gt_classes", ["car", "truck"])),
        prediction_classes=tuple(
            tracking_cfg_raw.get("prediction_classes", ["vehicle", "car", "truck"])
        ),
        min_iou=float(tracking_cfg_raw.get("min_iou", 0.25)),
        recall_sample_points=int(tracking_cfg_raw.get("recall_sample_points", 41)),
        evaluation_range_xy=tuple(range_xy) if range_xy is not None else None,
    )

    trajectory_dir = args.output / "trajectories"
    curve_dir = args.output / "recall_curves"
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    curve_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    replay_summaries: list[dict] = []
    for policy in args.policies:
        trajectory_path = trajectory_dir / f"{policy}.parquet"
        if trajectory_path.exists() and not args.force_replay:
            tracks = pd.read_parquet(trajectory_path)
            replay_summary = {"policy": policy, "trajectory_cache_used": True}
        else:
            replay_summary, tracks = replay_policy(
                policy,
                test_observations,
                test_ground_truth,
                cfg,
                codec,
                model,
                learned_threshold,
                collect_tracks=True,
            )
            tracks.to_parquet(trajectory_path, index=False)
            replay_summary = {**replay_summary, "trajectory_cache_used": False}
        summary, curve = evaluate_tracking(tracks, test_ground_truth, tracking_cfg)
        summaries.append({"policy": policy, **summary})
        replay_summaries.append(replay_summary)
        curve.insert(0, "policy", policy)
        curve.to_csv(curve_dir / f"{policy}.csv", index=False)

    metrics = pd.DataFrame(summaries)
    metrics.to_csv(args.output / "CP7_tracking_metrics.csv", index=False)
    pd.DataFrame(replay_summaries).to_csv(
        args.output / "CP7_tracking_replay_summary.csv", index=False
    )
    report = {
        "checkpoint": "CP7_V2U4REAL_AB3DMOT_TRACKING",
        "protocol": "official-train -> train/validation; official-val -> test",
        "evaluation_split": "test (official-val)",
        "evaluator": "in-repository reproduction of AB3DMOT KITTI-3DMOT metrics",
        "metric_definition": {
            "matching": (
                "Hungarian assignment on oriented 3D IoU; pairs below the "
                "minimum IoU are invalidated before assignment"
            ),
            "minimum_3d_iou": tracking_cfg.min_iou,
            "trajectory_score": "mean detector confidence over predicted trajectory",
            "recall_sample_points": tracking_cfg.recall_sample_points,
            "averaged_points_excluding_zero": tracking_cfg.recall_sample_points - 1,
            "gt_classes": list(tracking_cfg.gt_classes),
            "prediction_classes": list(tracking_cfg.prediction_classes),
            "evaluation_range_xy": tracking_cfg.evaluation_range_xy,
        },
        "sources": {
            "AB3DMOT": "https://github.com/xinshuoweng/AB3DMOT",
            "V2U4Real": "https://github.com/VjiaLi/V2U4Real",
        },
        "input_sha256": {
            "config": _sha256(args.config),
            "observations": _sha256(args.observations),
            "ground_truth": _sha256(args.ground_truth),
            "utility_model": _sha256(args.model),
        },
        "n_test_sequences": int(test_ground_truth["sequence_id"].nunique()),
        "n_test_frames": int(test_ground_truth[["sequence_id", "frame_id"]].drop_duplicates().shape[0]),
        "official_v2u4real_adapter_available": False,
        "comparability_note": (
            "Metric formulas follow public AB3DMOT. V2U4Real did not publish its "
            "dataset adapter/evaluator, so exact numerical identity with its table "
            "cannot be independently guaranteed."
        ),
    }
    (args.output / "CP7_tracking_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
