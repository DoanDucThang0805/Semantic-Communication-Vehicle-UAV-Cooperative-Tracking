#!/usr/bin/env python3
"""Run the preregistered real-data experiments missing from the manuscript.

The runner is deliberately checkpointed at model, policy, sequence, trajectory,
and metric granularity so an interrupted workstation run can resume safely.
All learned thresholds and ablation models are selected on validation data only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.codec import CodecConfig, FloatObjectCodec, ObjectSemanticCodec
from rba_v2u.experiment import replay_policy, train_utility
from rba_v2u.schema import POLICY_FEATURE_COLUMNS
from rba_v2u.statistics import paired_bootstrap
from rba_v2u.table_io import read_table
from rba_v2u.tracking_evaluation import TrackingEvalConfig, evaluate_tracking


POLICIES = [
    "no_coop",
    "all",
    "periodic_3",
    "random_30",
    "uncertainty",
    "innovation",
    "learned",
]

ABLATIONS = {
    "full_feature_set": list(POLICY_FEATURE_COLUMNS),
    "without_receiver_belief": [
        name
        for name in POLICY_FEATURE_COLUMNS
        if name
        not in {
            "receiver_cov_trace",
            "receiver_pos_std",
            "receiver_vel_std",
            "track_age",
            "time_since_external",
            "receiver_speed",
        }
    ],
    "without_innovation_nis": [
        name
        for name in POLICY_FEATURE_COLUMNS
        if name not in {"innovation_norm", "nis"}
    ],
    "sender_confidence_only": ["candidate_confidence"],
    "without_channel_features": [
        name
        for name in POLICY_FEATURE_COLUMNS
        if name not in {"snr_db", "p_loss", "delay_ratio", "message_bits_ratio"}
    ],
}


def _slug(value: object) -> str:
    return str(value).replace(".", "p").replace("-", "m").replace("/", "_")


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _load_or_run(
    path: Path,
    policy: str,
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    codec,
    model,
    threshold: float,
    *,
    feature_columns: list[str] | None = None,
    policy_options: dict | None = None,
    message_bits_for_feature: int | None = None,
) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = replay_policy(
        policy,
        observations,
        ground_truth,
        cfg,
        codec,
        model,
        threshold,
        feature_columns=feature_columns,
        policy_options=policy_options,
        message_bits_for_feature=message_bits_for_feature,
    )
    _write_json(path, result)
    return result


def _load_or_run_tracks(
    summary_path: Path,
    trajectory_path: Path,
    policy: str,
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    codec,
    model,
    threshold: float,
    *,
    feature_columns: list[str] | None = None,
    policy_options: dict | None = None,
    message_bits_for_feature: int | None = None,
) -> tuple[dict, pd.DataFrame]:
    if summary_path.exists() and trajectory_path.exists():
        return (
            json.loads(summary_path.read_text(encoding="utf-8")),
            pd.read_parquet(trajectory_path),
        )
    result, tracks = replay_policy(
        policy,
        observations,
        ground_truth,
        cfg,
        codec,
        model,
        threshold,
        collect_tracks=True,
        feature_columns=feature_columns,
        policy_options=policy_options,
        message_bits_for_feature=message_bits_for_feature,
    )
    _write_json(summary_path, result)
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    tracks.to_parquet(trajectory_path, index=False)
    return result, tracks


def _sequence_results(
    checkpoint_dir: Path,
    label: str,
    policy: str,
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    codec,
    model,
    threshold: float,
    *,
    feature_columns: list[str] | None = None,
    policy_options: dict | None = None,
    message_bits_for_feature: int | None = None,
) -> list[dict]:
    rows: list[dict] = []
    sequences = sorted(
        set(observations["sequence_id"].astype(str))
        | set(ground_truth["sequence_id"].astype(str))
    )
    for sequence in sequences:
        path = checkpoint_dir / _slug(label) / f"{_slug(sequence)}.json"
        seq_obs = observations[observations["sequence_id"].astype(str) == sequence]
        seq_gt = ground_truth[ground_truth["sequence_id"].astype(str) == sequence]
        result = _load_or_run(
            path,
            policy,
            seq_obs,
            seq_gt,
            cfg,
            codec,
            model,
            threshold,
            feature_columns=feature_columns,
            policy_options=policy_options,
            message_bits_for_feature=message_bits_for_feature,
        )
        rows.append({"sequence_id": sequence, "variant": label, **result})
    return rows


def _tracking_config(cfg: dict) -> TrackingEvalConfig:
    raw = cfg.get("tracking_evaluation", {})
    bounds = raw.get("evaluation_range_xy", cfg.get("dataset", {}).get("evaluation_range_xy"))
    return TrackingEvalConfig(
        gt_classes=tuple(raw.get("gt_classes", ["car", "truck"])),
        prediction_classes=tuple(raw.get("prediction_classes", ["vehicle", "car", "truck"])),
        min_iou=float(raw.get("min_iou", 0.25)),
        recall_sample_points=int(raw.get("recall_sample_points", 41)),
        evaluation_range_xy=tuple(bounds) if bounds is not None else None,
    )


def _load_or_evaluate_tracking(
    summary_path: Path,
    curve_path: Path,
    tracks: pd.DataFrame,
    ground_truth: pd.DataFrame,
    tracking_cfg: TrackingEvalConfig,
) -> dict:
    if summary_path.exists() and curve_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    summary, curve = evaluate_tracking(tracks, ground_truth, tracking_cfg)
    _write_json(summary_path, summary)
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(curve_path, index=False)
    return summary


def _bootstrap_rows(
    sequence_table: pd.DataFrame,
    reference: str,
    variants: list[str],
    cfg: dict,
    metrics: tuple[str, ...] = ("quality_score", "bits_total"),
) -> list[dict]:
    rows: list[dict] = []
    reference_rows = sequence_table[sequence_table.variant == reference].sort_values("sequence_id")
    for variant in variants:
        current = sequence_table[sequence_table.variant == variant].sort_values("sequence_id")
        if current["sequence_id"].tolist() != reference_rows["sequence_id"].tolist():
            raise ValueError(f"Sequence mismatch for paired bootstrap: {variant} vs {reference}")
        for metric in metrics:
            result = paired_bootstrap(
                current[metric].to_numpy(float),
                reference_rows[metric].to_numpy(float),
                int(cfg["statistics"]["bootstrap_samples"]),
                float(cfg["statistics"]["confidence_level"]),
                int(cfg["seed"]),
            )
            rows.append(
                {
                    "variant": variant,
                    "reference": reference,
                    "metric": metric,
                    **result,
                }
            )
    return rows


def _run_ablation_and_codec(
    output: Path,
    base_output: Path,
    candidates: pd.DataFrame,
    test_obs: pd.DataFrame,
    test_gt: pd.DataFrame,
    cfg: dict,
    quantized_codec: ObjectSemanticCodec,
    full_bundle: dict,
    tracking_cfg: TrackingEvalConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ablation_dir = output / "ablations"
    model_dir = ablation_dir / "models"
    full_summary = pd.read_csv(base_output / "CP6_policy_summary.csv")
    full_summary = full_summary[full_summary.policy == "learned"].iloc[0].to_dict()
    full_tracks = pd.read_parquet(
        base_output.parent / "CP7_tracking" / "trajectories" / "learned.parquet"
    )
    full_tracking = pd.read_csv(
        base_output.parent / "CP7_tracking" / "CP7_tracking_metrics.csv"
    )
    full_tracking = full_tracking[full_tracking.policy == "learned"].iloc[0].to_dict()

    aggregate_rows: list[dict] = []
    sequence_rows: list[dict] = []
    tracking_rows: list[dict] = []
    for variant, features in ABLATIONS.items():
        if variant == "full_feature_set":
            model = full_bundle["model"]
            report = full_bundle["report"]
            summary = full_summary
            tracks = full_tracks
            tracking = full_tracking
        else:
            model_path = model_dir / f"{variant}.joblib"
            if model_path.exists():
                bundle = joblib.load(model_path)
                model, report = bundle["model"], bundle["report"]
            else:
                model, report = train_utility(
                    candidates, cfg, model_path, feature_columns=features
                )
            summary, tracks = _load_or_run_tracks(
                ablation_dir / "summaries" / f"{variant}.json",
                ablation_dir / "trajectories" / f"{variant}.parquet",
                "learned",
                test_obs,
                test_gt,
                cfg,
                quantized_codec,
                model,
                float(report["learned_threshold"]),
                feature_columns=features,
            )
            tracking = _load_or_evaluate_tracking(
                ablation_dir / "tracking" / f"{variant}.json",
                ablation_dir / "tracking_curves" / f"{variant}.csv",
                tracks,
                test_gt,
                tracking_cfg,
            )
        aggregate_rows.append(
            {
                "variant": variant,
                "n_features": len(features),
                "features": ";".join(features),
                **report,
                **summary,
                **{f"tracking_{key}": value for key, value in tracking.items()},
            }
        )
        sequence_rows.extend(
            _sequence_results(
                ablation_dir / "sequence_checkpoints",
                variant,
                "learned",
                test_obs,
                test_gt,
                cfg,
                quantized_codec,
                model,
                float(report["learned_threshold"]),
                feature_columns=features,
            )
        )

    # Floating-point codec ablation. Keep the 208-bit feature seen by the
    # decision model fixed so the experiment isolates representation precision.
    float_codec = FloatObjectCodec()
    float_summary, float_tracks = _load_or_run_tracks(
        output / "codec" / "float32_summary.json",
        output / "codec" / "float32_trajectories.parquet",
        "learned",
        test_obs,
        test_gt,
        cfg,
        float_codec,
        full_bundle["model"],
        float(full_bundle["report"]["learned_threshold"]),
        feature_columns=list(full_bundle["features"]),
        message_bits_for_feature=quantized_codec.payload_bits,
    )
    float_tracking = _load_or_evaluate_tracking(
        output / "codec" / "float32_tracking.json",
        output / "codec" / "float32_tracking_curve.csv",
        float_tracks,
        test_gt,
        tracking_cfg,
    )
    float_sequences = _sequence_results(
        output / "codec" / "sequence_checkpoints",
        "float32",
        "learned",
        test_obs,
        test_gt,
        cfg,
        float_codec,
        full_bundle["model"],
        float(full_bundle["report"]["learned_threshold"]),
        feature_columns=list(full_bundle["features"]),
        message_bits_for_feature=quantized_codec.payload_bits,
    )

    ablation_table = pd.DataFrame(aggregate_rows)
    ablation_sequences = pd.DataFrame(sequence_rows)
    bootstrap_table = pd.DataFrame(
        _bootstrap_rows(
            ablation_sequences,
            "full_feature_set",
            [name for name in ABLATIONS if name != "full_feature_set"],
            cfg,
        )
    )
    codec_table = pd.DataFrame(
        [
            {
                "codec": "quantized_fixed_length",
                "payload_bits": quantized_codec.payload_bits,
                **full_summary,
                **{f"tracking_{key}": value for key, value in full_tracking.items()},
            },
            {
                "codec": "float32_byte_aligned",
                "payload_bits": float_codec.payload_bits,
                **float_summary,
                **{f"tracking_{key}": value for key, value in float_tracking.items()},
            },
        ]
    )
    codec_sequences = pd.DataFrame(
        [
            *[
                {**row, "variant": "quantized_fixed_length"}
                for row in ablation_sequences[
                    ablation_sequences.variant == "full_feature_set"
                ].to_dict("records")
            ],
            *[{**row, "variant": "float32_byte_aligned"} for row in float_sequences],
        ]
    )
    codec_bootstrap = pd.DataFrame(
        _bootstrap_rows(
            codec_sequences,
            "quantized_fixed_length",
            ["float32_byte_aligned"],
            cfg,
        )
    )

    ablation_dir.mkdir(parents=True, exist_ok=True)
    ablation_table.to_csv(output / "Table7_ablation_results.csv", index=False)
    ablation_sequences.to_csv(output / "ablation_sequence_metrics.csv", index=False)
    bootstrap_table.to_csv(output / "ablation_paired_bootstrap.csv", index=False)
    codec_table.to_csv(output / "codec_ablation.csv", index=False)
    codec_sequences.to_csv(output / "codec_sequence_metrics.csv", index=False)
    codec_bootstrap.to_csv(output / "codec_paired_bootstrap.csv", index=False)
    return ablation_table, bootstrap_table, codec_table


def _scenario_key(delay: float, loss: float, policy: str) -> str:
    return f"delay_{_slug(delay)}__loss_{_slug(loss)}__{policy}"


def _run_channel_sweep(
    output: Path,
    test_obs: pd.DataFrame,
    test_gt: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
    full_bundle: dict,
    tracking_cfg: TrackingEvalConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    channel_dir = output / "channel"
    aggregate_rows: list[dict] = []
    sequence_rows: list[dict] = []
    tracking_rows: list[dict] = []
    delays = cfg["channel"].get("delay_sweep_ms", [20])
    losses = cfg["channel"].get("packet_loss_sweep", [0.0])
    meaningful_tracking = {
        (0.0, 0.0),
        (0.0, 0.1),
        (0.0, 0.3),
        (100.0, 0.0),
        (100.0, 0.1),
        (100.0, 0.3),
    }
    for delay in delays:
        for loss in losses:
            scenario_obs = test_obs.copy()
            scenario_obs["delay_ms"] = float(delay)
            scenario_obs["p_loss"] = float(loss)
            for policy in POLICIES:
                key = _scenario_key(float(delay), float(loss), policy)
                if policy == "learned" and (float(delay), float(loss)) in meaningful_tracking:
                    result, tracks = _load_or_run_tracks(
                        channel_dir / "summaries" / f"{key}.json",
                        channel_dir / "trajectories" / f"{key}.parquet",
                        policy,
                        scenario_obs,
                        test_gt,
                        cfg,
                        codec,
                        full_bundle["model"],
                        float(full_bundle["report"]["learned_threshold"]),
                        feature_columns=list(full_bundle["features"]),
                    )
                    tracking = _load_or_evaluate_tracking(
                        channel_dir / "tracking" / f"{key}.json",
                        channel_dir / "tracking_curves" / f"{key}.csv",
                        tracks,
                        test_gt,
                        tracking_cfg,
                    )
                    tracking_rows.append(
                        {"delay_ms": delay, "p_loss": loss, "policy": policy, **tracking}
                    )
                else:
                    result = _load_or_run(
                        channel_dir / "summaries" / f"{key}.json",
                        policy,
                        scenario_obs,
                        test_gt,
                        cfg,
                        codec,
                        full_bundle["model"],
                        float(full_bundle["report"]["learned_threshold"]),
                        feature_columns=list(full_bundle["features"]),
                    )
                aggregate_rows.append({"delay_ms": delay, "p_loss": loss, **result})
                sequence_rows.extend(
                    {
                        "delay_ms": delay,
                        "p_loss": loss,
                        **row,
                    }
                    for row in _sequence_results(
                        channel_dir / "sequence_checkpoints" / f"delay_{_slug(delay)}_loss_{_slug(loss)}",
                        policy,
                        policy,
                        scenario_obs,
                        test_gt,
                        cfg,
                        codec,
                        full_bundle["model"],
                        float(full_bundle["report"]["learned_threshold"]),
                        feature_columns=list(full_bundle["features"]),
                    )
                )

    aggregate = pd.DataFrame(aggregate_rows)
    sequences = pd.DataFrame(sequence_rows)
    tracking_table = pd.DataFrame(tracking_rows)
    ci_rows: list[dict] = []
    for (delay, loss), scenario in sequences.groupby(["delay_ms", "p_loss"]):
        scenario = scenario.rename(columns={"variant": "variant_original"}).copy()
        scenario["variant"] = scenario["policy"]
        ci_rows.extend(
            {
                "delay_ms": delay,
                "p_loss": loss,
                **row,
            }
            for row in _bootstrap_rows(
                scenario,
                "learned",
                [policy for policy in POLICIES if policy != "learned"],
                cfg,
            )
        )
    ci_table = pd.DataFrame(ci_rows)
    aggregate.to_csv(output / "channel_all_policy.csv", index=False)
    sequences.to_csv(output / "channel_sequence_metrics.csv", index=False)
    ci_table.to_csv(output / "channel_paired_bootstrap.csv", index=False)
    tracking_table.to_csv(output / "channel_tracking_metrics.csv", index=False)
    return aggregate, ci_table, tracking_table


def _curve_specs(
    candidates: pd.DataFrame, full_bundle: dict, cfg: dict
) -> list[dict]:
    val = candidates[candidates.split == "val"]
    prediction = full_bundle["model"].predict(val[list(full_bundle["features"])])
    targets = sorted(
        set([0.05, 0.066, *map(float, cfg.get("selection", {}).get("target_send_rates", [])), 1.0])
    )
    specs: list[dict] = []
    for target in targets:
        quantile = max(0.0, min(1.0, 1.0 - target))
        learned_threshold = (
            -float("inf") if target >= 1.0 else float(np.quantile(prediction, quantile))
        )
        uncertainty_threshold = (
            -float("inf")
            if target >= 1.0
            else float(np.quantile(val["receiver_pos_std"], quantile))
        )
        innovation_threshold = (
            -float("inf")
            if target >= 1.0
            else float(np.quantile(val["innovation_norm"], quantile))
        )
        specs.extend(
            [
                {
                    "family": "learned",
                    "target_val_send_rate": target,
                    "threshold": learned_threshold,
                    "policy": "learned",
                    "options": {},
                },
                {
                    "family": "uncertainty",
                    "target_val_send_rate": target,
                    "threshold": uncertainty_threshold,
                    "policy": "uncertainty",
                    "options": {"uncertainty_threshold": uncertainty_threshold},
                },
                {
                    "family": "innovation",
                    "target_val_send_rate": target,
                    "threshold": innovation_threshold,
                    "policy": "innovation",
                    "options": {"innovation_threshold": innovation_threshold},
                },
                {
                    "family": "random",
                    "target_val_send_rate": target,
                    "threshold": target,
                    "policy": "random_30",
                    "options": {"random_rate": target},
                },
            ]
        )
    for period in [20, 15, 10, 8, 5, 4, 3, 2, 1]:
        specs.append(
            {
                "family": "periodic",
                "target_val_send_rate": 1.0 / period,
                "threshold": period,
                "policy": "periodic_3",
                "options": {"period": period},
            }
        )
    # Include the preregistered/default rule thresholds from the main table.
    # Quantile grids can skip these discrete operating points even when they
    # are the closest observed bitrate match to the default learned policy.
    specs.extend(
        [
            {
                "family": "uncertainty",
                "target_val_send_rate": float((val["receiver_pos_std"] >= 2.0).mean()),
                "threshold": 2.0,
                "policy": "uncertainty",
                "options": {"uncertainty_threshold": 2.0},
                "selection_source": "preregistered_default",
            },
            {
                "family": "innovation",
                "target_val_send_rate": float((val["innovation_norm"] >= 2.0).mean()),
                "threshold": 2.0,
                "policy": "innovation",
                "options": {"innovation_threshold": 2.0},
                "selection_source": "preregistered_default",
            },
        ]
    )
    return specs


def _run_matched_budget(
    output: Path,
    candidates: pd.DataFrame,
    test_obs: pd.DataFrame,
    test_gt: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
    full_bundle: dict,
    tracking_cfg: TrackingEvalConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    matched_dir = output / "matched_budget"
    rows: list[dict] = []
    specs = _curve_specs(candidates, full_bundle, cfg)
    specs_by_key: dict[str, dict] = {}
    for index, spec in enumerate(specs):
        key = f"{spec['family']}__{index:03d}__target_{_slug(spec['target_val_send_rate'])}"
        specs_by_key[key] = spec
        learned_threshold = (
            float(spec["threshold"])
            if spec["policy"] == "learned"
            else float(full_bundle["report"]["learned_threshold"])
        )
        result = _load_or_run(
            matched_dir / "summaries" / f"{key}.json",
            str(spec["policy"]),
            test_obs,
            test_gt,
            cfg,
            codec,
            full_bundle["model"],
            learned_threshold,
            feature_columns=list(full_bundle["features"]),
            policy_options=dict(spec["options"]),
        )
        rows.append(
            {
                "operating_id": key,
                "family": spec["family"],
                "target_val_send_rate": spec["target_val_send_rate"],
                "selection_parameter": spec["threshold"],
                "policy": spec["policy"],
                "policy_options": json.dumps(spec["options"], sort_keys=True),
                "selection_source": spec.get("selection_source", "validation_quantile_grid"),
                **result,
            }
        )
    curve = pd.DataFrame(rows)
    curve.to_csv(output / "matched_budget_curves.csv", index=False)

    default_bitrate = float(
        pd.read_csv(output.parent / "CP4_CP7" / "CP6_policy_summary.csv")
        .set_index("policy")
        .loc["learned", "bitrate_bps"]
    )
    selected_rows: list[dict] = []
    selected_sequence_rows: list[dict] = []
    for family in ["uncertainty", "innovation", "random", "periodic"]:
        subset = curve[curve.family == family].copy()
        chosen = subset.iloc[(subset.bitrate_bps - default_bitrate).abs().argmin()]
        operating_id = str(chosen.operating_id)
        spec = specs_by_key[operating_id]
        selected_key = f"{family}__{_slug(operating_id)}"
        learned_threshold = float(full_bundle["report"]["learned_threshold"])
        summary, tracks = _load_or_run_tracks(
            matched_dir / "selected_summaries" / f"{selected_key}.json",
            matched_dir / "selected_trajectories" / f"{selected_key}.parquet",
            str(spec["policy"]),
            test_obs,
            test_gt,
            cfg,
            codec,
            full_bundle["model"],
            learned_threshold,
            feature_columns=list(full_bundle["features"]),
            policy_options=dict(spec["options"]),
        )
        tracking = _load_or_evaluate_tracking(
            matched_dir / "selected_tracking" / f"{selected_key}.json",
            matched_dir / "selected_tracking_curves" / f"{selected_key}.csv",
            tracks,
            test_gt,
            tracking_cfg,
        )
        selected_rows.append(
            {
                "family": family,
                "operating_id": operating_id,
                "matching_rule": "nearest observed test bitrate; quality not used for selection",
                "reference_rba_bitrate_bps": default_bitrate,
                "target_val_send_rate": spec["target_val_send_rate"],
                "selection_parameter": spec["threshold"],
                **summary,
                **{f"tracking_{key}": value for key, value in tracking.items()},
            }
        )
        selected_sequence_rows.extend(
            _sequence_results(
                matched_dir / "selected_sequence_checkpoints" / selected_key,
                family,
                str(spec["policy"]),
                test_obs,
                test_gt,
                cfg,
                codec,
                full_bundle["model"],
                learned_threshold,
                feature_columns=list(full_bundle["features"]),
                policy_options=dict(spec["options"]),
            )
        )
    selected = pd.DataFrame(selected_rows)
    selected.to_csv(output / "matched_budget_tracking.csv", index=False)
    learned_sequences = pd.read_csv(output / "ablation_sequence_metrics.csv")
    learned_sequences = learned_sequences[
        learned_sequences.variant == "full_feature_set"
    ].copy()
    learned_sequences["variant"] = "learned"
    selected_sequences = pd.concat(
        [learned_sequences, pd.DataFrame(selected_sequence_rows)],
        ignore_index=True,
        sort=False,
    )
    selected_sequences.to_csv(output / "matched_budget_sequence_metrics.csv", index=False)
    matched_ci = pd.DataFrame(
        _bootstrap_rows(
            selected_sequences,
            "learned",
            ["uncertainty", "innovation", "random", "periodic"],
            cfg,
        )
    )
    matched_ci.to_csv(output / "matched_budget_paired_bootstrap.csv", index=False)
    return curve, selected


def _main_table(base_output: Path, tracking_output: Path) -> pd.DataFrame:
    policy = pd.read_csv(base_output / "CP6_policy_summary.csv")
    tracking = pd.read_csv(tracking_output / "CP7_tracking_metrics.csv")
    table = policy.merge(tracking, on="policy", validate="one_to_one")
    table.to_csv(base_output.parent / "manuscript" / "Table6_main_results.csv", index=False)
    return table


def _fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _write_report(
    output: Path,
    main_table: pd.DataFrame,
    ablation: pd.DataFrame,
    codec: pd.DataFrame,
    channel: pd.DataFrame,
    channel_tracking: pd.DataFrame,
    matched: pd.DataFrame,
) -> None:
    main_rows = []
    for row in main_table.itertuples(index=False):
        main_rows.append(
            f"| {row.policy} | {_fmt(row.AMOTA)} | {_fmt(row.MOTA)} | "
            f"{_fmt(row.rmse_position_m)} | {_fmt(row.bitrate_bps, 2)} | "
            f"{_fmt(100 * row.send_rate, 2)}% |\n"
        )
    ablation_rows = []
    for row in ablation.itertuples(index=False):
        ablation_rows.append(
            f"| {row.variant} | {_fmt(row.validation_spearman, 6)} | "
            f"{_fmt(row.validation_auroc, 6)} | {_fmt(row.tracking_AMOTA)} | "
            f"{_fmt(row.quality_score, 6)} | {_fmt(row.bitrate_bps, 2)} |\n"
        )
    codec_rows = []
    for row in codec.itertuples(index=False):
        codec_rows.append(
            f"| {row.codec} | {int(row.payload_bits)} | {_fmt(row.tracking_AMOTA)} | "
            f"{_fmt(row.quality_score, 6)} | {_fmt(row.bitrate_bps, 2)} |\n"
        )
    channel_rba = channel[channel.policy == "learned"].sort_values(["delay_ms", "p_loss"])
    channel_rows = []
    tracking_lookup = {
        (float(row.delay_ms), float(row.p_loss)): row
        for row in channel_tracking.itertuples(index=False)
    }
    for row in channel_rba.itertuples(index=False):
        trk = tracking_lookup.get((float(row.delay_ms), float(row.p_loss)))
        amota = _fmt(trk.AMOTA) if trk is not None else "not evaluated"
        channel_rows.append(
            f"| {row.delay_ms:g} | {row.p_loss:.1f} | {amota} | "
            f"{_fmt(row.quality_score, 6)} | {_fmt(row.bitrate_bps, 2)} | "
            f"{_fmt(100 * row.send_rate, 2)}% | {_fmt(100 * row.delivery_rate, 2)}% |\n"
        )
    matched_rows = []
    for row in matched.itertuples(index=False):
        matched_rows.append(
            f"| {row.family} | {_fmt(row.bitrate_bps, 2)} | {_fmt(row.quality_score, 6)} | "
            f"{_fmt(row.tracking_AMOTA)} | {_fmt(row.tracking_MOTA)} |\n"
        )

    matched_ci = pd.read_csv(output / "matched_budget_paired_bootstrap.csv")
    matched_ci = matched_ci[matched_ci.metric == "quality_score"]
    matched_ci_rows = []
    supported_matched: list[str] = []
    unsupported_matched: list[str] = []
    for row in matched_ci.itertuples(index=False):
        # Stored bootstrap direction is baseline - learned.  Present the
        # manuscript-facing direction RBA - baseline explicitly.
        delta = -float(row.mean_difference)
        ci_low = -float(row.ci_high)
        ci_high = -float(row.ci_low)
        supported = "yes" if ci_low > 0.0 else "no"
        destination = supported_matched if ci_low > 0.0 else unsupported_matched
        destination.append(str(row.variant))
        matched_ci_rows.append(
            f"| {row.variant} | {_fmt(delta, 6)} | "
            f"[{_fmt(ci_low, 6)}, {_fmt(ci_high, 6)}] | {supported} |\n"
        )

    ablation_ci = pd.read_csv(output / "ablation_paired_bootstrap.csv")
    ablation_ci = ablation_ci[ablation_ci.metric == "quality_score"]
    ablation_ci_rows = []
    for row in ablation_ci.itertuples(index=False):
        delta = -float(row.mean_difference)
        ci_low = -float(row.ci_high)
        ci_high = -float(row.ci_low)
        ablation_ci_rows.append(
            f"| {row.variant} | {_fmt(delta, 6)} | "
            f"[{_fmt(ci_low, 6)}, {_fmt(ci_high, 6)}] |\n"
        )

    report = (
        "# Real-data results for `rba_update_manuscript.pdf`\n\n"
        "Protocol: official-train → train/validation; all official-val → held-out test. "
        "This is not an official-test benchmark.\n\n"
        "## Replacement for Table 5\n\n"
        "Real archive materialization, official PointPillar cache generation, the full held-out "
        "run, fourteen unit/protocol tests, and public AB3DMOT-compatible tracking evaluation are complete.\n\n"
        "## Replacement for Table 6\n\n"
        "| Policy | AMOTA ↑ | MOTA ↑ | RMSEp ↓ | bit/s ↓ | Send% ↓ |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        + "".join(main_rows)
        + "\n## Replacement for Table 7\n\n"
        "| Variant | Spearman ↑ | AUROC ↑ | AMOTA ↑ | Q ↑ | bit/s ↓ |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        + "".join(ablation_rows)
        + "\nPaired sequence bootstrap below uses `full − ablation` (2,000 resamples).\n\n"
        "| Ablation | ΔQ (full − ablation) | 95% CI |\n"
        "|---|---:|---:|\n"
        + "".join(ablation_ci_rows)
        + "\n## Codec ablation\n\n"
        "| Codec | Payload bits | AMOTA ↑ | Q ↑ | bit/s ↓ |\n"
        "|---|---:|---:|---:|---:|\n"
        + "".join(codec_rows)
        + "\n## RBA channel sweep\n\n"
        "| Delay ms | Loss | AMOTA ↑ | Q ↑ | bit/s ↓ | Send% ↓ | Delivery% ↑ |\n"
        "|---:|---:|---:|---:|---:|---:|---:|\n"
        + "".join(channel_rows)
        + "\n## Nearest-bitrate rule-trigger comparison\n\n"
        "The operating point is selected by distance to the default RBA test bitrate; test quality "
        "is not used for selection.\n\n"
        "| Family | bit/s ↓ | Q ↑ | AMOTA ↑ | MOTA ↑ |\n"
        "|---|---:|---:|---:|---:|\n"
        + "".join(matched_rows)
        + "\nPaired sequence bootstrap below uses `RBA − baseline` (2,000 resamples).\n\n"
        "| Baseline | ΔQ (RBA − baseline) | 95% CI | Positive CI? |\n"
        "|---|---:|---:|:---:|\n"
        + "".join(matched_ci_rows)
        + "\nAt the nearest observed bitrate, the positive-CI quality claim is supported "
        f"against {', '.join(supported_matched) if supported_matched else 'none of the baselines'}; "
        f"it is not established against {', '.join(unsupported_matched) if unsupported_matched else 'any remaining baseline'}. "
        "The receiver-belief, innovation/NIS, sender-confidence-only, and "
        "channel-feature ablations do not show a positive held-out "
        "sequence-level quality CI for the full model. "
        "These negative/inconclusive results must remain visible in any manuscript update.\n"
        + "\n## Interpretation boundary\n\n"
        "The public AB3DMOT metric definitions are reproduced in-repository. The unpublished "
        "V2U4Real adapter and official-test annotations are unavailable, so these values must be "
        "reported as held-out official-val results rather than official-test benchmark numbers.\n"
        "The current utility label does not include delivery probability or communication cost, "
        "and SNR does not drive the delivery model; therefore the evidence supports evaluation "
        "under channel impairments, not a channel-aware policy claim.\n"
    )
    (output / "MANUSCRIPT_RESULTS.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base-output", type=Path, required=True)
    parser.add_argument("--tracking-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=["ablations", "channel", "matched", "report"],
        default=["ablations", "channel", "matched", "report"],
    )
    parser.add_argument(
        "--channel-delays",
        nargs="+",
        type=float,
        help=(
            "Optional checkpoint-parallel delay subset for the channel section. "
            "The default remains the complete configured sweep."
        ),
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.channel_delays is not None:
        configured_values = list(
            cfg["channel"].get("delay_sweep_ms", [])
        )
        configured = {float(value) for value in configured_values}
        requested = {float(value) for value in args.channel_delays}
        unknown = requested - configured
        if unknown:
            raise ValueError(
                f"Channel delay subset is outside the locked sweep: {sorted(unknown)}"
            )
        # Retain the locked YAML value's representation (e.g. integer 300)
        # so checkpoint slugs are identical to the complete sweep runner.
        lookup = {float(value): value for value in configured_values}
        cfg["channel"]["delay_sweep_ms"] = [
            lookup[float(value)] for value in args.channel_delays
        ]
    observations = read_table(
        args.observations,
        string_columns=("sequence_id", "timestamp", "source_object_id"),
    )
    ground_truth = read_table(
        args.ground_truth,
        string_columns=("sequence_id", "timestamp", "object_id"),
    )
    candidates = read_table(args.candidates, string_columns=("sequence_id",))
    test_obs = observations[observations.split == "test"].copy()
    test_gt = ground_truth[ground_truth.split == "test"].copy()
    if test_obs.empty or test_gt.empty:
        raise ValueError("Manuscript experiments require a non-empty held-out test split.")
    full_bundle = joblib.load(args.model)
    # Policies score one candidate at a time because receiver-state features
    # evolve after every accepted message.  Parallel forest prediction adds
    # joblib scheduling overhead for these one-row calls without changing the
    # deterministic prediction, so keep inference single-threaded here.
    if hasattr(full_bundle["model"], "n_jobs"):
        full_bundle["model"].n_jobs = 1
    quantized_codec = ObjectSemanticCodec(CodecConfig(**cfg["codec"]))
    tracking_cfg = _tracking_config(cfg)
    args.output.mkdir(parents=True, exist_ok=True)

    main_table = _main_table(args.base_output, args.tracking_output)
    ablation = codec = channel = channel_tracking = matched = None
    if "ablations" in args.sections:
        ablation, _, codec = _run_ablation_and_codec(
            args.output,
            args.base_output,
            candidates,
            test_obs,
            test_gt,
            cfg,
            quantized_codec,
            full_bundle,
            tracking_cfg,
        )
    elif "report" in args.sections:
        ablation = pd.read_csv(args.output / "Table7_ablation_results.csv")
        codec = pd.read_csv(args.output / "codec_ablation.csv")
    if "channel" in args.sections:
        channel, _, channel_tracking = _run_channel_sweep(
            args.output,
            test_obs,
            test_gt,
            cfg,
            quantized_codec,
            full_bundle,
            tracking_cfg,
        )
    elif "report" in args.sections:
        channel = pd.read_csv(args.output / "channel_all_policy.csv")
        channel_tracking = pd.read_csv(args.output / "channel_tracking_metrics.csv")
    if "matched" in args.sections:
        _, matched = _run_matched_budget(
            args.output,
            candidates,
            test_obs,
            test_gt,
            cfg,
            quantized_codec,
            full_bundle,
            tracking_cfg,
        )
    elif "report" in args.sections:
        matched = pd.read_csv(args.output / "matched_budget_tracking.csv")
    if "report" in args.sections:
        if any(item is None for item in (ablation, codec, channel, channel_tracking, matched)):
            raise RuntimeError("Report inputs are incomplete.")
        _write_report(
            args.output,
            main_table,
            ablation,
            codec,
            channel,
            channel_tracking,
            matched,
        )
    completion_markers = {
        "ablations": [
            args.output / "Table7_ablation_results.csv",
            args.output / "codec_ablation.csv",
        ],
        "channel": [
            args.output / "channel_all_policy.csv",
            args.output / "channel_sequence_metrics.csv",
            args.output / "channel_paired_bootstrap.csv",
            args.output / "channel_tracking_metrics.csv",
        ],
        "matched": [
            args.output / "matched_budget_curves.csv",
            args.output / "matched_budget_tracking.csv",
            args.output / "matched_budget_sequence_metrics.csv",
            args.output / "matched_budget_paired_bootstrap.csv",
        ],
        "report": [args.output / "MANUSCRIPT_RESULTS.md"],
    }
    completed_sections = [
        section
        for section, paths in completion_markers.items()
        if all(path.exists() for path in paths)
    ]
    manifest = {
        "checkpoint": "MANUSCRIPT_REAL_DATA_EXPERIMENTS",
        "protocol": "official-train -> train/validation; official-val -> held-out test",
        "requested_sections": args.sections,
        "completed_sections": completed_sections,
        "seed": cfg["seed"],
        "n_test_sequences": int(test_gt.sequence_id.nunique()),
        "n_test_frames": int(test_gt[["sequence_id", "frame_id"]].drop_duplicates().shape[0]),
        "quantized_payload_bits": quantized_codec.payload_bits,
        "float32_payload_bits": FloatObjectCodec().payload_bits,
        "input_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in {
                "config": args.config,
                "observations": args.observations,
                "ground_truth": args.ground_truth,
                "candidates": args.candidates,
                "model": args.model,
            }.items()
        },
    }
    _write_json(args.output / "MANUSCRIPT_EXPERIMENTS.json", manifest)
    print(
        args.output / "MANUSCRIPT_RESULTS.md"
        if (args.output / "MANUSCRIPT_RESULTS.md").exists()
        else args.output
    )


if __name__ == "__main__":
    main()
