#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.experiment import assign_dev_splits
from rba_v2u.schema import validate_tables
from rba_v2u.statistics import paired_bootstrap
from rba_v2u.table_io import read_table
from rba_v2u.task_experiment import (
    add_task_target,
    build_task_candidates,
    fit_regressor,
    replay_budget_policy,
    replay_oracle_task_policy,
)
from rba_v2u.task_utility import TASK_UTILITY_FEATURE_COLUMNS, TaskUtilityWeights
from rba_v2u.tracking_evaluation import TrackingEvalConfig, evaluate_tracking


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def write_csv(table: pd.DataFrame, path: Path, gzip: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    compression = "gzip" if gzip or path.name.endswith(".gz") else None
    table.to_csv(tmp, index=False, compression=compression)
    tmp.replace(path)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_signature() -> str:
    digest = hashlib.sha256()
    sources = [
        ROOT / "src/rba_v2u/task_experiment.py",
        ROOT / "src/rba_v2u/task_utility.py",
        ROOT / "src/rba_v2u/tracker.py",
        ROOT / "src/rba_v2u/tracking_evaluation.py",
        Path(__file__).resolve(),
    ]
    for source in sources:
        digest.update(str(source.relative_to(ROOT)).encode("utf-8"))
        digest.update(source.read_bytes())
    return digest.hexdigest()


def tracking_cfg(cfg: dict) -> TrackingEvalConfig:
    t = cfg["tracking_evaluation"]
    bounds = t.get("evaluation_range_xy", cfg.get("dataset", {}).get("evaluation_range_xy"))
    return TrackingEvalConfig(
        gt_classes=tuple(str(v).lower() for v in t.get("gt_classes", ["car", "truck"])),
        prediction_classes=tuple(
            str(v).lower() for v in t.get("prediction_classes", ["vehicle", "car", "truck"])
        ),
        min_iou=float(t.get("min_iou", 0.25)),
        recall_sample_points=int(t.get("recall_sample_points", 41)),
        evaluation_range_xy=tuple(map(float, bounds)) if bounds is not None else None,
    )


def empty_tracks() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "sequence_id", "frame_id", "track_id", "class_name", "x", "y", "z",
            "length", "width", "height", "yaw", "confidence",
        ]
    )


def evaluate_tracks(tracks: pd.DataFrame, gt: pd.DataFrame, cfg_eval: TrackingEvalConfig) -> dict:
    summary, _ = evaluate_tracking(tracks if not tracks.empty else empty_tracks(), gt, cfg_eval)
    return summary


def sequence_metrics(
    tracks: pd.DataFrame,
    decisions: pd.DataFrame,
    gt: pd.DataFrame,
    observations: pd.DataFrame,
    cfg_eval: TrackingEvalConfig,
    frame_dt: float,
    packet_bits: int,
    policy: str,
    rate: float,
) -> pd.DataFrame:
    rows = []
    sequences = sorted(set(gt.sequence_id.astype(str)) | set(observations.sequence_id.astype(str)))
    for sequence in sequences:
        seq_gt = gt[gt.sequence_id.astype(str) == sequence]
        seq_obs = observations[observations.sequence_id.astype(str) == sequence]
        seq_tracks = tracks[tracks.sequence_id.astype(str) == sequence] if not tracks.empty else tracks
        seq_dec = decisions[decisions.sequence_id.astype(str) == sequence] if not decisions.empty else decisions
        try:
            summary = evaluate_tracks(seq_tracks, seq_gt, cfg_eval)
        except ValueError:
            summary = {k: np.nan for k in ("AMOTA", "AMOTP", "sAMOTA", "MOTA", "MOTP", "MT", "ML")}
            summary.update({"IDS": np.nan, "FRAG": np.nan, "FP": np.nan, "FN": np.nan, "TP": np.nan})
        n_sent = int(seq_dec["selected"].sum()) if not seq_dec.empty else 0
        n_delivered = int(seq_dec["delivered"].sum()) if not seq_dec.empty else 0
        frames = len(set(seq_obs.frame_id.astype(int)) | set(seq_gt.frame_id.astype(int)))
        duration = max(float(frame_dt) * frames, 1e-12)
        rows.append(
            {
                "sequence_id": sequence,
                "policy": policy,
                "rate_bps_target": float(rate),
                "bitrate_bps": n_sent * int(packet_bits) / duration,
                "bits_total": n_sent * int(packet_bits),
                "n_sent": n_sent,
                "n_delivered": n_delivered,
                **summary,
            }
        )
    return pd.DataFrame(rows)


def stage_valid(checkpoint: Path, signature: str, outputs: list[Path], resume: bool) -> bool:
    if not resume or not checkpoint.exists() or not all(path.exists() for path in outputs):
        return False
    try:
        info = json.loads(checkpoint.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(info.get("complete")) and info.get("signature") == signature


def save_stage(checkpoint: Path, signature: str, outputs: list[Path], extra: dict | None = None) -> None:
    atomic_json(
        checkpoint,
        {
            "complete": True,
            "signature": signature,
            "outputs": [str(p) for p in outputs],
            **(extra or {}),
        },
    )


def relabel_policy(
    summary: dict,
    tracks: pd.DataFrame,
    decisions: pd.DataFrame,
    policy: str,
    diagnostic_note: str,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    summary = dict(summary)
    summary["policy"] = policy
    summary["diagnostic_only"] = True
    summary["diagnostic_note"] = diagnostic_note
    tracks = tracks.copy()
    decisions = decisions.copy()
    if not tracks.empty:
        tracks["policy"] = policy
        tracks["diagnostic_only"] = True
    if not decisions.empty:
        decisions["policy"] = policy
        decisions["diagnostic_only"] = True
    return summary, tracks, decisions


def collapse_curve(table: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray]:
    data = table[["bitrate_bps", metric]].dropna().copy()
    if data.empty:
        return np.array([]), np.array([])
    # Several target rates can yield the same achieved bitrate. Keep the best
    # observed tracking value at that communication load, then form the upper
    # envelope so the statistic is a true quality-bandwidth frontier.
    data = data.groupby("bitrate_bps", as_index=False)[metric].max().sort_values("bitrate_bps")
    x = data["bitrate_bps"].to_numpy(dtype=float)
    y = data[metric].to_numpy(dtype=float)
    y = np.maximum.accumulate(y)
    return x, y


def achieved_frontier_auc_pairs(
    sequence_table: pd.DataFrame,
    method: str,
    baseline: str,
    metric: str,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    method_rows = sequence_table[sequence_table.policy == method]
    baseline_rows = sequence_table[sequence_table.policy == baseline]
    sequences = sorted(
        set(method_rows.sequence_id.astype(str)) & set(baseline_rows.sequence_id.astype(str))
    )
    a_values, b_values, support_rows = [], [], []
    for sequence in sequences:
        aa = method_rows[method_rows.sequence_id.astype(str) == sequence]
        bb = baseline_rows[baseline_rows.sequence_id.astype(str) == sequence]
        xa, ya = collapse_curve(aa, metric)
        xb, yb = collapse_curve(bb, metric)
        if len(xa) == 0 or len(xb) == 0:
            continue
        lo = max(float(np.min(xa)), float(np.min(xb)))
        hi = min(float(np.max(xa)), float(np.max(xb)))
        if hi <= lo + 1e-12:
            continue
        grid = np.unique(
            np.concatenate(
                [
                    np.array([lo, hi], dtype=float),
                    xa[(xa >= lo) & (xa <= hi)],
                    xb[(xb >= lo) & (xb <= hi)],
                ]
            )
        )
        if len(grid) < 2:
            continue
        ia = np.interp(grid, xa, ya)
        ib = np.interp(grid, xb, yb)
        span = float(hi - lo)
        auc_a = float(np.trapezoid(ia, grid) / span)
        auc_b = float(np.trapezoid(ib, grid) / span)
        a_values.append(auc_a)
        b_values.append(auc_b)
        support_rows.append(
            {
                "sequence_id": sequence,
                "method": method,
                "baseline": baseline,
                "metric": metric,
                "support_min_bps": lo,
                "support_max_bps": hi,
                "n_grid_points": int(len(grid)),
                "method_auc": auc_a,
                "baseline_auc": auc_b,
                "difference": auc_a - auc_b,
            }
        )
    return np.asarray(a_values), np.asarray(b_values), support_rows


def frontier_bootstrap(
    sequence_table: pd.DataFrame,
    method: str,
    baselines: list[str],
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, support_rows = [], []
    for baseline in baselines:
        for metric in ("AMOTA", "MOTA"):
            a, b, support = achieved_frontier_auc_pairs(
                sequence_table, method, baseline, metric
            )
            support_rows.extend(support)
            if len(a) == 0:
                continue
            result = paired_bootstrap(
                a,
                b,
                int(cfg["statistics"]["bootstrap_samples"]),
                float(cfg["statistics"]["confidence_level"]),
                int(cfg["seed"]),
            )
            rows.append(
                {
                    "method": method,
                    "baseline": baseline,
                    "metric": f"normalized_achieved_frontier_{metric}",
                    "direction": f"{method} minus {baseline}",
                    **result,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(support_rows)


def primary_bootstrap(
    sequence_table: pd.DataFrame,
    methods: list[str],
    baselines: list[str],
    primary_rate: float,
    cfg: dict,
) -> pd.DataFrame:
    rows = []
    at_rate = sequence_table[
        sequence_table.rate_bps_target.notna()
        & np.isclose(sequence_table.rate_bps_target.astype(float), float(primary_rate))
    ]
    for method in methods:
        a_table = at_rate[at_rate.policy == method].sort_values("sequence_id")
        for baseline in baselines:
            b_table = at_rate[at_rate.policy == baseline].sort_values("sequence_id")
            merged = a_table.merge(b_table, on="sequence_id", suffixes=("_method", "_baseline"))
            for metric in ("AMOTA", "MOTA"):
                if merged.empty:
                    continue
                a = merged[f"{metric}_method"].to_numpy(dtype=float)
                b = merged[f"{metric}_baseline"].to_numpy(dtype=float)
                mask = np.isfinite(a) & np.isfinite(b)
                if not mask.any():
                    continue
                result = paired_bootstrap(
                    a[mask], b[mask],
                    int(cfg["statistics"]["bootstrap_samples"]),
                    float(cfg["statistics"]["confidence_level"]),
                    int(cfg["seed"]),
                )
                rows.append(
                    {
                        "rate_bps_target": float(primary_rate),
                        "method": method,
                        "baseline": baseline,
                        "metric": metric,
                        "direction": f"{method} minus {baseline}",
                        **result,
                    }
                )
    return pd.DataFrame(rows)


def decision_table(
    frontier_ci: pd.DataFrame,
    comparators: list[str],
) -> tuple[pd.DataFrame, dict]:
    d1 = frontier_ci[
        (frontier_ci.method == "d1_oracle_task")
        & (frontier_ci.metric == "normalized_achieved_frontier_AMOTA")
        & frontier_ci.baseline.isin(comparators)
    ].copy()
    d2 = frontier_ci[
        (frontier_ci.method == "d2_tu_exact_budget")
        & (frontier_ci.metric == "normalized_achieved_frontier_AMOTA")
        & (frontier_ci.baseline == "tu_update")
    ].copy()

    if d1.empty or len(d1) < len(comparators):
        target_status = "INSUFFICIENT_DIAGNOSTIC_SUPPORT"
        d1_all_mean_positive = False
        d1_all_ci_positive = False
    else:
        d1_all_mean_positive = bool((d1.mean_difference > 0.0).all())
        d1_all_ci_positive = bool((d1.ci_low > 0.0).all())
        if d1_all_ci_positive:
            target_status = "TARGET_SUPPORTED_STRONG"
        elif d1_all_mean_positive:
            target_status = "TARGET_PLAUSIBLE_UNDERPOWERED"
        else:
            target_status = "TARGET_NOT_SUPPORTED"

    if d2.empty:
        d2_mean = np.nan
        d2_ci_low = np.nan
        scheduler_status = "INSUFFICIENT_DIAGNOSTIC_SUPPORT"
    else:
        row = d2.iloc[0]
        d2_mean = float(row.mean_difference)
        d2_ci_low = float(row.ci_low)
        if d2_ci_low > 0.0:
            scheduler_status = "POSITIVE_ONLY_ABSTENTION_HURTS_STRONG"
        elif d2_mean > 0.0:
            scheduler_status = "POSITIVE_ONLY_ABSTENTION_MAY_HURT"
        else:
            scheduler_status = "POSITIVE_ONLY_ABSTENTION_NOT_MAIN_BLOCKER"

    if target_status == "TARGET_NOT_SUPPORTED":
        next_action = "REDESIGN_UTILITY_TARGET_BEFORE_MODEL_TUNING"
    elif target_status == "INSUFFICIENT_DIAGNOSTIC_SUPPORT":
        next_action = "CHECK_DIAGNOSTIC_INPUTS_AND_COMMON_FRONTIER_SUPPORT"
    elif scheduler_status in {
        "POSITIVE_ONLY_ABSTENTION_HURTS_STRONG",
        "POSITIVE_ONLY_ABSTENTION_MAY_HURT",
    }:
        next_action = "FIX_BUDGET_FILLING_OR_SCORE_CALIBRATION_THEN_REVALIDATE"
    else:
        next_action = "IMPROVE_UTILITY_PREDICTION_OR_FEATURE_RANKING"

    payload = {
        "diagnostic_only": True,
        "held_out_already_opened": True,
        "D1_target_status": target_status,
        "D1_all_required_frontier_mean_differences_positive": d1_all_mean_positive,
        "D1_all_required_frontier_CI_lower_bounds_positive": d1_all_ci_positive,
        "D2_scheduler_status": scheduler_status,
        "D2_frontier_mean_difference_vs_positive_only_TU": d2_mean,
        "D2_frontier_ci_low_vs_positive_only_TU": d2_ci_low,
        "next_action": next_action,
        "interpretation_rule": (
            "D1 tests the target with a ground-truth online oracle. D2 keeps the learned ranking "
            "but removes the score>0 abstention. These diagnostics are post-hoc and cannot be used "
            "as a new confirmatory held-out claim."
        ),
    }
    return pd.DataFrame([payload]), payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Post-hoc D1/D2 diagnostics for Task-Utility V2U: D1 ground-truth "
            "counterfactual oracle and D2 exact-budget learned ranking."
        )
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-model-rebuild",
        action="store_true",
        help=(
            "Allow a deterministic train/validation rebuild when the exact base-run "
            "TU model is unavailable. The locked real-data diagnostic should not use this."
        ),
    )
    parser.add_argument(
        "--stop-after",
        choices=["CPD0", "CPD1", "CPD2", "CPD3", "CPD4"],
        default="CPD4",
        help="Stop after a diagnostic checkpoint; use --resume to continue later.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    observations = read_table(
        args.observations,
        string_columns=("split", "sequence_id", "timestamp", "source_object_id"),
    )
    ground_truth = read_table(
        args.ground_truth,
        string_columns=("split", "sequence_id", "timestamp", "object_id"),
    )
    validate_tables(observations, ground_truth)
    observations, ground_truth, split_protocol = assign_dev_splits(observations, ground_truth)
    test_obs = observations[observations.split == "test"].copy()
    test_gt = ground_truth[ground_truth.split == "test"].copy()
    if test_obs.empty or test_gt.empty:
        raise ValueError("D1/D2 requires the same held-out role used by the completed base run.")

    codec = ObjectSemanticCodec(CodecConfig(**cfg["codec"]))
    if int(codec.payload_bits) != 208:
        raise ValueError("D1/D2 diagnostics must keep the paper's 208-bit packet.")
    cfg_eval = tracking_cfg(cfg)
    task_cfg = cfg["task_utility"]
    rates = [float(v) for v in task_cfg["semantic_rate_sweep_bps"]]
    primary_rate = float(task_cfg["primary_rate_bps"])
    comparators = [str(v) for v in task_cfg.get("primary_competitors", [])]

    base_signature_path = args.base_run / "CP1_input/CP1_run_signature.json"
    base_manifest_path = args.base_run / "CP1_input/CP1_split_manifest.csv"
    base_lock_path = args.base_run / "CP3_weight_lock/CP3_locked_weights.json"
    base_sequence_path = args.base_run / "CP6_tracking_statistics/CP6_budget_sequence_metrics.csv"
    base_tracking_path = args.base_run / "CP6_tracking_statistics/CP6_budget_tracking_metrics.csv"
    for required in (
        base_signature_path,
        base_manifest_path,
        base_lock_path,
        base_sequence_path,
        base_tracking_path,
    ):
        if not required.exists():
            raise FileNotFoundError(f"Missing required base-run artifact: {required}")

    args.output.mkdir(parents=True, exist_ok=True)
    cpd0 = args.output / "CPD0_audit"
    cpd0.mkdir(parents=True, exist_ok=True)

    # Verify that this diagnostic uses the same sequence roles as the completed run.
    current_manifest = []
    for sequence in sorted(set(observations.sequence_id.astype(str)) | set(ground_truth.sequence_id.astype(str))):
        obs = observations[observations.sequence_id.astype(str) == sequence]
        gt = ground_truth[ground_truth.sequence_id.astype(str) == sequence]
        roles = sorted(set(obs.split.astype(str)) | set(gt.split.astype(str)))
        current_manifest.append(
            {
                "sequence_id": sequence,
                "split": roles[0] if len(roles) == 1 else "INVALID",
                "observation_rows": int(len(obs)),
                "ground_truth_rows": int(len(gt)),
                "frame_count": int(len(set(obs.frame_id.astype(int)) | set(gt.frame_id.astype(int)))),
            }
        )
    current_manifest = pd.DataFrame(current_manifest).sort_values("sequence_id").reset_index(drop=True)
    base_manifest = pd.read_csv(base_manifest_path).sort_values("sequence_id").reset_index(drop=True)
    manifest_cols = ["sequence_id", "split", "observation_rows", "ground_truth_rows", "frame_count"]
    if not current_manifest[manifest_cols].astype(str).equals(base_manifest[manifest_cols].astype(str)):
        raise ValueError("Current observations/ground truth do not match the completed base-run CP1 manifest.")
    write_csv(current_manifest, cpd0 / "CPD0_split_manifest.csv")

    # Hash the exact files before the expensive oracle sweep. For the locked
    # detector-export run, compare both with the config lock and the base-run
    # integrity evidence when it is available.
    observations_hash = file_hash(args.observations)
    ground_truth_hash = file_hash(args.ground_truth)
    base_signature = json.loads(base_signature_path.read_text(encoding="utf-8"))
    actual_input = {
        "observations_sha256": observations_hash,
        "ground_truth_sha256": ground_truth_hash,
        "observations_rows": int(len(observations)),
        "ground_truth_rows": int(len(ground_truth)),
        "test_observations_rows": int((observations["split"].astype(str) == "test").sum()),
        "observations_by_agent": {
            str(int(agent)): int(count)
            for agent, count in observations.groupby("agent_id").size().items()
        },
    }
    if str(cfg.get("data_mode")) == "detector_export":
        expected_input = cfg.get("input_integrity")
        if not expected_input:
            raise ValueError("Locked detector-export diagnostic requires config.input_integrity.")
        for key in (
            "observations_sha256",
            "ground_truth_sha256",
            "observations_rows",
            "ground_truth_rows",
            "test_observations_rows",
        ):
            if str(actual_input[key]) != str(expected_input[key]):
                raise ValueError(
                    f"Locked input mismatch for {key}: "
                    f"expected={expected_input[key]}, actual={actual_input[key]}"
                )
        expected_agents = {
            str(key): int(value)
            for key, value in expected_input.get("observations_by_agent", {}).items()
        }
        if expected_agents and actual_input["observations_by_agent"] != expected_agents:
            raise ValueError(
                "Locked observations_by_agent mismatch: "
                f"expected={expected_agents}, actual={actual_input['observations_by_agent']}"
            )
        base_integrity = base_signature.get("input_integrity", {})
        for key in ("observations_sha256", "ground_truth_sha256"):
            if key in base_integrity and str(actual_input[key]) != str(base_integrity[key]):
                raise ValueError(
                    f"Input {key} does not match the completed base run: "
                    f"base={base_integrity[key]}, actual={actual_input[key]}"
                )

    locked = json.loads(base_lock_path.read_text(encoding="utf-8"))
    weights = TaskUtilityWeights(
        fn=float(locked["lambda_fn"]),
        fp=float(locked["lambda_fp"]),
        ids=float(locked["lambda_id"]),
        localization=float(locked["lambda_localization"]),
    )

    # Prefer the exact model bundle from the base run. If the user's transfer
    # package omitted it, deterministically rebuild from train/validation only.
    base_model_path = args.base_run / "CP4_models/CP4_tu_model.joblib"
    model_source = "base_run_joblib"
    if base_model_path.exists():
        bundle = joblib.load(base_model_path)
        tu_model = bundle["model"]
        feature_columns = list(bundle.get("features", TASK_UTILITY_FEATURE_COLUMNS))
        model_hash = file_hash(base_model_path)
    else:
        if not args.allow_model_rebuild:
            raise FileNotFoundError(
                "The exact base-run CP4_tu_model.joblib is required. "
                "Use --allow-model-rebuild only for a non-locked transfer/fixture diagnostic."
            )
        model_source = "deterministic_rebuild_train_val"
        rebuild_dir = cpd0 / "rebuild"
        rebuild_dir.mkdir(parents=True, exist_ok=True)
        locked_candidates_path = args.base_run / "CP3_weight_lock/CP3_candidates_locked.csv.gz"
        if locked_candidates_path.exists():
            candidates = pd.read_csv(locked_candidates_path)
        else:
            candidates = build_task_candidates(observations, ground_truth, cfg, codec)
            candidates = add_task_target(
                candidates, weights, float(task_cfg.get("beneficial_threshold", 0.0))
            )
            write_csv(candidates, rebuild_dir / "CPD0_candidates_rebuilt.csv.gz", gzip=True)
        rebuilt_model_path = rebuild_dir / "CPD0_tu_model_rebuilt.joblib"
        tu_model, report, _ = fit_regressor(
            candidates,
            cfg,
            "utility_task",
            output=rebuilt_model_path,
            feature_columns=TASK_UTILITY_FEATURE_COLUMNS,
            beneficial_column="beneficial_task",
        )
        feature_columns = list(TASK_UTILITY_FEATURE_COLUMNS)
        model_hash = file_hash(rebuilt_model_path)
        atomic_json(rebuild_dir / "CPD0_model_rebuild_report.json", report)

    if feature_columns != list(TASK_UTILITY_FEATURE_COLUMNS):
        raise ValueError(
            "D2 feature order does not match the locked run-1 predictor: "
            f"model={feature_columns}, implementation={TASK_UTILITY_FEATURE_COLUMNS}"
        )

    signature_material = {
        "code": code_signature(),
        "config_sha256": file_hash(args.config),
        "observations_sha256": observations_hash,
        "ground_truth_sha256": ground_truth_hash,
        "input_integrity": actual_input,
        "base_run_signature_sha256": file_hash(base_signature_path),
        "base_lock_sha256": file_hash(base_lock_path),
        "base_sequence_sha256": file_hash(base_sequence_path),
        "model_sha256": model_hash,
        "rates": rates,
        "primary_rate": primary_rate,
        "locked_weights": locked,
        "split_protocol": split_protocol,
    }
    diagnostic_signature = hashlib.sha256(
        json.dumps(signature_material, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    atomic_json(
        cpd0 / "CPD0_diagnostic_signature.json",
        {
            **signature_material,
            "diagnostic_signature": diagnostic_signature,
            "model_source": model_source,
            "packet_bits": int(codec.payload_bits),
            "diagnostic_only": True,
            "held_out_already_opened": True,
        },
    )

    if args.stop_after == "CPD0":
        atomic_json(
            args.output / "DIAGNOSTICS_PARTIAL.json",
            {"complete": False, "stopped_after": "CPD0", "signature": diagnostic_signature},
        )
        print(f"Stopped after CPD0: {args.output}")
        return

    base_sequences = pd.read_csv(base_sequence_path)
    base_tracking = pd.read_csv(base_tracking_path)

    diagnostic_sequence_rows = []
    diagnostic_tracking_rows = []
    diagnostic_summary_rows = []
    d1_sequence_rows = []
    d1_tracking_rows = []
    d1_summary_rows = []

    # CPD1: oracle of the target definition, using current-policy receiver state.
    cpd1 = args.output / "CPD1_oracle_task"
    for rate in rates:
        key = f"rate_{rate:010.3f}".replace(".", "p")
        rate_dir = cpd1 / key
        summary_path = rate_dir / "summary.json"
        tracks_path = rate_dir / "trajectories.csv.gz"
        decisions_path = rate_dir / "decisions.csv.gz"
        tracking_path = rate_dir / "tracking_summary.json"
        sequence_path = rate_dir / "sequence_metrics.csv"
        checkpoint = rate_dir / "checkpoint.json"
        outputs = [summary_path, tracks_path, decisions_path, tracking_path, sequence_path]
        signature = f"{diagnostic_signature}|D1|{rate}"
        if stage_valid(checkpoint, signature, outputs, args.resume):
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            tracks = pd.read_csv(tracks_path)
            decisions = pd.read_csv(decisions_path)
            tracking = json.loads(tracking_path.read_text(encoding="utf-8"))
            seq = pd.read_csv(sequence_path)
        else:
            summary, tracks, decisions = replay_oracle_task_policy(
                test_obs, test_gt, cfg, codec, rate, weights,
                collect_tracks=True, collect_decisions=True, positive_only=True,
            )
            tracking = evaluate_tracks(tracks, test_gt, cfg_eval)
            seq = sequence_metrics(
                tracks, decisions, test_gt, test_obs, cfg_eval,
                float(cfg["dataset"]["frame_dt"]), int(codec.payload_bits),
                "d1_oracle_task", rate,
            )
            rate_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(summary_path, summary)
            write_csv(tracks, tracks_path, gzip=True)
            write_csv(decisions, decisions_path, gzip=True)
            atomic_json(tracking_path, tracking)
            write_csv(seq, sequence_path)
            save_stage(checkpoint, signature, outputs)
        d1_summary_rows.append(summary)
        d1_tracking_rows.append({"policy": "d1_oracle_task", "rate_bps_target": rate, **tracking})
        d1_sequence_rows.append(seq)
        diagnostic_summary_rows.append(summary)
        diagnostic_tracking_rows.append({"policy": "d1_oracle_task", "rate_bps_target": rate, **tracking})
        diagnostic_sequence_rows.append(seq)

    write_csv(pd.DataFrame(d1_summary_rows), cpd1 / "CPD1_summary_all_rates.csv")
    write_csv(pd.DataFrame(d1_tracking_rows), cpd1 / "CPD1_tracking_all_rates.csv")
    write_csv(pd.concat(d1_sequence_rows, ignore_index=True), cpd1 / "CPD1_sequence_metrics_all_rates.csv")
    if args.stop_after == "CPD1":
        atomic_json(
            args.output / "DIAGNOSTICS_PARTIAL.json",
            {"complete": False, "stopped_after": "CPD1", "signature": diagnostic_signature},
        )
        print(f"Stopped after CPD1: {args.output}")
        return

    d2_sequence_rows = []
    d2_tracking_rows = []
    d2_summary_rows = []

    # CPD2: keep learned TU score/ranking, but fill all currently available
    # token slots; negative predicted score is not an abstention criterion.
    cpd2 = args.output / "CPD2_tu_exact_budget"
    for rate in rates:
        key = f"rate_{rate:010.3f}".replace(".", "p")
        rate_dir = cpd2 / key
        summary_path = rate_dir / "summary.json"
        tracks_path = rate_dir / "trajectories.csv.gz"
        decisions_path = rate_dir / "decisions.csv.gz"
        tracking_path = rate_dir / "tracking_summary.json"
        sequence_path = rate_dir / "sequence_metrics.csv"
        checkpoint = rate_dir / "checkpoint.json"
        outputs = [summary_path, tracks_path, decisions_path, tracking_path, sequence_path]
        signature = f"{diagnostic_signature}|D2|{rate}"
        if stage_valid(checkpoint, signature, outputs, args.resume):
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            tracks = pd.read_csv(tracks_path)
            decisions = pd.read_csv(decisions_path)
            tracking = json.loads(tracking_path.read_text(encoding="utf-8"))
            seq = pd.read_csv(sequence_path)
        else:
            summary, tracks, decisions = replay_budget_policy(
                "tu_update", test_obs, test_gt, cfg, codec, rate,
                model=tu_model, feature_columns=feature_columns,
                collect_tracks=True, collect_decisions=True,
                policy_options={"positive_only": False},
            )
            summary, tracks, decisions = relabel_policy(
                summary, tracks, decisions, "d2_tu_exact_budget",
                "Same learned TU ranking as the base run; score>0 abstention disabled.",
            )
            summary["positive_only"] = False
            tracking = evaluate_tracks(tracks, test_gt, cfg_eval)
            seq = sequence_metrics(
                tracks, decisions, test_gt, test_obs, cfg_eval,
                float(cfg["dataset"]["frame_dt"]), int(codec.payload_bits),
                "d2_tu_exact_budget", rate,
            )
            rate_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(summary_path, summary)
            write_csv(tracks, tracks_path, gzip=True)
            write_csv(decisions, decisions_path, gzip=True)
            atomic_json(tracking_path, tracking)
            write_csv(seq, sequence_path)
            save_stage(checkpoint, signature, outputs)
        d2_summary_rows.append(summary)
        d2_tracking_rows.append({"policy": "d2_tu_exact_budget", "rate_bps_target": rate, **tracking})
        d2_sequence_rows.append(seq)
        diagnostic_summary_rows.append(summary)
        diagnostic_tracking_rows.append({"policy": "d2_tu_exact_budget", "rate_bps_target": rate, **tracking})
        diagnostic_sequence_rows.append(seq)

    write_csv(pd.DataFrame(d2_summary_rows), cpd2 / "CPD2_summary_all_rates.csv")
    write_csv(pd.DataFrame(d2_tracking_rows), cpd2 / "CPD2_tracking_all_rates.csv")
    write_csv(pd.concat(d2_sequence_rows, ignore_index=True), cpd2 / "CPD2_sequence_metrics_all_rates.csv")
    if args.stop_after == "CPD2":
        atomic_json(
            args.output / "DIAGNOSTICS_PARTIAL.json",
            {"complete": False, "stopped_after": "CPD2", "signature": diagnostic_signature},
        )
        print(f"Stopped after CPD2: {args.output}")
        return

    diagnostic_summary = pd.DataFrame(diagnostic_summary_rows)
    diagnostic_tracking = pd.DataFrame(diagnostic_tracking_rows)
    diagnostic_sequences = pd.concat(diagnostic_sequence_rows, ignore_index=True)

    # CPD3: compare diagnostics against the untouched base-run results.
    cpd3 = args.output / "CPD3_comparison"
    write_csv(diagnostic_summary, cpd3 / "CPD3_diagnostic_summary_all_rates.csv")
    write_csv(diagnostic_tracking, cpd3 / "CPD3_diagnostic_tracking_all_rates.csv")
    write_csv(diagnostic_sequences, cpd3 / "CPD3_diagnostic_sequence_metrics_all_rates.csv")
    combined_sequences = pd.concat([base_sequences, diagnostic_sequences], ignore_index=True)
    combined_tracking = pd.concat([base_tracking, diagnostic_tracking], ignore_index=True)
    write_csv(combined_sequences, cpd3 / "CPD3_combined_sequence_metrics.csv")

    primary_methods = ["d1_oracle_task", "d2_tu_exact_budget"]
    primary_baselines = ["tu_update"] + comparators
    primary_ci = primary_bootstrap(
        combined_sequences, primary_methods, primary_baselines, primary_rate, cfg
    )
    write_csv(primary_ci, cpd3 / "CPD3_primary_paired_CI.csv")

    frontier_rows, frontier_support_rows = [], []
    for method in primary_methods:
        table, support = frontier_bootstrap(
            combined_sequences, method, primary_baselines, cfg
        )
        frontier_rows.append(table)
        frontier_support_rows.append(support)
    frontier_ci = pd.concat(frontier_rows, ignore_index=True) if frontier_rows else pd.DataFrame()
    frontier_support = pd.concat(frontier_support_rows, ignore_index=True) if frontier_support_rows else pd.DataFrame()
    write_csv(frontier_ci, cpd3 / "CPD3_frontier_paired_CI.csv")
    write_csv(frontier_support, cpd3 / "CPD3_frontier_support_by_sequence.csv")

    # Primary table: include extremes, base TU/baselines, D1, and D2.
    primary_mask = combined_tracking.rate_bps_target.isna() | (
        combined_tracking.rate_bps_target.notna()
        & np.isclose(combined_tracking.rate_bps_target.astype(float), primary_rate)
    )
    primary_table = combined_tracking[primary_mask].copy()
    primary_table = primary_table[
        primary_table.policy.isin(
            ["receiver_only", "all_object", "tu_update"] + comparators + primary_methods
        )
    ]
    # Add achieved communication load from aggregate summaries/base sequence means.
    base_primary_bitrate = (
        base_sequences[
            base_sequences.rate_bps_target.notna()
            & np.isclose(base_sequences.rate_bps_target.astype(float), primary_rate)
        ]
        .groupby("policy", as_index=False)["bitrate_bps"].mean()
    )
    base_extreme_bitrate = (
        base_sequences[base_sequences.policy.isin(["receiver_only", "all_object"])]
        .groupby("policy", as_index=False)["bitrate_bps"].mean()
    )
    diag_primary_bitrate = (
        diagnostic_sequences[
            np.isclose(diagnostic_sequences.rate_bps_target.astype(float), primary_rate)
        ]
        .groupby("policy", as_index=False)["bitrate_bps"].mean()
    )
    bitrate_map = pd.concat(
        [base_extreme_bitrate, base_primary_bitrate, diag_primary_bitrate],
        ignore_index=True,
    )
    bitrate_map = bitrate_map.drop_duplicates("policy", keep="last")
    primary_table = primary_table.merge(bitrate_map, on="policy", how="left")
    primary_table.loc[primary_table.policy == "receiver_only", "bitrate_bps"] = 0.0
    write_csv(primary_table, cpd3 / "CPD3_primary_140bps_tracking.csv")

    # Headroom recovery is descriptive only; no threshold is used to tune the method.
    receiver = base_tracking[base_tracking.policy == "receiver_only"]
    all_obj = base_tracking[base_tracking.policy == "all_object"]
    headroom_rows = []
    if not receiver.empty and not all_obj.empty:
        receiver_amota = float(receiver.iloc[0].AMOTA)
        all_amota = float(all_obj.iloc[0].AMOTA)
        denom = all_amota - receiver_amota
        for policy in primary_methods + ["tu_update"]:
            row = primary_table[primary_table.policy == policy]
            if row.empty:
                continue
            amota = float(row.iloc[0].AMOTA)
            headroom_rows.append(
                {
                    "policy": policy,
                    "primary_rate_bps": primary_rate,
                    "AMOTA": amota,
                    "receiver_only_AMOTA": receiver_amota,
                    "all_object_AMOTA": all_amota,
                    "AMOTA_gain_over_receiver": amota - receiver_amota,
                    "all_object_headroom": denom,
                    "headroom_recovery_fraction": (amota - receiver_amota) / denom if abs(denom) > 1e-12 else np.nan,
                }
            )
    write_csv(pd.DataFrame(headroom_rows), cpd3 / "CPD3_headroom_recovery.csv")

    budget_rows = []
    for policy in ["tu_update", "d1_oracle_task", "d2_tu_exact_budget"]:
        subset = combined_sequences[
            (combined_sequences.policy == policy)
            & combined_sequences.rate_bps_target.notna()
        ]
        for rate, group in subset.groupby("rate_bps_target"):
            achieved = float(group["bitrate_bps"].mean())
            budget_rows.append(
                {
                    "policy": policy,
                    "rate_bps_target": float(rate),
                    "mean_achieved_bitrate_bps": achieved,
                    "achieved_to_target_ratio": achieved / float(rate) if float(rate) > 0 else np.nan,
                    "mean_n_sent_per_sequence": float(group["n_sent"].mean()),
                    "n_sequences": int(group["sequence_id"].nunique()),
                }
            )
    write_csv(pd.DataFrame(budget_rows), cpd3 / "CPD3_budget_utilization.csv")
    if args.stop_after == "CPD3":
        atomic_json(
            args.output / "DIAGNOSTICS_PARTIAL.json",
            {"complete": False, "stopped_after": "CPD3", "signature": diagnostic_signature},
        )
        print(f"Stopped after CPD3: {args.output}")
        return

    # CPD4: explicit decision aid. It is a post-hoc research diagnostic, not a
    # new result gate for the manuscript.
    cpd4 = args.output / "CPD4_decision"
    decision_csv, decision_json = decision_table(frontier_ci, comparators)
    write_csv(decision_csv, cpd4 / "CPD4_diagnostic_decision.csv")
    atomic_json(cpd4 / "CPD4_diagnostic_decision.json", decision_json)

    atomic_json(
        args.output / "DIAGNOSTICS_COMPLETE.json",
        {
            "complete": True,
            "diagnostic_only": True,
            "held_out_already_opened": True,
            "signature": diagnostic_signature,
            "packet_bits": int(codec.payload_bits),
            "locked_lambda_id": float(weights.ids),
            "primary_rate_bps": primary_rate,
            "rate_sweep_bps": rates,
            "model_source": model_source,
            "D1": "ground-truth online counterfactual oracle; positive utility only",
            "D2": "same learned TU ranking; no score>0 abstention; fills available token slots",
            "decision": decision_json,
        },
    )
    print(f"D1/D2 diagnostics complete: {args.output}")
    print(f"Next action: {decision_json['next_action']}")


if __name__ == "__main__":
    main()
