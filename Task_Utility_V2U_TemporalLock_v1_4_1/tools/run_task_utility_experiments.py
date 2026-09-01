#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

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
    dataframe_signature,
    fit_regressor,
    replay_budget_policy,
    validation_proxy_table,
)
from rba_v2u.task_utility import TASK_UTILITY_FEATURE_COLUMNS, TaskUtilityWeights
from rba_v2u.tracking_evaluation import TrackingEvalConfig, evaluate_tracking




def code_signature() -> str:
    """Hash the experiment implementation so --resume cannot reuse stale results."""
    digest = hashlib.sha256()
    sources = [
        ROOT / "src" / "rba_v2u" / name
        for name in (
            "codec.py",
            "experiment.py",
            "schema.py",
            "statistics.py",
            "table_io.py",
            "tracker.py",
            "tracking_evaluation.py",
            "task_utility.py",
            "task_experiment.py",
        )
    ] + [Path(__file__).resolve()]
    for source in sources:
        digest.update(str(source.relative_to(ROOT)).encode("utf-8"))
        digest.update(source.read_bytes())
    return digest.hexdigest()


def calibration_table(scores: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Validation-only reliability table for predicted counterfactual utility."""
    required = {"utility_task", "tu_predictor"}
    if scores.empty or not required.issubset(scores.columns):
        return pd.DataFrame(
            columns=[
                "bin", "n_candidates", "prediction_min", "prediction_max",
                "mean_prediction", "mean_observed_utility",
                "beneficial_fraction", "mae", "rmse",
            ]
        )
    table = scores[["utility_task", "tu_predictor"]].dropna().copy()
    if table.empty:
        return calibration_table(pd.DataFrame(), bins=bins)
    n_unique = int(table["tu_predictor"].nunique())
    q = max(1, min(int(bins), n_unique, len(table)))
    if q == 1:
        table["_bin"] = 0
    else:
        table["_bin"] = pd.qcut(
            table["tu_predictor"], q=q, labels=False, duplicates="drop"
        )
    rows = []
    for bin_id, group in table.groupby("_bin", sort=True):
        err = group["tu_predictor"].to_numpy(dtype=float) - group["utility_task"].to_numpy(dtype=float)
        rows.append(
            {
                "bin": int(bin_id),
                "n_candidates": int(len(group)),
                "prediction_min": float(group["tu_predictor"].min()),
                "prediction_max": float(group["tu_predictor"].max()),
                "mean_prediction": float(group["tu_predictor"].mean()),
                "mean_observed_utility": float(group["utility_task"].mean()),
                "beneficial_fraction": float((group["utility_task"] > 0.0).mean()),
                "mae": float(np.mean(np.abs(err))),
                "rmse": float(np.sqrt(np.mean(err * err))),
            }
        )
    return pd.DataFrame(rows)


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


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def stage_valid(checkpoint: Path, signature: str, outputs: list[Path], resume: bool) -> bool:
    if not resume or not checkpoint.exists() or not all(p.exists() for p in outputs):
        return False
    try:
        info = json.loads(checkpoint.read_text(encoding="utf-8"))
    except Exception:
        return False
    return info.get("signature") == signature and bool(info.get("complete"))


def save_stage(checkpoint: Path, signature: str, outputs: list[Path], extra: dict | None = None) -> None:
    atomic_json(
        checkpoint,
        {
            "signature": signature,
            "complete": True,
            "outputs": [str(p) for p in outputs],
            **(extra or {}),
        },
    )


def split_manifest(observations: pd.DataFrame, ground_truth: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sequences = sorted(
        set(observations.sequence_id.astype(str)) | set(ground_truth.sequence_id.astype(str))
    )
    for seq in sequences:
        obs = observations[observations.sequence_id.astype(str) == seq]
        gt = ground_truth[ground_truth.sequence_id.astype(str) == seq]
        roles = sorted(set(obs.split.astype(str)) | set(gt.split.astype(str)))
        if len(roles) != 1:
            raise ValueError(f"Sequence {seq} has inconsistent split roles: {roles}")
        rows.append(
            {
                "sequence_id": seq,
                "split": roles[0],
                "observation_rows": int(len(obs)),
                "ground_truth_rows": int(len(gt)),
                "frame_count": int(len(set(obs.frame_id.astype(int)) | set(gt.frame_id.astype(int)))),
            }
        )
    return pd.DataFrame(rows)


def evaluate_policy_tracks(
    tracks: pd.DataFrame,
    gt: pd.DataFrame,
    cfg_eval: TrackingEvalConfig,
) -> tuple[dict, pd.DataFrame]:
    if tracks.empty:
        # Preserve required columns for the public evaluator.
        tracks = pd.DataFrame(
            columns=[
                "sequence_id", "frame_id", "track_id", "class_name", "x", "y", "z",
                "length", "width", "height", "yaw", "confidence",
            ]
        )
    return evaluate_tracking(tracks, gt, cfg_eval)


def sequence_metrics(
    tracks: pd.DataFrame,
    decisions: pd.DataFrame,
    gt: pd.DataFrame,
    observations: pd.DataFrame,
    cfg_eval: TrackingEvalConfig,
    frame_dt: float,
    packet_bits: int,
    policy: str,
    rate: float | None,
) -> pd.DataFrame:
    rows = []
    sequences = sorted(set(gt.sequence_id.astype(str)) | set(observations.sequence_id.astype(str)))
    for seq in sequences:
        seq_gt = gt[gt.sequence_id.astype(str) == seq]
        seq_obs = observations[observations.sequence_id.astype(str) == seq]
        seq_tracks = tracks[tracks.sequence_id.astype(str) == seq] if not tracks.empty else tracks
        try:
            summary, _ = evaluate_policy_tracks(seq_tracks, seq_gt, cfg_eval)
        except ValueError:
            summary = {k: np.nan for k in ("AMOTA", "AMOTP", "sAMOTA", "MOTA", "MOTP", "MT", "ML")}
            summary.update({"IDS": np.nan, "FRAG": np.nan, "FP": np.nan, "FN": np.nan, "TP": np.nan})
        seq_dec = decisions[decisions.sequence_id.astype(str) == seq] if not decisions.empty else decisions
        n_sent = int(seq_dec["selected"].sum()) if not seq_dec.empty else 0
        n_delivered = int(seq_dec["delivered"].sum()) if not seq_dec.empty else 0
        frames = len(set(seq_obs.frame_id.astype(int)) | set(seq_gt.frame_id.astype(int)))
        duration = max(frame_dt * frames, 1e-12)
        rows.append(
            {
                "sequence_id": seq,
                "policy": policy,
                "rate_bps_target": rate,
                "bitrate_bps": n_sent * packet_bits / duration,
                "bits_total": n_sent * packet_bits,
                "n_sent": n_sent,
                "n_delivered": n_delivered,
                **summary,
            }
        )
    return pd.DataFrame(rows)


def replay_key(policy: str, rate: float | None) -> str:
    if rate is None:
        return policy
    return f"{policy}__rate_{float(rate):010.3f}".replace(".", "p")


def run_replay_checkpoint(
    policy: str,
    rate: float | None,
    observations: pd.DataFrame,
    gt: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
    model,
    model_features: list[str],
    out_dir: Path,
    signature: str,
    resume: bool,
    collect_decisions: bool = True,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    key = replay_key(policy, rate)
    summary_path = out_dir / "summaries" / f"{key}.json"
    tracks_path = out_dir / "trajectories" / f"{key}.csv.gz"
    decisions_path = out_dir / "decisions" / f"{key}.csv.gz"
    checkpoint = out_dir / "checkpoints" / f"{key}.json"
    outputs = [summary_path, tracks_path, decisions_path]
    if stage_valid(checkpoint, signature, outputs, resume):
        return (
            json.loads(summary_path.read_text(encoding="utf-8")),
            pd.read_csv(tracks_path),
            pd.read_csv(decisions_path),
        )
    summary, tracks, decisions = replay_budget_policy(
        policy,
        observations,
        gt,
        cfg,
        codec,
        rate,
        model=model,
        feature_columns=model_features,
        collect_tracks=True,
        collect_decisions=collect_decisions,
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tracks_path.parent.mkdir(parents=True, exist_ok=True)
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(summary_path, summary)
    tracks.to_csv(tracks_path, index=False, compression="gzip")
    decisions.to_csv(decisions_path, index=False, compression="gzip")
    save_stage(checkpoint, signature, outputs)
    return summary, tracks, decisions


def bootstrap_table(sequence_table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    rates = sorted(sequence_table.rate_bps_target.dropna().unique())
    for rate in rates:
        at_rate = sequence_table[np.isclose(sequence_table.rate_bps_target.astype(float), float(rate), equal_nan=False)]
        tu = at_rate[at_rate.policy == "tu_update"].sort_values("sequence_id")
        if tu.empty:
            continue
        for baseline in sorted(set(at_rate.policy) - {"tu_update"}):
            other = at_rate[at_rate.policy == baseline].sort_values("sequence_id")
            merged = tu.merge(other, on="sequence_id", suffixes=("_tu", "_base"))
            for metric in ("AMOTA", "MOTA"):
                a = merged[f"{metric}_tu"].to_numpy(dtype=float)
                b = merged[f"{metric}_base"].to_numpy(dtype=float)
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
                        "rate_bps_target": float(rate),
                        "baseline": baseline,
                        "metric": metric,
                        "direction": "TU-Update minus baseline",
                        **result,
                    }
                )
    return pd.DataFrame(rows)


def frontier_bootstrap_table(sequence_table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Paired sequence bootstrap of normalized tracking frontier area.

    All rank policies share the same pre-registered target-rate grid.  For each
    sequence, AMOTA/MOTA is integrated over that grid and normalized by the
    rate span, yielding a metric in the original tracking units.
    """
    rows = []
    ranked = sequence_table[sequence_table["rate_bps_target"].notna()].copy()
    if ranked.empty:
        return pd.DataFrame()
    baselines = sorted(set(ranked["policy"]) - {"tu_update"})
    for baseline in baselines:
        seq_diffs = {"AMOTA": [], "MOTA": []}
        n_rates_seen = []
        sequences = sorted(
            set(ranked.loc[ranked.policy == "tu_update", "sequence_id"].astype(str))
            & set(ranked.loc[ranked.policy == baseline, "sequence_id"].astype(str))
        )
        for sequence in sequences:
            tu = ranked[(ranked.policy == "tu_update") & (ranked.sequence_id.astype(str) == sequence)]
            other = ranked[(ranked.policy == baseline) & (ranked.sequence_id.astype(str) == sequence)]
            merged = tu.merge(other, on="rate_bps_target", suffixes=("_tu", "_base"))
            merged = merged.sort_values("rate_bps_target")
            if merged.empty:
                continue
            x = merged["rate_bps_target"].to_numpy(dtype=float)
            n_rates_seen.append(len(x))
            for metric in ("AMOTA", "MOTA"):
                y_tu = merged[f"{metric}_tu"].to_numpy(dtype=float)
                y_base = merged[f"{metric}_base"].to_numpy(dtype=float)
                mask = np.isfinite(x) & np.isfinite(y_tu) & np.isfinite(y_base)
                if not mask.any():
                    continue
                xx, aa, bb = x[mask], y_tu[mask], y_base[mask]
                if len(xx) == 1 or np.isclose(xx[-1], xx[0]):
                    tu_auc = float(np.mean(aa))
                    base_auc = float(np.mean(bb))
                else:
                    span = float(xx[-1] - xx[0])
                    tu_auc = float(np.trapezoid(aa, xx) / span)
                    base_auc = float(np.trapezoid(bb, xx) / span)
                seq_diffs[metric].append((tu_auc, base_auc))
        for metric, pairs in seq_diffs.items():
            if not pairs:
                continue
            a = np.asarray([v[0] for v in pairs], dtype=float)
            b = np.asarray([v[1] for v in pairs], dtype=float)
            result = paired_bootstrap(
                a, b,
                int(cfg["statistics"]["bootstrap_samples"]),
                float(cfg["statistics"]["confidence_level"]),
                int(cfg["seed"]),
            )
            rates = sorted(ranked["rate_bps_target"].dropna().astype(float).unique())
            rows.append(
                {
                    "baseline": baseline,
                    "metric": f"normalized_frontier_{metric}",
                    "direction": "TU-Update minus baseline",
                    "rate_min_bps": float(rates[0]) if rates else np.nan,
                    "rate_max_bps": float(rates[-1]) if rates else np.nan,
                    "n_rate_points": int(min(n_rates_seen)) if n_rates_seen else 0,
                    **result,
                }
            )
    return pd.DataFrame(rows)



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Locked Task-Utility V2U experiment with checkpoints and paper CSV outputs."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-channel", action="store_true")
    parser.add_argument("--stop-after", choices=["CP2", "CP3", "CP4", "CP6", "CP7", "CP8"], default="CP8")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    observations = read_table(args.observations, string_columns=("split", "sequence_id", "timestamp", "source_object_id"))
    ground_truth = read_table(args.ground_truth, string_columns=("split", "sequence_id", "timestamp", "object_id"))
    validate_tables(observations, ground_truth)
    observations, ground_truth, split_protocol = assign_dev_splits(observations, ground_truth)
    args.output.mkdir(parents=True, exist_ok=True)
    codec = ObjectSemanticCodec(CodecConfig(**cfg["codec"]))
    if codec.payload_bits != 208:
        raise ValueError(f"Paper protocol requires a 208-bit semantic packet; config gives {codec.payload_bits} bits.")
    cfg_eval = tracking_cfg(cfg)
    data_config_signature = dataframe_signature(observations, ground_truth, cfg=cfg)
    source_signature = code_signature()
    run_signature = hashlib.sha256(
        f"{data_config_signature}|{source_signature}".encode("utf-8")
    ).hexdigest()

    # CP1 - protocol audit and immutable run signature.
    cp1 = args.output / "CP1_input"
    manifest_path = cp1 / "CP1_split_manifest.csv"
    signature_path = cp1 / "CP1_run_signature.json"
    manifest = split_manifest(observations, ground_truth)
    write_csv(manifest, manifest_path)
    overlap = manifest.groupby("sequence_id").split.nunique().max() > 1
    atomic_json(
        signature_path,
        {
            "signature": run_signature,
            "data_config_signature": data_config_signature,
            "source_signature": source_signature,
            "split_protocol": split_protocol,
            "sequence_overlap": bool(overlap),
            "packet_bits": int(codec.payload_bits),
            "observations": int(len(observations)),
            "ground_truth": int(len(ground_truth)),
        },
    )
    if overlap:
        raise ValueError("Sequence leakage detected in CP1.")

    # CP2 - counterfactual components independent of lambda_ID.
    cp2 = args.output / "CP2_candidates"
    candidate_path = cp2 / "CP2_task_candidate_components.csv.gz"
    cp2_checkpoint = cp2 / "checkpoint.json"
    if stage_valid(cp2_checkpoint, run_signature, [candidate_path], args.resume):
        candidates = pd.read_csv(candidate_path)
    else:
        candidates = build_task_candidates(observations, ground_truth, cfg, codec)
        write_csv(candidates, candidate_path, gzip=True)
        save_stage(cp2_checkpoint, run_signature, [candidate_path], {"n_candidates": int(len(candidates))})
    if args.stop_after == "CP2":
        print(f"Stopped after CP2: {args.output}")
        return

    # CP3 - lambda_ID is selected on validation only, never on held-out sequences.
    cp3 = args.output / "CP3_weight_lock"
    sensitivity_path = cp3 / "CP3_weight_sensitivity.csv"
    lock_path = cp3 / "CP3_locked_weights.json"
    cp3_checkpoint = cp3 / "checkpoint.json"
    task_cfg = cfg["task_utility"]
    if stage_valid(cp3_checkpoint, run_signature, [sensitivity_path, lock_path], args.resume):
        sensitivity = pd.read_csv(sensitivity_path)
        locked = json.loads(lock_path.read_text(encoding="utf-8"))
        selected_id_weight = float(locked["lambda_id"])
    else:
        val_obs = observations[observations.split == "val"]
        val_gt = ground_truth[ground_truth.split == "val"]
        rows = []
        for id_weight in task_cfg["id_weight_grid"]:
            weights = TaskUtilityWeights(
                fn=float(task_cfg["lambda_fn"]),
                fp=float(task_cfg["lambda_fp"]),
                ids=float(id_weight),
                localization=float(task_cfg["lambda_localization"]),
            )
            weighted = add_task_target(candidates, weights, float(task_cfg.get("beneficial_threshold", 0.0)))
            model, report, _ = fit_regressor(
                weighted,
                cfg,
                "utility_task",
                feature_columns=TASK_UTILITY_FEATURE_COLUMNS,
                beneficial_column="beneficial_task",
            )
            summary, tracks, _ = replay_budget_policy(
                "tu_update",
                val_obs,
                val_gt,
                cfg,
                codec,
                float(task_cfg["calibration_rate_bps"]),
                model=model,
                feature_columns=TASK_UTILITY_FEATURE_COLUMNS,
                collect_tracks=True,
                collect_decisions=False,
            )
            try:
                tracking, _ = evaluate_policy_tracks(tracks, val_gt, cfg_eval)
            except ValueError:
                tracking = {"AMOTA": np.nan, "MOTA": np.nan}
            rows.append(
                {
                    "lambda_fn": weights.fn,
                    "lambda_fp": weights.fp,
                    "lambda_id": weights.ids,
                    "lambda_localization": weights.localization,
                    "validation_spearman": report["validation_spearman"],
                    "validation_auroc": report["validation_auroc"],
                    "validation_AMOTA": tracking.get("AMOTA"),
                    "validation_MOTA": tracking.get("MOTA"),
                    "validation_bitrate_bps": summary["bitrate_bps"],
                }
            )
        sensitivity = pd.DataFrame(rows)
        metric_col = "validation_" + str(task_cfg.get("calibration_metric", "AMOTA"))
        ranked = sensitivity.copy()
        ranked["_metric"] = pd.to_numeric(ranked[metric_col], errors="coerce").fillna(-np.inf)
        ranked["_mota"] = pd.to_numeric(ranked["validation_MOTA"], errors="coerce").fillna(-np.inf)
        ranked = ranked.sort_values(["_metric", "_mota", "lambda_id"], ascending=[False, False, True])
        selected_id_weight = float(ranked.iloc[0]["lambda_id"])
        write_csv(sensitivity, sensitivity_path)
        atomic_json(
            lock_path,
            {
                "lambda_fn": float(task_cfg["lambda_fn"]),
                "lambda_fp": float(task_cfg["lambda_fp"]),
                "lambda_id": selected_id_weight,
                "lambda_localization": float(task_cfg["lambda_localization"]),
                "selection_split": "val",
                "selection_metric": str(task_cfg.get("calibration_metric", "AMOTA")),
                "calibration_rate_bps": float(task_cfg["calibration_rate_bps"]),
            },
        )
        save_stage(cp3_checkpoint, run_signature, [sensitivity_path, lock_path])

    locked_weights = TaskUtilityWeights(
        fn=float(task_cfg["lambda_fn"]),
        fp=float(task_cfg["lambda_fp"]),
        ids=selected_id_weight,
        localization=float(task_cfg["lambda_localization"]),
    )
    candidates = add_task_target(candidates, locked_weights, float(task_cfg.get("beneficial_threshold", 0.0)))
    locked_candidate_path = cp3 / "CP3_candidates_locked.csv.gz"
    write_csv(candidates, locked_candidate_path, gzip=True)
    if args.stop_after == "CP3":
        print(f"Stopped after CP3: {args.output}")
        return

    # CP4 - train TU and legacy-position predictors; export RQ1 validity.
    cp4 = args.output / "CP4_models"
    tu_model_path = cp4 / "CP4_tu_model.joblib"
    legacy_model_path = cp4 / "CP4_legacy_position_model.joblib"
    validity_path = cp4 / "CP4_utility_validity.csv"
    val_scores_path = cp4 / "CP4_validation_scores.csv.gz"
    report_path = cp4 / "CP4_predictor_reports.csv"
    calibration_path = cp4 / "CP4_utility_calibration.csv"
    cp4_checkpoint = cp4 / "checkpoint.json"
    cp4_outputs = [tu_model_path, legacy_model_path, validity_path, val_scores_path, report_path, calibration_path]
    if stage_valid(cp4_checkpoint, run_signature, cp4_outputs, args.resume):
        tu_bundle = joblib.load(tu_model_path)
        legacy_bundle = joblib.load(legacy_model_path)
        tu_model, legacy_model = tu_bundle["model"], legacy_bundle["model"]
        validity = pd.read_csv(validity_path)
        val_scores = pd.read_csv(val_scores_path)
        calibration = pd.read_csv(calibration_path)
    else:
        tu_model, tu_report, _ = fit_regressor(
            candidates,
            cfg,
            "utility_task",
            output=tu_model_path,
            feature_columns=TASK_UTILITY_FEATURE_COLUMNS,
            beneficial_column="beneficial_task",
        )
        legacy_model, legacy_report, _ = fit_regressor(
            candidates,
            cfg,
            "utility_position",
            output=legacy_model_path,
            feature_columns=TASK_UTILITY_FEATURE_COLUMNS,
            validation_target_column="utility_task",
            beneficial_column="beneficial_task",
        )
        validity, val_scores = validation_proxy_table(candidates, tu_model, legacy_model, locked_weights)
        write_csv(validity, validity_path)
        write_csv(val_scores, val_scores_path, gzip=True)
        calibration = calibration_table(
            val_scores, bins=int(task_cfg.get("calibration_bins", 10))
        )
        write_csv(calibration, calibration_path)
        write_csv(pd.DataFrame([{"model": "tu_update", **tu_report}, {"model": "legacy_position", **legacy_report}]), report_path)
        save_stage(cp4_checkpoint, run_signature, cp4_outputs)
    if args.stop_after == "CP4":
        print(f"Stopped after CP4: {args.output}")
        return

    # CP5/CP6 - held-out budget sweep, standard tracking metrics, paired sequence bootstrap.
    test_obs = observations[observations.split == "test"]
    test_gt = ground_truth[ground_truth.split == "test"]
    if test_obs.empty or test_gt.empty:
        raise ValueError("Held-out test role is empty. Do not run paper evaluation without sequence-disjoint test data.")
    cp5 = args.output / "CP5_budget_replay"
    cp6 = args.output / "CP6_tracking_statistics"
    budget_summary_path = cp5 / "CP5_budget_sweep_summary.csv"
    sequence_path = cp6 / "CP6_budget_sequence_metrics.csv"
    tracking_path = cp6 / "CP6_budget_tracking_metrics.csv"
    bootstrap_path = cp6 / "CP6_paired_bootstrap.csv"
    frontier_bootstrap_path = cp6 / "CP6_frontier_bootstrap.csv"
    frontier_path = cp6 / "CP6_frontier.csv"

    aggregate_rows = []
    tracking_rows = []
    sequence_rows = []
    replay_specs = [("receiver_only", None), ("all_object", None)]
    for rate in task_cfg["semantic_rate_sweep_bps"]:
        for policy in task_cfg["rank_policies"]:
            replay_specs.append((str(policy), float(rate)))
    for policy, rate in replay_specs:
        model = None
        if policy == "tu_update":
            model = tu_model
        elif policy == "legacy_position":
            model = legacy_model
        replay_signature = f"{run_signature}|{policy}|{rate}"
        summary, tracks, decisions = run_replay_checkpoint(
            policy,
            rate,
            test_obs,
            test_gt,
            cfg,
            codec,
            model,
            TASK_UTILITY_FEATURE_COLUMNS,
            cp5,
            replay_signature,
            args.resume,
            collect_decisions=True,
        )
        aggregate_rows.append(summary)
        key = replay_key(policy, rate)
        trk_summary_path = cp6 / "summary_checkpoints" / f"{key}.json"
        curve_path = cp6 / "tracking_curves" / f"{key}.csv"
        seq_metric_path = cp6 / "sequence_checkpoints" / f"{key}.csv"
        trk_checkpoint = cp6 / "checkpoints" / f"{key}.json"
        trk_outputs = [trk_summary_path, curve_path, seq_metric_path]
        if stage_valid(trk_checkpoint, replay_signature, trk_outputs, args.resume):
            track_summary = json.loads(trk_summary_path.read_text(encoding="utf-8"))
            seq_metrics = pd.read_csv(seq_metric_path)
        else:
            track_summary, curve = evaluate_policy_tracks(tracks, test_gt, cfg_eval)
            trk_summary_path.parent.mkdir(parents=True, exist_ok=True)
            curve_path.parent.mkdir(parents=True, exist_ok=True)
            seq_metric_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(trk_summary_path, track_summary)
            curve.to_csv(curve_path, index=False)
            seq_metrics = sequence_metrics(
                tracks, decisions, test_gt, test_obs, cfg_eval,
                float(cfg["dataset"]["frame_dt"]), int(codec.payload_bits),
                policy, rate,
            )
            seq_metrics.to_csv(seq_metric_path, index=False)
            save_stage(trk_checkpoint, replay_signature, trk_outputs)
        tracking_rows.append({"policy": policy, "rate_bps_target": rate, **track_summary})
        sequence_rows.append(seq_metrics)
    aggregate = pd.DataFrame(aggregate_rows)
    tracking = pd.DataFrame(tracking_rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        sequences = pd.concat(sequence_rows, ignore_index=True)
    merged = aggregate.merge(tracking, on=["policy", "rate_bps_target"], how="left", validate="one_to_one")
    write_csv(aggregate, budget_summary_path)
    write_csv(tracking, tracking_path)
    write_csv(sequences, sequence_path)
    boot = bootstrap_table(sequences, cfg)
    write_csv(boot, bootstrap_path)
    frontier_boot = frontier_bootstrap_table(sequences, cfg)
    write_csv(frontier_boot, frontier_bootstrap_path)
    frontier = merged.sort_values(["policy", "rate_bps_target"], na_position="first")
    write_csv(frontier, frontier_path)
    if args.stop_after == "CP6":
        print(f"Stopped after CP6: {args.output}")
        return

    # CP7 - TU-Update robustness at the pre-registered primary budget; scheduler is unchanged.
    cp7 = args.output / "CP7_channel_robustness"
    cp7.mkdir(parents=True, exist_ok=True)
    channel_path = cp7 / "CP7_channel_robustness.csv"
    channel_seq_path = cp7 / "CP7_channel_sequence_metrics.csv"
    channel_boot_path = cp7 / "CP7_channel_bootstrap.csv"
    if not args.skip_channel:
        channel_rows = []
        channel_seq_rows = []
        primary_rate = float(task_cfg["primary_rate_bps"])
        for delay in cfg["channel"].get("delay_sweep_ms", [cfg["channel"]["default_delay_ms"]]):
            for loss in cfg["channel"].get("packet_loss_sweep", [cfg["channel"]["default_packet_loss"]]):
                scenario_obs = test_obs.copy()
                scenario_obs["delay_ms"] = float(delay)
                scenario_obs["p_loss"] = float(loss)
                scenario_key = f"delay_{float(delay):g}_loss_{float(loss):g}"
                signature = f"{run_signature}|channel|{scenario_key}|{primary_rate}"
                scenario_dir = cp7 / scenario_key
                summary, tracks, decisions = run_replay_checkpoint(
                    "tu_update",
                    primary_rate,
                    scenario_obs,
                    test_gt,
                    cfg,
                    codec,
                    tu_model,
                    TASK_UTILITY_FEATURE_COLUMNS,
                    scenario_dir,
                    signature,
                    args.resume,
                    collect_decisions=True,
                )
                trk_path = scenario_dir / "CP7_tracking_summary.json"
                seq_path = scenario_dir / "CP7_sequence_metrics.csv"
                trk_checkpoint = scenario_dir / "tracking_checkpoint.json"
                if stage_valid(trk_checkpoint, signature, [trk_path, seq_path], args.resume):
                    trk = json.loads(trk_path.read_text(encoding="utf-8"))
                    seq = pd.read_csv(seq_path)
                else:
                    trk, _ = evaluate_policy_tracks(tracks, test_gt, cfg_eval)
                    seq = sequence_metrics(
                        tracks, decisions, test_gt, scenario_obs, cfg_eval,
                        float(cfg["dataset"]["frame_dt"]), int(codec.payload_bits),
                        "tu_update", primary_rate,
                    )
                    atomic_json(trk_path, trk)
                    write_csv(seq, seq_path)
                    save_stage(trk_checkpoint, signature, [trk_path, seq_path])
                channel_rows.append({"delay_ms": delay, "p_loss": loss, **summary, **trk})
                seq = seq.copy()
                seq["delay_ms"] = float(delay)
                seq["p_loss"] = float(loss)
                channel_seq_rows.append(seq)
        channel = pd.DataFrame(channel_rows)
        channel_seq = pd.concat(channel_seq_rows, ignore_index=True)
        write_csv(channel, channel_path)
        write_csv(channel_seq, channel_seq_path)
        default_delay = float(cfg["channel"]["default_delay_ms"])
        default_loss = float(cfg["channel"]["default_packet_loss"])
        base = channel_seq[
            np.isclose(channel_seq.delay_ms, default_delay) & np.isclose(channel_seq.p_loss, default_loss)
        ].sort_values("sequence_id")
        ci_rows = []
        for (delay, loss), scenario in channel_seq.groupby(["delay_ms", "p_loss"]):
            scenario = scenario.sort_values("sequence_id")
            joined = base.merge(scenario, on="sequence_id", suffixes=("_base", "_scenario"))
            for metric in ("AMOTA", "MOTA"):
                a = joined[f"{metric}_scenario"].to_numpy(dtype=float)
                b = joined[f"{metric}_base"].to_numpy(dtype=float)
                mask = np.isfinite(a) & np.isfinite(b)
                if not mask.any():
                    continue
                ci_rows.append(
                    {
                        "delay_ms": float(delay),
                        "p_loss": float(loss),
                        "metric": metric,
                        "direction": "scenario minus default",
                        **paired_bootstrap(
                            a[mask], b[mask],
                            int(cfg["statistics"]["bootstrap_samples"]),
                            float(cfg["statistics"]["confidence_level"]),
                            int(cfg["seed"]),
                        ),
                    }
                )
        write_csv(pd.DataFrame(ci_rows), channel_boot_path)
    else:
        pd.DataFrame(columns=["delay_ms", "p_loss", "policy", "rate_bps_target", "AMOTA", "MOTA", "bitrate_bps"]).to_csv(channel_path, index=False)
        pd.DataFrame(columns=["sequence_id", "delay_ms", "p_loss", "policy", "rate_bps_target", "AMOTA", "MOTA", "bitrate_bps"]).to_csv(channel_seq_path, index=False)
        pd.DataFrame(columns=["delay_ms", "p_loss", "metric", "direction", "mean_difference", "ci_low", "ci_high"]).to_csv(channel_boot_path, index=False)
    if args.stop_after == "CP7":
        print(f"Stopped after CP7: {args.output}")
        return

    # CP8 - paper-ready tables and gates.  Gates report evidence; they never tune held-out results.
    cp8 = args.output / "CP8_paper_csv"
    cp8.mkdir(parents=True, exist_ok=True)
    validity.to_csv(cp8 / "Table_RQ1_utility_validity.csv", index=False)
    calibration.to_csv(cp8 / "Table_RQ1_utility_calibration.csv", index=False)
    primary_rate = float(task_cfg["primary_rate_bps"])
    primary = frontier[
        frontier.rate_bps_target.isna() | np.isclose(frontier.rate_bps_target.fillna(-1), primary_rate)
    ].copy()
    primary.to_csv(cp8 / "Table_RQ2_primary_budget.csv", index=False)
    frontier_boot.to_csv(cp8 / "Table_RQ2_frontier_bootstrap.csv", index=False)
    tracking.to_csv(cp8 / "Table_RQ3_tracking_metrics.csv", index=False)
    report_rates = [float(v) for v in task_cfg.get("report_operating_points_bps", [])]
    selected_tracking = tracking[
        tracking["rate_bps_target"].isna()
        | tracking["rate_bps_target"].apply(
            lambda value: any(np.isclose(float(value), r) for r in report_rates) if pd.notna(value) else False
        )
    ].copy()
    selected_tracking.to_csv(cp8 / "Table_RQ3_selected_operating_points.csv", index=False)
    if (not args.skip_channel) and channel_path.exists():
        pd.read_csv(channel_path).to_csv(cp8 / "Table_RQ4_channel_robustness.csv", index=False)
    else:
        pd.DataFrame(columns=["delay_ms","p_loss","policy","rate_bps_target","AMOTA","MOTA","bitrate_bps"]).to_csv(cp8 / "Table_RQ4_channel_robustness.csv", index=False)
    boot.to_csv(cp8 / "Table_bootstrap_CI.csv", index=False)
    sensitivity.to_csv(cp8 / "Table_weight_sensitivity.csv", index=False)

    tu_valid = validity[validity.value_function == "tu_predictor"].iloc[0]
    primary_ci = boot[
        np.isclose(boot.rate_bps_target, primary_rate)
        & (boot.metric == "AMOTA")
        & boot.baseline.isin(task_cfg.get("primary_competitors", []))
    ]
    competitor_pass = {
        str(row.baseline): bool(float(row.ci_low) > 0.0)
        for row in primary_ci.itertuples(index=False)
    }
    frontier_ci = frontier_boot[
        (frontier_boot.metric == "normalized_frontier_AMOTA")
        & frontier_boot.baseline.isin(task_cfg.get("primary_competitors", []))
    ]
    frontier_pass = {
        str(row.baseline): bool(float(row.ci_low) > 0.0)
        for row in frontier_ci.itertuples(index=False)
    }
    receiver = tracking[tracking.policy == "receiver_only"]
    all_obj = tracking[tracking.policy == "all_object"]
    gates = {
        "G0_no_sequence_leakage": not bool(overlap),
        "G1_packet_is_exactly_208_bits": int(codec.payload_bits) == 208,
        "G2_weight_locked_on_validation_only": True,
        "G3_task_utility_predictable": (
            pd.notna(tu_valid.spearman_vs_task_utility)
            and pd.notna(tu_valid.auroc_beneficial_task)
            and float(tu_valid.spearman_vs_task_utility) >= float(task_cfg["minimum_spearman"])
            and float(tu_valid.auroc_beneficial_task) >= float(task_cfg["minimum_auroc"])
        ),
        "G4_all_object_improves_receiver_only_AMOTA": (
            not receiver.empty and not all_obj.empty and float(all_obj.iloc[0].AMOTA) > float(receiver.iloc[0].AMOTA)
        ),
        "G5_reference_rate_AMOTA_CI_positive_vs_competitors": competitor_pass,
        "G6_frontier_AMOTA_CI_positive_vs_competitors": frontier_pass,
        "G6_frontier_claim_pass": bool(frontier_pass) and all(frontier_pass.values()),
        "G7_channel_results_generated": (not args.skip_channel),
        "locked_lambda_id": selected_id_weight,
        "primary_rate_bps": primary_rate,
        "signature": run_signature,
    }
    atomic_json(cp8 / "CP8_gates.json", gates)
    pd.DataFrame(
        [{"gate": key, "value": json.dumps(value) if isinstance(value, (dict, list)) else value} for key, value in gates.items()]
    ).to_csv(cp8 / "CP8_gate_summary.csv", index=False)
    atomic_json(
        args.output / "RUN_COMPLETE.json",
        {
            "signature": run_signature,
            "data_config_signature": data_config_signature,
            "source_signature": source_signature,
            "packet_bits": int(codec.payload_bits),
            "locked_lambda_id": selected_id_weight,
            "primary_rate_bps": primary_rate,
            "paper_csv_dir": str(cp8),
            "complete": True,
        },
    )
    print(f"Task-utility experiment complete: {args.output}")


if __name__ == "__main__":
    main()
