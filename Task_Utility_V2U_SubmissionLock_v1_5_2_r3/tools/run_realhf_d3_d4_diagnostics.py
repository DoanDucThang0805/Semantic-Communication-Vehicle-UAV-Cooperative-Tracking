#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.advanced_diagnostics import (
    replay_sequential_set_oracle,
    replay_temporal_oracle,
)
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.schema import validate_tables
from rba_v2u.statistics import paired_bootstrap
from rba_v2u.table_io import read_table
from rba_v2u.task_experiment import replay_budget_policy, replay_oracle_task_policy
from rba_v2u.task_utility import TaskUtilityWeights
from rba_v2u.tracking_evaluation import TrackingEvalConfig, evaluate_tracking


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp')
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def diagnostic_signature(config: Path, observations: Path, ground_truth: Path) -> dict:
    code_paths = [
        Path(__file__),
        ROOT / "src/rba_v2u/advanced_diagnostics.py",
        ROOT / "src/rba_v2u/task_experiment.py",
        ROOT / "src/rba_v2u/tracker.py",
    ]
    components = {
        "config_sha256": sha256_file(config),
        "observations_sha256": sha256_file(observations),
        "ground_truth_sha256": sha256_file(ground_truth),
        "code_sha256": hashlib.sha256(
            "".join(sha256_file(x) for x in code_paths).encode("ascii")
        ).hexdigest(),
    }
    components["run_signature"] = hashlib.sha256(
        json.dumps(components, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return components


def load_required(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def tracking_cfg(cfg: dict) -> TrackingEvalConfig:
    t = cfg["tracking_evaluation"]
    bounds = t.get("evaluation_range_xy", cfg.get("dataset", {}).get("evaluation_range_xy"))
    return TrackingEvalConfig(
        gt_classes=tuple(str(v).lower() for v in t.get("gt_classes", ["car", "truck"])),
        prediction_classes=tuple(str(v).lower() for v in t.get("prediction_classes", ["vehicle", "car", "truck"])),
        min_iou=float(t.get("min_iou", 0.25)),
        recall_sample_points=int(t.get("recall_sample_points", 41)),
        evaluation_range_xy=tuple(map(float, bounds)) if bounds is not None else None,
    )


def empty_tracks() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "sequence_id", "frame_id", "track_id", "class_name", "x", "y", "z",
        "length", "width", "height", "yaw", "confidence"
    ])


def eval_summary(tracks: pd.DataFrame, gt: pd.DataFrame, ecfg: TrackingEvalConfig) -> dict:
    summary, _ = evaluate_tracking(tracks if not tracks.empty else empty_tracks(), gt, ecfg)
    return summary


def seq_metrics(
    policy: str,
    rate: float,
    tracks: pd.DataFrame,
    decisions: pd.DataFrame,
    gt: pd.DataFrame,
    obs: pd.DataFrame,
    ecfg: TrackingEvalConfig,
    frame_dt: float,
    packet_bits: int,
) -> pd.DataFrame:
    rows = []
    sequences = sorted(set(gt.sequence_id.astype(str)) | set(obs.sequence_id.astype(str)))
    for seq in sequences:
        sgt = gt[gt.sequence_id.astype(str) == seq]
        sobs = obs[obs.sequence_id.astype(str) == seq]
        stracks = tracks[tracks.sequence_id.astype(str) == seq] if not tracks.empty else tracks
        sdec = decisions[decisions.sequence_id.astype(str) == seq] if not decisions.empty else decisions
        try:
            metrics = eval_summary(stracks, sgt, ecfg)
        except Exception:
            metrics = {k: np.nan for k in ("AMOTA","AMOTP","sAMOTA","MOTA","MOTP","MT","ML","IDS","FRAG","FP","FN","TP")}
        frames = len(set(sobs.frame_id.astype(int)) | set(sgt.frame_id.astype(int)))
        n_sent = int(sdec.selected.sum()) if not sdec.empty and "selected" in sdec else 0
        rows.append({
            "policy": policy,
            "rate_bps_target": float(rate),
            "sequence_id": seq,
            "n_frames": int(frames),
            "n_sent": n_sent,
            "bitrate_bps": n_sent * packet_bits / max(frames * frame_dt, 1e-12),
            **metrics,
        })
    return pd.DataFrame(rows)


def paired_ci(seq_table: pd.DataFrame, method: str, baseline: str, rate: float, metric: str, cfg: dict) -> dict | None:
    aa = seq_table[(seq_table.policy == method) & np.isclose(seq_table.rate_bps_target, rate)]
    bb = seq_table[(seq_table.policy == baseline) & np.isclose(seq_table.rate_bps_target, rate)]
    merged = aa.merge(bb, on="sequence_id", suffixes=("_m", "_b"))
    if merged.empty:
        return None
    a = merged[f"{metric}_m"].to_numpy(float)
    b = merged[f"{metric}_b"].to_numpy(float)
    mask = np.isfinite(a) & np.isfinite(b)
    if not mask.any():
        return None
    out = paired_bootstrap(
        a[mask], b[mask],
        int(cfg["statistics"]["bootstrap_samples"]),
        float(cfg["statistics"]["confidence_level"]),
        int(cfg["seed"]),
    )
    return {
        "method": method,
        "baseline": baseline,
        "metric": metric,
        "rate_bps_target": float(rate),
        "n_sequences": int(mask.sum()),
        **out,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Real-HF development diagnostics after D1/D2: D3 recomputes marginal "
            "utility for the selected object set; D4 measures discounted temporal "
            "tracking consequence. Ground truth is used online only in diagnostics."
        )
    )
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--ground-truth", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", choices=["R5", "R6", "R7"], default="R7")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    obs = read_table(args.observations, string_columns=("split","sequence_id","timestamp","source_object_id"))
    gt = read_table(args.ground_truth, string_columns=("split","sequence_id","timestamp","object_id"))
    validate_tables(obs, gt)
    dcfg = cfg.get("diagnostics_v1_3", {})
    split = str(dcfg.get("diagnostic_split", "val"))
    if split == "test":
        raise ValueError("D3/D4 may not run on the fresh official-test confirmation split.")
    dev_obs = obs[obs.split.astype(str) == split].copy()
    dev_gt = gt[gt.split.astype(str) == split].copy()
    if dev_obs.empty or dev_gt.empty:
        raise ValueError(f"Diagnostic split {split!r} is empty.")

    codec = ObjectSemanticCodec(CodecConfig(**cfg["codec"]))
    if codec.payload_bits != 208:
        raise ValueError("Real-HF v1.3 keeps the 208-bit semantic packet.")
    weights = TaskUtilityWeights(
        fn=float(cfg["task_utility"]["lambda_fn"]),
        fp=float(cfg["task_utility"]["lambda_fp"]),
        ids=float(dcfg.get("id_weight", 0.0)),
        localization=float(cfg["task_utility"]["lambda_localization"]),
    )
    rates = [float(x) for x in dcfg.get("diagnostic_rates_bps", [100,140,300,900])]
    primary_rate = float(cfg["task_utility"].get("primary_rate_bps", 140))
    if primary_rate not in rates:
        rates.append(primary_rate)
        rates = sorted(set(rates))
    horizon = int(dcfg.get("temporal_horizon_frames", 5))
    gamma = float(dcfg.get("temporal_gamma", 0.9))
    positive_only = bool(dcfg.get("positive_only", True))
    baselines = [str(x) for x in dcfg.get("compare_policies", ["uncertainty","innovation","kld","ecd"])]
    ecfg = tracking_cfg(cfg)
    frame_dt = float(cfg["dataset"]["frame_dt"])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    sig = diagnostic_signature(args.config, args.observations, args.ground_truth)
    sig_path = out / "R5_diagnostic_signature.json"
    if sig_path.exists():
        previous = json.loads(sig_path.read_text(encoding="utf-8"))
        if previous.get("run_signature") != sig["run_signature"]:
            if args.resume:
                raise ValueError(
                    "--resume refused: config/input/code signature changed. Use a new output directory."
                )
    sig_path.write_text(json.dumps(sig, indent=2), encoding="utf-8")
    complete_path = out / "REALHF_DIAGNOSTICS_COMPLETE.json"
    if args.resume and complete_path.exists() and args.stop_after == "R7":
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("run_signature") == sig["run_signature"]:
            print(json.dumps(complete, indent=2))
            return

    audit = {
        "checkpoint": "R5_PRECHECK",
        "diagnostic_split": split,
        "fresh_test_used": False,
        "n_sequences": int(len(set(dev_obs.sequence_id.astype(str)) | set(dev_gt.sequence_id.astype(str)))),
        "n_observations": int(len(dev_obs)),
        "n_ground_truth": int(len(dev_gt)),
        "packet_bits": 208,
        "external_update_mode": cfg.get("tracker", {}).get("external_update_mode", "batch_hungarian"),
        "id_weight": float(weights.ids),
        "run_signature": sig["run_signature"],
        "rates_bps": rates,
        "pass": True,
    }
    (out / "R5_precheck.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    all_seq = []
    aggregate_rows = []

    # R5: D1 reference and D3 set-aware oracle.
    r5dir = out / "R5_D3_set_oracle"
    r5dir.mkdir(exist_ok=True)
    r5_d1_csv = r5dir / "R5_D1_reference_summary.csv"
    r5_d3_csv = r5dir / "R5_D3_summary_all_rates.csv"
    r5_seq_csv = r5dir / "R5_sequence_metrics_all_rates.csv"
    r5_dec_csv = r5dir / "R5_D3_primary_decisions.csv"
    r5_ready = all(x.is_file() for x in (r5_d1_csv, r5_d3_csv, r5_seq_csv, r5_dec_csv))
    if args.resume and r5_ready:
        d1_df = load_required(r5_d1_csv)
        d3_df = load_required(r5_d3_csv)
        r5_seq_df = load_required(r5_seq_csv)
        d1_rows = d1_df.to_dict("records")
        d3_rows = d3_df.to_dict("records")
        all_seq.append(r5_seq_df)
    else:
        d1_rows = []; d3_rows = []; r5_seq_parts = []
        for rate in rates:
            d1_summary, d1_tracks, d1_dec = replay_oracle_task_policy(
                dev_obs, dev_gt, cfg, codec, rate, weights,
                collect_tracks=True, collect_decisions=True, positive_only=positive_only,
            )
            d3_summary, d3_tracks, d3_dec = replay_sequential_set_oracle(
                dev_obs, dev_gt, cfg, codec, rate, weights, positive_only=positive_only,
            )
            d1_metric = eval_summary(d1_tracks, dev_gt, ecfg)
            d3_metric = eval_summary(d3_tracks, dev_gt, ecfg)
            d1_rows.append({**d1_summary, **d1_metric})
            d3_rows.append({**d3_summary, **d3_metric})
            r5_seq_parts.append(seq_metrics("d1_oracle_task", rate, d1_tracks, d1_dec, dev_gt, dev_obs, ecfg, frame_dt, 208))
            r5_seq_parts.append(seq_metrics("d3_sequential_set_oracle", rate, d3_tracks, d3_dec, dev_gt, dev_obs, ecfg, frame_dt, 208))
            if math.isclose(rate, primary_rate):
                write_csv(d3_dec, r5_dec_csv)
        write_csv(pd.DataFrame(d1_rows), r5_d1_csv)
        write_csv(pd.DataFrame(d3_rows), r5_d3_csv)
        r5_seq_df = pd.concat(r5_seq_parts, ignore_index=True)
        write_csv(r5_seq_df, r5_seq_csv)
        all_seq.append(r5_seq_df)
    aggregate_rows.extend(d1_rows); aggregate_rows.extend(d3_rows)
    if args.stop_after == "R5":
        return

    # R6: temporal oracle.
    r6dir = out / "R6_D4_temporal_oracle"
    r6dir.mkdir(exist_ok=True)
    r6_sum_csv = r6dir / "R6_D4_summary_all_rates.csv"
    r6_seq_csv = r6dir / "R6_sequence_metrics_all_rates.csv"
    r6_dec_csv = r6dir / "R6_D4_primary_decisions.csv"
    r6_ready = all(x.is_file() for x in (r6_sum_csv, r6_seq_csv, r6_dec_csv))
    if args.resume and r6_ready:
        d4_df = load_required(r6_sum_csv)
        d4_rows = d4_df.to_dict("records")
        all_seq.append(load_required(r6_seq_csv))
    else:
        d4_rows = []; r6_seq_parts = []
        for rate in rates:
            d4_summary, d4_tracks, d4_dec = replay_temporal_oracle(
                dev_obs, dev_gt, cfg, codec, rate, weights,
                horizon_frames=horizon, gamma=gamma, positive_only=positive_only,
            )
            d4_metric = eval_summary(d4_tracks, dev_gt, ecfg)
            d4_rows.append({**d4_summary, **d4_metric})
            r6_seq_parts.append(seq_metrics("d4_temporal_oracle", rate, d4_tracks, d4_dec, dev_gt, dev_obs, ecfg, frame_dt, 208))
            if math.isclose(rate, primary_rate):
                write_csv(d4_dec, r6_dec_csv)
        write_csv(pd.DataFrame(d4_rows), r6_sum_csv)
        r6_seq_df = pd.concat(r6_seq_parts, ignore_index=True)
        write_csv(r6_seq_df, r6_seq_csv)
        all_seq.append(r6_seq_df)
    aggregate_rows.extend(d4_rows)
    if args.stop_after == "R6":
        return

    # R7: matched-budget baselines under the same receiver association rule.
    r7dir = out / "R7_decision"
    r7dir.mkdir(exist_ok=True)
    r7_base_csv = r7dir / "R7_baseline_summary_all_rates.csv"
    r7_base_seq_csv = r7dir / "R7_baseline_sequence_metrics.csv"
    r7_ready = r7_base_csv.is_file() and r7_base_seq_csv.is_file()
    if args.resume and r7_ready:
        baseline_df = load_required(r7_base_csv)
        baseline_rows = baseline_df.to_dict("records")
        all_seq.append(load_required(r7_base_seq_csv))
    else:
        baseline_rows = []; baseline_seq_parts = []
        for policy in baselines:
            for rate in rates:
                summary, tracks, decisions = replay_budget_policy(
                    policy, dev_obs, dev_gt, cfg, codec, rate,
                    collect_tracks=True, collect_decisions=True,
                    policy_options={"positive_only": False},
                )
                metric = eval_summary(tracks, dev_gt, ecfg)
                baseline_rows.append({**summary, **metric})
                baseline_seq_parts.append(seq_metrics(policy, rate, tracks, decisions, dev_gt, dev_obs, ecfg, frame_dt, 208))
        baseline_df = pd.DataFrame(baseline_rows)
        write_csv(baseline_df, r7_base_csv)
        baseline_seq_df = pd.concat(baseline_seq_parts, ignore_index=True)
        write_csv(baseline_seq_df, r7_base_seq_csv)
        all_seq.append(baseline_seq_df)
    aggregate_rows.extend(baseline_rows)

    seq_table = pd.concat(all_seq, ignore_index=True)
    write_csv(seq_table, r7dir / "R7_sequence_metrics_all_rates.csv")
    agg = pd.DataFrame(aggregate_rows)
    write_csv(agg, r7dir / "R7_all_policy_summary.csv")

    ci_rows = []
    comparisons = [
        ("d3_sequential_set_oracle", "d1_oracle_task"),
        ("d4_temporal_oracle", "d3_sequential_set_oracle"),
        ("d4_temporal_oracle", "d1_oracle_task"),
    ]
    comparisons += [("d3_sequential_set_oracle", b) for b in baselines]
    comparisons += [("d4_temporal_oracle", b) for b in baselines]
    for method, baseline in comparisons:
        for metric in ("AMOTA", "MOTA"):
            row = paired_ci(seq_table, method, baseline, primary_rate, metric, cfg)
            if row is not None:
                ci_rows.append(row)
    ci = pd.DataFrame(ci_rows)
    write_csv(ci, r7dir / "R7_primary_paired_CI.csv")

    primary = agg[np.isclose(agg.rate_bps_target.astype(float), primary_rate)].copy()
    write_csv(primary, r7dir / "R7_primary_rate_comparison.csv")

    def ci_value(method: str, baseline: str, metric: str = "AMOTA"):
        rows = ci[(ci.method == method) & (ci.baseline == baseline) & (ci.metric == metric)]
        if rows.empty:
            return None
        return rows.iloc[0]

    d3_d1 = ci_value("d3_sequential_set_oracle", "d1_oracle_task")
    d4_d3 = ci_value("d4_temporal_oracle", "d3_sequential_set_oracle")
    d4_comp = [ci_value("d4_temporal_oracle", b) for b in baselines]
    d3_comp = [ci_value("d3_sequential_set_oracle", b) for b in baselines]

    def mean_positive(row) -> bool:
        return row is not None and float(row.mean_difference) > 0.0

    def ci_positive(row) -> bool:
        return row is not None and float(row.ci_low) > 0.0

    d3_set_signal = mean_positive(d3_d1)
    d4_temporal_signal = mean_positive(d4_d3)
    d4_beats_all_mean = bool(d4_comp) and all(mean_positive(x) for x in d4_comp)
    d3_beats_all_mean = bool(d3_comp) and all(mean_positive(x) for x in d3_comp)

    if d4_temporal_signal and d4_beats_all_mean:
        action = "REDESIGN_TARGET_AS_TEMPORAL_TRACKING_CONSEQUENCE"
    elif d3_set_signal and d3_beats_all_mean:
        action = "KEEP_FRAME_TARGET_BUT_USE_SET_AWARE_SELECTION_AND_BATCH_ASSOCIATION"
    elif d3_set_signal or d4_temporal_signal:
        action = "TARGET_OR_SET_EFFECT_EXISTS_BUT_RECEIVER_FUSION_REMAINS_BLOCKER"
    else:
        action = "AUDIT_RECEIVER_ASSOCIATION_AND_TRACKER_BEFORE_NEW_PREDICTOR"

    decision = {
        "checkpoint": "R7_DIAGNOSTIC_DECISION",
        "diagnostic_only": True,
        "fresh_official_test_used": False,
        "primary_rate_bps": primary_rate,
        "run_signature": sig["run_signature"],
        "D3_vs_D1_mean_positive": d3_set_signal,
        "D3_vs_D1_CI_positive": ci_positive(d3_d1),
        "D4_vs_D3_mean_positive": d4_temporal_signal,
        "D4_vs_D3_CI_positive": ci_positive(d4_d3),
        "D3_beats_all_required_baselines_by_mean": d3_beats_all_mean,
        "D4_beats_all_required_baselines_by_mean": d4_beats_all_mean,
        "next_action": action,
        "rule": (
            "Do not open official test from this diagnostic. D3/D4 use ground truth online and only "
            "identify whether the next revision should target set interaction, temporal consequence, "
            "or receiver association/tracker behavior."
        ),
    }
    write_csv(pd.DataFrame([decision]), r7dir / "R7_diagnostic_decision.csv")
    (out / "REALHF_DIAGNOSTICS_COMPLETE.json").write_text(
        json.dumps({**decision, "complete": True}, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
