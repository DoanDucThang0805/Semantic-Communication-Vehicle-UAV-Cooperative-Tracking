#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.advanced_diagnostics import replay_temporal_oracle
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.causal_observations import audit_causal_velocities
from rba_v2u.schema import assert_no_policy_leakage, validate_tables
from rba_v2u.statistics import paired_bootstrap
from rba_v2u.table_io import read_table
from rba_v2u.task_experiment import replay_budget_policy
from rba_v2u.task_utility import TaskUtilityWeights
from rba_v2u.temporal_learning import (
    TEMPORAL_FEATURE_COLUMNS,
    TemporalLabelConfig,
    build_temporal_labels_for_sequence,
)
from rba_v2u.submission_predictor import (
    SUBMISSION_FEATURE_COLUMNS,
    REMOVED_ABSOLUTE_GEOMETRY,
    calibration_table,
    evaluate_submission_predictions,
    feature_importance_table,
    fit_submission_predictor,
    per_sequence_validity,
)
from rba_v2u.tracking_evaluation import TrackingEvalConfig, evaluate_tracking
from rba_v2u.submission_blend import branch_metrics


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    compression = "gzip" if path.name.endswith(".gz") else None
    df.to_csv(tmp, index=False, compression=compression)
    tmp.replace(path)


def atomic_model(bundle: dict, path: Path) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    joblib.dump(bundle, temporary)
    temporary.replace(path)


def stage_ok(path: Path, signature: str, required: list[Path], resume: bool) -> bool:
    if not resume or not path.exists() or not all(p.exists() for p in required):
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (bool(data.get("complete")) and data.get("signature") == signature
            and all(data.get("output_sha256", {}).get(str(p)) == sha256_file(p) for p in required))


def save_stage(path: Path, signature: str, outputs: list[Path], extra: dict | None = None) -> None:
    atomic_json(path, {
        "complete": True,
        "signature": signature,
        "outputs": [str(p) for p in outputs],
        "output_sha256": {str(p): sha256_file(p) for p in outputs},
        **(extra or {}),
    })


def code_signature() -> str:
    paths = [Path(__file__), *sorted((ROOT / "src/rba_v2u").glob("*.py"))]
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p.relative_to(ROOT)).encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def run_signature(config: Path, observations: Path, ground_truth: Path, labels: Path | None = None) -> dict:
    parts = {
        "config_sha256": sha256_file(config),
        "observations_sha256": sha256_file(observations),
        "ground_truth_sha256": sha256_file(ground_truth),
        "code_sha256": code_signature(),
    }
    provenance = observations.parent / 'causal_input_provenance.json'
    if provenance.exists():
        parts['causal_input_provenance_sha256'] = sha256_file(provenance)
    if labels is not None:
        if not Path(str(labels) + ".provenance.json").exists():
            raise ValueError("Older label tables lack v1.5.2-r3 provenance; omit --temporal-labels to regenerate.")
        parts["temporal_labels_sha256"] = sha256_file(labels)
        parts["label_provenance_sha256"] = sha256_file(Path(str(labels) + ".provenance.json"))
    parts["run_signature"] = hashlib.sha256(
        json.dumps(parts, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return parts


def protect_output(out: Path, signature: dict) -> None:
    path = out / "T0_run_signature.json"
    if path.exists():
        if json.loads(path.read_text()).get("run_signature") != signature["run_signature"]:
            raise ValueError("Code/config/input/labels changed: use a new output directory.")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty output has no run signature: use a new directory.")


def label_context(sig: dict, cfg: dict) -> dict:
    return {
        "observations_sha256": sig["observations_sha256"],
        "ground_truth_sha256": sig["ground_truth_sha256"],
        "code_sha256": sig["code_sha256"],
        "label_protocol_sha256": hashlib.sha256(json.dumps({
            key: cfg[key] for key in ("dataset", "codec", "tracker", "tracking_evaluation", "temporal_utility")
        }, sort_keys=True).encode()).hexdigest(),
    }


def audit_label_provenance(path: Path, context: dict) -> None:
    sidecar = Path(str(path) + ".provenance.json")
    if not sidecar.exists():
        raise ValueError("Reusable labels require v1.5.2-r3 provenance; regenerate older labels with the new features.")
    data = json.loads(sidecar.read_text())
    if data.get("context") != context or data.get("labels_sha256") != sha256_file(path):
        raise ValueError("Label provenance does not match input/code/protocol or label bytes.")


def tracking_cfg(cfg: dict) -> TrackingEvalConfig:
    t = cfg["tracking_evaluation"]
    bounds = t.get("evaluation_range_xy", cfg.get("dataset", {}).get("evaluation_range_xy"))
    return TrackingEvalConfig(
        gt_classes=tuple(str(x).lower() for x in t.get("gt_classes", ["car", "truck"])),
        prediction_classes=tuple(str(x).lower() for x in t.get("prediction_classes", ["vehicle", "car", "truck"])),
        min_iou=float(t.get("min_iou", 0.25)),
        recall_sample_points=int(t.get("recall_sample_points", 41)),
        evaluation_range_xy=tuple(map(float, bounds)) if bounds is not None else None,
    )


def empty_tracks() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "sequence_id", "frame_id", "track_id", "class_name", "x", "y", "z",
        "length", "width", "height", "yaw", "confidence",
    ])


def eval_tracks(tracks: pd.DataFrame, gt: pd.DataFrame, ecfg: TrackingEvalConfig) -> dict:
    summary, _ = evaluate_tracking(tracks if not tracks.empty else empty_tracks(), gt, ecfg)
    return summary


def sequence_metrics(
    policy: str,
    rate: float | None,
    tracks: pd.DataFrame,
    decisions: pd.DataFrame,
    gt: pd.DataFrame,
    observations: pd.DataFrame,
    ecfg: TrackingEvalConfig,
    frame_dt: float,
    packet_bits: int,
) -> pd.DataFrame:
    rows = []
    sequences = sorted(set(gt.sequence_id.astype(str)) | set(observations.sequence_id.astype(str)))
    for seq in sequences:
        sgt = gt[gt.sequence_id.astype(str) == seq]
        sobs = observations[observations.sequence_id.astype(str) == seq]
        stracks = tracks[tracks.sequence_id.astype(str) == seq] if not tracks.empty else tracks
        sdec = decisions[decisions.sequence_id.astype(str) == seq] if not decisions.empty else decisions
        metrics = eval_tracks(stracks, sgt, ecfg)
        frames = len(set(sobs.frame_id.astype(int)) | set(sgt.frame_id.astype(int)))
        n_sent = int(sdec.selected.sum()) if not sdec.empty and "selected" in sdec else 0
        n_delivered = int(sdec.delivered.sum()) if not sdec.empty and "delivered" in sdec else 0
        rows.append({
            "policy": policy,
            "rate_bps_target": np.nan if rate is None else float(rate),
            "sequence_id": str(seq),
            "n_frames": int(frames),
            "n_sent": n_sent,
            "n_delivered": n_delivered,
            "bitrate_bps": n_sent * packet_bits / max(frames * frame_dt, 1e-12),
            **metrics,
        })
    return pd.DataFrame(rows)


def replay_key(policy: str, rate: float | None) -> str:
    if rate is None:
        return policy
    return f"{policy}__{float(rate):010.3f}".replace(".", "p")


def run_policy_checkpoint(
    policy: str,
    rate: float | None,
    observations: pd.DataFrame,
    gt: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
    ecfg: TrackingEvalConfig,
    out_dir: Path,
    signature: str,
    resume: bool,
    model=None,
    features: list[str] | None = None,
    collect_primary_decisions: bool = False,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    key = replay_key(policy, rate)
    sdir = out_dir / "summaries"
    qdir = out_dir / "sequence_metrics"
    tdir = out_dir / "trajectories"
    ddir = out_dir / "decisions"
    cdir = out_dir / "checkpoints"
    for d in (sdir, qdir, tdir, ddir, cdir):
        d.mkdir(parents=True, exist_ok=True)
    summary_path = sdir / f"{key}.json"
    seq_path = qdir / f"{key}.csv"
    tracks_path = tdir / f"{key}.csv.gz"
    decisions_path = ddir / f"{key}.csv.gz"
    cp = cdir / f"{key}.json"
    required = [summary_path, seq_path, tracks_path]
    if collect_primary_decisions:
        required.append(decisions_path)
    if stage_ok(cp, signature, required, resume):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        seq = pd.read_csv(seq_path)
        tracks = pd.read_csv(tracks_path)
        return summary, seq, tracks

    print(f"Replay {out_dir.name}: {key}", flush=True)
    summary, tracks, decisions = replay_budget_policy(
        policy=policy,
        observations=observations,
        ground_truth=gt,
        cfg=cfg,
        codec=codec,
        rate_bps=rate,
        model=model,
        feature_columns=features,
        collect_tracks=True,
        collect_decisions=True,
        policy_options={"positive_only": True} if policy == "temporal_tu" else None,
    )
    metrics = eval_tracks(tracks, gt, ecfg)
    summary = {**summary, **metrics, "policy": policy, "rate_bps_target": rate}
    seq = sequence_metrics(
        policy, rate, tracks, decisions, gt, observations, ecfg,
        float(cfg["dataset"]["frame_dt"]), int(codec.payload_bits),
    )
    atomic_json(summary_path, summary)
    write_csv(seq, seq_path)
    write_csv(tracks, tracks_path)
    if collect_primary_decisions:
        write_csv(decisions, decisions_path)
    save_stage(cp, signature, required)
    return summary, seq, tracks


def collapse_curve(table: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray]:
    d = table[["bitrate_bps", metric]].dropna().copy()
    if d.empty:
        return np.array([]), np.array([])
    d = d.groupby("bitrate_bps", as_index=False)[metric].max().sort_values("bitrate_bps")
    x = d.bitrate_bps.to_numpy(float)
    y = np.maximum.accumulate(d[metric].to_numpy(float))
    return x, y


def achieved_frontier_auc_pairs(
    seq_table: pd.DataFrame, method: str, baseline: str, metric: str
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    aa = seq_table[seq_table.policy == method]
    bb = seq_table[seq_table.policy == baseline]
    sequences = sorted(set(aa.sequence_id.astype(str)) | set(bb.sequence_id.astype(str)))
    av, bv, support = [], [], []
    for seq in sequences:
        xa, ya = collapse_curve(aa[aa.sequence_id.astype(str) == seq], metric)
        xb, yb = collapse_curve(bb[bb.sequence_id.astype(str) == seq], metric)
        if len(xa) == 0 or len(xb) == 0:
            support.append({"sequence_id": seq, "method": method, "baseline": baseline,
                            "metric": metric, "included": False, "exclusion_reason": "missing_finite_curve"})
            continue
        lo, hi = max(float(xa.min()), float(xb.min())), min(float(xa.max()), float(xb.max()))
        if hi <= lo + 1e-12:
            support.append({"sequence_id": seq, "method": method, "baseline": baseline,
                            "metric": metric, "included": False, "exclusion_reason": "no_positive_common_bitrate_span",
                            "support_min_bps": lo, "support_max_bps": hi, "n_grid_points": 0})
            continue
        grid = np.unique(np.concatenate([
            np.array([lo, hi]), xa[(xa >= lo) & (xa <= hi)], xb[(xb >= lo) & (xb <= hi)]
        ]))
        if len(grid) < 2:
            continue
        ia, ib = np.interp(grid, xa, ya), np.interp(grid, xb, yb)
        span = hi - lo
        auc_a = float(np.trapezoid(ia, grid) / span)
        auc_b = float(np.trapezoid(ib, grid) / span)
        av.append(auc_a); bv.append(auc_b)
        support.append({
            "sequence_id": seq, "method": method, "baseline": baseline, "metric": metric,
            "included": True, "exclusion_reason": "",
            "support_min_bps": lo, "support_max_bps": hi, "n_grid_points": len(grid),
            "method_auc": auc_a, "baseline_auc": auc_b, "difference": auc_a - auc_b,
        })
    return np.asarray(av), np.asarray(bv), support


def primary_bootstrap(seq_table: pd.DataFrame, method: str, baselines: list[str], rate: float, cfg: dict) -> pd.DataFrame:
    rows = []
    at = seq_table[seq_table.rate_bps_target.notna() & np.isclose(seq_table.rate_bps_target.astype(float), rate)]
    for baseline in baselines:
        a = at[at.policy == method]
        b = at[at.policy == baseline]
        merged = a.merge(b, on="sequence_id", suffixes=("_m", "_b"))
        for metric in ("AMOTA", "MOTA"):
            if merged.empty:
                continue
            x, y = merged[f"{metric}_m"].to_numpy(float), merged[f"{metric}_b"].to_numpy(float)
            mask = np.isfinite(x) & np.isfinite(y)
            if not mask.any():
                continue
            boot = paired_bootstrap(
                x[mask], y[mask], int(cfg["statistics"]["bootstrap_samples"]),
                float(cfg["statistics"]["confidence_level"]), int(cfg["seed"]),
            )
            rows.append({
                "method": method, "baseline": baseline, "metric": metric,
                "rate_bps_target": float(rate), "n_sequences": int(mask.sum()), **boot,
            })
    return pd.DataFrame(rows)


def frontier_bootstrap(seq_table: pd.DataFrame, method: str, baselines: list[str], cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, support_rows = [], []
    for baseline in baselines:
        for metric in ("AMOTA", "MOTA"):
            a, b, support = achieved_frontier_auc_pairs(seq_table, method, baseline, metric)
            support_rows.extend(support)
            if len(a) == 0:
                continue
            boot = paired_bootstrap(
                a, b, int(cfg["statistics"]["bootstrap_samples"]),
                float(cfg["statistics"]["confidence_level"]), int(cfg["seed"]),
            )
            rows.append({
                "method": method, "baseline": baseline,
                "metric": f"normalized_achieved_frontier_{metric}",
                "n_sequences": int(len(a)), "n_sequences_total": len(support),
                "n_sequences_excluded": len(support) - len(a), **boot,
            })
    return pd.DataFrame(rows), pd.DataFrame(support_rows)


def deterministic_folds(sequences: list[str], folds: int, seed: int) -> pd.DataFrame:
    def key(seq: str) -> str:
        return hashlib.sha256(f"{seed}|{seq}".encode()).hexdigest()
    ordered = sorted(map(str, sequences), key=key)
    return pd.DataFrame([
        {"sequence_id": seq, "fold": int(i % folds)} for i, seq in enumerate(ordered)
    ])


def label_summary(labels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, g in labels.groupby("split", sort=True):
        y = g.temporal_utility.to_numpy(float)
        rows.append({
            "split": split,
            "n_candidates": len(g),
            "n_sequences": g.sequence_id.astype(str).nunique(),
            "mean_utility": float(np.mean(y)),
            "std_utility": float(np.std(y)),
            "beneficial_fraction": float((y > 0).mean()),
            "harmful_fraction": float((y < 0).mean()),
            "zero_fraction": float(np.isclose(y, 0).mean()),
        })
    return pd.DataFrame(rows)


def gates_from_tables(
    cfg: dict,
    model_report: pd.DataFrame,
    val_primary: pd.DataFrame,
    val_frontier: pd.DataFrame,
    oof_validity: dict,
    oof_primary: pd.DataFrame,
    oof_frontier: pd.DataFrame,
    external_primary: pd.DataFrame | None,
    external_frontier: pd.DataFrame | None,
    external_status: str | None,
) -> tuple[pd.DataFrame, dict]:
    comps = list(cfg["temporal_lock"]["primary_competitors"])
    min_s = float(cfg["temporal_lock"]["minimum_spearman"])
    min_a = float(cfg["temporal_lock"]["minimum_auroc"])
    selected = model_report[model_report.selected == True]
    val_model = False if selected.empty else bool(
        np.isfinite([selected.iloc[0].spearman, selected.iloc[0].auroc_beneficial]).all()
        and float(selected.iloc[0].spearman) >= min_s and float(selected.iloc[0].auroc_beneficial) >= min_a
    )

    def all_ci_positive(table: pd.DataFrame, metric: str) -> bool:
        if table is None or table.empty:
            return False
        t = table[(table.metric == metric) & table.baseline.isin(comps)]
        return bool(len(t) == len(comps) and set(t.baseline) == set(comps)
                    and (t.method == "temporal_tu").all()
                    and np.isfinite(t[["mean_difference", "ci_low", "ci_high"]].to_numpy(float)).all()
                    and (t.ci_low > 0.0).all() and (t.ci_high >= t.ci_low).all()
                    and (t.n_sequences > 0).all()
                    and (metric != "AMOTA" or (t.rate_bps_target == 140.0).all()))

    rows = [
        {"gate": "T0", "name": "protocol_integrity", "pass": True},
        {"gate": "T1", "name": "temporal_labels_H5_gamma09", "pass": True},
        {"gate": "T2", "name": "validation_predictor_validity", "pass": val_model},
        {"gate": "T3", "name": "validation_primary_AMOTA_CI", "pass": all_ci_positive(val_primary, "AMOTA")},
        {"gate": "T4", "name": "validation_frontier_AMOTA_CI", "pass": all_ci_positive(val_frontier, "normalized_achieved_frontier_AMOTA")},
        {"gate": "T5", "name": "OOF_predictor_validity", "pass": bool(
            oof_validity.get("spearman") is not None and oof_validity.get("auroc_beneficial") is not None
            and np.isfinite([oof_validity['spearman'], oof_validity['auroc_beneficial']]).all()
            and oof_validity["spearman"] >= min_s and oof_validity["auroc_beneficial"] >= min_a
        )},
        {"gate": "T6", "name": "OOF_primary_AMOTA_CI", "pass": all_ci_positive(oof_primary, "AMOTA")},
        {"gate": "T7", "name": "OOF_frontier_AMOTA_CI", "pass": all_ci_positive(oof_frontier, "normalized_achieved_frontier_AMOTA")},
    ]
    fresh_confirm = external_status == "fresh" and external_primary is not None and external_frontier is not None
    ext_pass = fresh_confirm and all_ci_positive(external_primary, "AMOTA") and all_ci_positive(external_frontier, "normalized_achieved_frontier_AMOTA")
    rows.append({"gate": "T8", "name": "fresh_external_confirmation", "pass": bool(ext_pass), "applicable": bool(fresh_confirm)})
    table = pd.DataFrame(rows)
    fixed_pass = bool(table[table.gate.isin(['T2', 'T3', 'T4'])]['pass'].all())
    oof_pass = bool(table[table.gate.isin(['T5', 'T6', 'T7'])]['pass'].all())
    method_locked = bool(table[table.gate.isin([f'T{i}' for i in range(8)])]['pass'].all())
    if method_locked and ext_pass:
        status = "PAPER_LOCKED_CONFIRMATORY"
    elif method_locked:
        status = "SUBMISSION_READY_CROSSFIT_SUPPORTED_NO_FRESH_CONFIRMATION"
    elif (bool(table.loc[table.gate == "T5", "pass"].iloc[0])
          and not all_ci_positive(oof_primary, "AMOTA")
          and all_ci_positive(oof_frontier, "normalized_achieved_frontier_AMOTA")):
        status = "FRONTIER_ONLY_EVIDENCE_NOT_LOCKED_PROTOCOL"
    else:
        status = "METHOD_NOT_LOCKED"
    payload = {
        "status": status,
        "method_locked": method_locked,
        "submission_ready": method_locked,
        "fixed_validation_pass": fixed_pass,
        "pdf_OOF_gates_pass": oof_pass,
        "fixed_validation_and_oof_pass": fixed_pass and oof_pass,
        "fresh_external_confirmation_pass": bool(ext_pass),
        "external_status": external_status,
        "version": "1.5.2-r3", "development_status": "previously_seen",
        "interpretation": (
            "v1.5.2-r3 is a new development experiment on previously seen sequences. "
            "The r3 development target requires ALL fixed-validation and OOF gates T2-T7, stricter than the PDF's three OOF gates. "
            "Only a dataset marked fresh can upgrade the evidence to independent confirmatory status."
        ),
    }
    return table, payload


def validate_locked_protocol(cfg: dict) -> None:
    lock, target = cfg["temporal_lock"], cfg["temporal_utility"]
    if (lock["primary_rate_bps"] != 140 or lock["minimum_spearman"] != .20
            or lock["minimum_auroc"] != .62 or lock["crossfit_folds"] != 5):
        raise ValueError("Primary rate, predictor thresholds and five folds must remain locked.")
    competitors = lock["primary_competitors"]
    if len(competitors) != 4 or set(competitors) != {"uncertainty", "innovation", "kld", "ecd"}:
        raise ValueError("Exactly the four mandatory baselines are required.")
    if cfg["statistics"] != {"bootstrap_samples": 2000, "confidence_level": .95}:
        raise ValueError("Keep 2000 paired bootstrap samples and 95% confidence.")
    for key, expected in {"horizon_frames": 5, "gamma": .9, "packet_bits": 208,
                          "lambda_fn": 1., "lambda_fp": 1., "lambda_localization": 1.,
                          "lambda_id": 0., "label_rollin": "receiver_only",
                          "future_uav_updates": "disabled"}.items():
        if target.get(key) != expected:
            raise ValueError(f"Locked temporal target violation: {key}")
    if set(lock["report_operating_points_bps"]) != {100, 300, 900}:
        raise ValueError("Keep reporting rates 100/300/900.")
    if not {100, 140, 300, 900}.issubset(lock["semantic_rate_sweep_bps"]):
        raise ValueError("Rate sweep is missing required operating points.")


def main() -> None:
    p = argparse.ArgumentParser(description="v1.5.2-r3 frozen submission predictor and locked-protocol evaluation pipeline")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--ground-truth", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", choices=[f"T{i}" for i in range(8)], default="T7")
    p.add_argument("--external-observations", type=Path)
    p.add_argument("--external-ground-truth", type=Path)
    p.add_argument("--external-status", choices=["fresh", "previously_seen"])
    p.add_argument("--temporal-labels", type=Path, help="Optional v1.5.2-r3 labels with matching .provenance.json; older labels must be regenerated.")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    validate_locked_protocol(cfg)
    if (args.external_observations is None) ^ (args.external_ground_truth is None):
        raise ValueError("Provide both external input tables, or neither.")
    if (args.external_observations is not None) != (args.external_status is not None):
        raise ValueError("External inputs and external status must be provided together.")
    obs = read_table(args.observations, string_columns=("split","sequence_id","timestamp","source_object_id"))
    gt = read_table(args.ground_truth, string_columns=("split","sequence_id","timestamp","object_id"))
    validate_tables(obs, gt)
    causal_audit = audit_causal_velocities(obs, float(cfg['dataset']['frame_dt']))
    assert_no_policy_leakage(TEMPORAL_FEATURE_COLUMNS)
    assert_no_policy_leakage(SUBMISSION_FEATURE_COLUMNS)
    codec = ObjectSemanticCodec(CodecConfig(**cfg["codec"]))
    if codec.payload_bits != 208:
        raise ValueError("v1.5 is locked to the 208-bit semantic object packet.")
    if str(cfg.get("tracker", {}).get("external_update_mode")) != "batch_hungarian":
        raise ValueError("v1.5 requires tracker.external_update_mode=batch_hungarian.")
    horizon = int(cfg["temporal_utility"]["horizon_frames"])
    gamma = float(cfg["temporal_utility"]["gamma"])
    if horizon != 5 or not math.isclose(gamma, 0.9):
        raise ValueError("Submission-lock v1.5 fixes H=5 and gamma=0.9; do not tune them in this run.")
    weights = TaskUtilityWeights(
        fn=float(cfg["temporal_utility"]["lambda_fn"]),
        fp=float(cfg["temporal_utility"]["lambda_fp"]),
        ids=float(cfg["temporal_utility"]["lambda_id"]),
        localization=float(cfg["temporal_utility"]["lambda_localization"]),
    )
    rates = [float(x) for x in cfg["temporal_lock"]["semantic_rate_sweep_bps"]]
    primary = float(cfg["temporal_lock"]["primary_rate_bps"])
    report_rates = [float(x) for x in cfg["temporal_lock"]["report_operating_points_bps"]]
    competitors = [str(x) for x in cfg["temporal_lock"]["primary_competitors"]]
    ecfg = tracking_cfg(cfg)
    out = args.output
    if args.temporal_labels is not None and args.temporal_labels.resolve().is_relative_to(out.resolve()):
        raise ValueError("Reusable labels must be outside the output directory; normal resume needs no --temporal-labels.")
    out.mkdir(parents=True, exist_ok=True)
    sig = run_signature(args.config, args.observations, args.ground_truth, args.temporal_labels)
    protect_output(out, sig)
    atomic_json(out / "T0_run_signature.json", sig)
    global_sig = sig["run_signature"]

    # T0: protocol audit.
    roles = sorted(set(obs.split.astype(str)) | set(gt.split.astype(str)))
    if set(roles) - {"train", "val"}:
        raise ValueError(f"Development input may contain only train/val roles, found {roles}.")
    seq_rows = []
    for seq in sorted(set(obs.sequence_id.astype(str)) | set(gt.sequence_id.astype(str))):
        so, sg = obs[obs.sequence_id.astype(str) == seq], gt[gt.sequence_id.astype(str) == seq]
        sr = sorted(set(so.split.astype(str)) | set(sg.split.astype(str)))
        if len(sr) != 1:
            raise ValueError(f"Sequence {seq} has inconsistent roles: {sr}")
        seq_rows.append({"sequence_id": seq, "role": sr[0], "observation_rows": len(so), "ground_truth_rows": len(sg)})
    seq_manifest = pd.DataFrame(seq_rows)
    expected = {"train": int(cfg["submission_lock"].get("expected_train_sequences", 15)),
                "val": int(cfg["submission_lock"].get("expected_val_sequences", 10))}
    if seq_manifest.role.value_counts().to_dict() != expected:
        raise ValueError("Development sequences do not match the registered train/val counts.")
    write_csv(seq_manifest, out / "T0_sequence_manifest.csv")
    atomic_json(out / "T0_input_audit.json", {
        "pass": True, "packet_bits": 208, "horizon_frames": horizon, "gamma": gamma,
        "roles": seq_manifest.role.value_counts().to_dict(), "n_sequences": len(seq_manifest),
        "label_feature_count": len(TEMPORAL_FEATURE_COLUMNS),
        "submission_feature_count": len(SUBMISSION_FEATURE_COLUMNS),
        "removed_absolute_geometry": REMOVED_ABSOLUTE_GEOMETRY,
        "ground_truth_in_online_features": False,
        "run_signature": global_sig,
        "causal_velocity_audit": causal_audit,
    })
    if args.stop_after == "T0": return

    # T1: temporal labels. Reuse is allowed only after an exact target/protocol audit.
    t1 = out / "T1_temporal_labels"
    seq_dir, cp_dir = t1 / "sequences", t1 / "checkpoints"
    seq_dir.mkdir(parents=True, exist_ok=True); cp_dir.mkdir(parents=True, exist_ok=True)
    label_cfg = TemporalLabelConfig(horizon_frames=horizon, gamma=gamma)
    labels_path = t1 / "T1_temporal_labels.csv.gz"
    reuse_audit = {"reused": False}
    if args.temporal_labels is not None:
        audit_label_provenance(args.temporal_labels, label_context(sig, cfg))
        supplied = pd.read_csv(args.temporal_labels)
        required_cols = {"split","sequence_id","frame_id","temporal_utility","horizon_frames","gamma","packet_bits", *TEMPORAL_FEATURE_COLUMNS}
        missing = sorted(required_cols - set(supplied.columns))
        if missing:
            raise ValueError(f"Reusable temporal-label table is missing columns: {missing}")
        if not (supplied.horizon_frames.astype(int) == 5).all():
            raise ValueError("Reusable labels are not locked to H=5.")
        if not np.allclose(supplied.gamma.astype(float), 0.9):
            raise ValueError("Reusable labels are not locked to gamma=0.9.")
        if not (supplied.packet_bits.astype(int) == 208).all():
            raise ValueError("Reusable labels are not locked to 208-bit packets.")
        expected_sequences = set(seq_manifest.sequence_id.astype(str))
        supplied_sequences = set(supplied.sequence_id.astype(str))
        if supplied_sequences != expected_sequences:
            raise ValueError(f"Reusable label sequence set differs from T0 manifest: expected={len(expected_sequences)}, got={len(supplied_sequences)}")
        role_map = seq_manifest.set_index("sequence_id").role.astype(str).to_dict()
        bad_role = supplied.assign(expected=supplied.sequence_id.astype(str).map(role_map))
        bad_role = bad_role[bad_role.split.astype(str) != bad_role.expected.astype(str)]
        if not bad_role.empty:
            raise ValueError("Reusable temporal labels have split roles inconsistent with T0 manifest.")
        # Structural join audit against the current agent-2 candidate stream.
        helper = obs[obs.agent_id.astype(int) == 2][["sequence_id","frame_id","source_object_id"]].copy()
        helper["sequence_id"] = helper.sequence_id.astype(str)
        helper["source_object_id"] = helper.source_object_id.astype(str)
        helper["frame_candidate_index"] = helper.groupby(["sequence_id","frame_id"], sort=False).cumcount()
        supplied_key = supplied[["sequence_id","frame_id","frame_candidate_index","source_object_id"]].copy()
        supplied_key["sequence_id"] = supplied_key.sequence_id.astype(str)
        supplied_key["source_object_id"] = supplied_key.source_object_id.astype(str)
        left = helper[["sequence_id","frame_id","frame_candidate_index","source_object_id"]].sort_values(["sequence_id","frame_id","frame_candidate_index"]).reset_index(drop=True)
        right = supplied_key[["sequence_id","frame_id","frame_candidate_index","source_object_id"]].sort_values(["sequence_id","frame_id","frame_candidate_index"]).reset_index(drop=True)
        if len(left) != len(right) or not left.equals(right):
            raise ValueError("Reusable temporal labels do not match the current agent-2 candidate keys/order.")
        labels = supplied.copy()
        write_csv(labels, labels_path)
        reuse_audit = {
            "reused": True,
            "source": str(args.temporal_labels),
            "source_sha256": sha256_file(args.temporal_labels),
            "n_labels": int(len(labels)),
        }
    else:
        label_paths = []
        for seq in seq_manifest.sequence_id.astype(str):
            safe = seq.replace("/", "_")
            lp = seq_dir / f"{safe}.csv.gz"
            cp = cp_dir / f"{safe}.json"
            seq_sig = hashlib.sha256(f"{global_sig}|{seq}|H{horizon}|g{gamma}".encode()).hexdigest()
            if not stage_ok(cp, seq_sig, [lp], args.resume):
                print(f"T1 sequence {seq}", flush=True)
                table = build_temporal_labels_for_sequence(obs, gt, cfg, codec, weights, seq, label_cfg)
                write_csv(table, lp)
                save_stage(cp, seq_sig, [lp], {"sequence_id": seq, "n_candidates": len(table)})
            label_paths.append(lp)
        labels = pd.concat([pd.read_csv(p) for p in label_paths], ignore_index=True)
        write_csv(labels, labels_path)
    keys = ["sequence_id", "frame_id", "frame_candidate_index"]
    if labels.duplicated(keys).any() or not np.isfinite(labels.temporal_utility.to_numpy(float)).all():
        raise ValueError("Temporal labels contain duplicate candidates or nonfinite targets.")
    atomic_json(Path(str(labels_path) + ".provenance.json"), {
        "context": label_context(sig, cfg), "labels_sha256": sha256_file(labels_path),
    })
    write_csv(label_summary(labels), t1 / "T1_label_summary_by_split.csv")
    quant = labels.groupby("split")["temporal_utility"].quantile([0,0.05,0.25,0.5,0.75,0.95,1]).unstack().reset_index()
    quant.columns = ["split","q00","q05","q25","q50","q75","q95","q100"]
    write_csv(quant, t1 / "T1_label_quantiles.csv")
    feature_audit = pd.DataFrame([{
        "feature": name,
        "available_online": True,
        "used_by_v1_5_2_r3": name in SUBMISSION_FEATURE_COLUMNS,
        "reason_if_removed": "absolute_scene_coordinate" if name in REMOVED_ABSOLUTE_GEOMETRY else "",
        "uses_ground_truth": False,
    } for name in TEMPORAL_FEATURE_COLUMNS])
    write_csv(feature_audit, t1 / "T1_feature_audit.csv")
    atomic_json(t1 / "T1_complete.json", {"complete": True, "signature": global_sig, "n_labels": len(labels), **reuse_audit})
    if args.stop_after == "T1": return

    # T2: r3 recipe; mixture fitted only on inner train folds, never validation/AMOTA.
    t2 = out / "T2_submission_predictor"
    t2.mkdir(exist_ok=True)
    t2cp = t2 / "T2_checkpoint.json"
    model_path = t2 / "submission_temporal_model.joblib"
    required = [model_path, t2 / "T2_validation_metrics.csv", t2 / "T2_validation_predictions.csv.gz"]
    required.append(t2 / "T2_branch_metrics.csv")
    required.append(t2 / "T2_shrinkage_audit.json")
    t2sig = hashlib.sha256(f"{global_sig}|submission_predictor_v1_5_2_r3".encode()).hexdigest()
    if not stage_ok(t2cp, t2sig, required, args.resume):
        train_labels = labels[labels.split.astype(str) == "train"].copy()
        val_labels = labels[labels.split.astype(str) == "val"].copy()
        if train_labels.empty or val_labels.empty:
            raise ValueError("T2 requires the locked train/val development split.")
        model = fit_submission_predictor(train_labels, cfg)
        components = model.predict_components(val_labels[SUBMISSION_FEATURE_COLUMNS])
        pred, prob = components.prediction.to_numpy(), components.beneficial_probability.to_numpy()
        metrics = evaluate_submission_predictions(val_labels.temporal_utility.to_numpy(float), pred, prob)
        model_report = pd.DataFrame([{
            "family": "temporal_sequence_risk_ensemble_v1_5_2_r3",
            **metrics,
            "selected": True,
            "feature_policy": "relative_and_receiver_state_no_absolute_xyz",
            "sequence_weighting": "equal_total_weight_per_sequence",
            "score_definition": "simplex_weighted_robust_arithmetic_direct_prior_utility",
        }])
        pred_table = val_labels[["sequence_id","frame_id","candidate_index","frame_candidate_index","temporal_utility"]].copy()
        for column in components:
            pred_table[column] = components[column].to_numpy()
        write_csv(model_report, t2 / "T2_validation_metrics.csv")
        write_csv(pred_table, t2 / "T2_validation_predictions.csv.gz")
        write_csv(branch_metrics(pred_table), t2 / "T2_branch_metrics.csv")
        atomic_json(t2 / "T2_shrinkage_audit.json", model.shrinkage_audit())
        write_csv(calibration_table(val_labels.temporal_utility.to_numpy(float), pred, prob, bins=int(cfg["submission_predictor"]["calibration_bins"])), t2 / "T2_validation_calibration.csv")
        write_csv(per_sequence_validity(pred_table), t2 / "T2_validation_sequence_validity.csv")
        write_csv(feature_importance_table(model), t2 / "T2_feature_importance.csv")
        atomic_model({
            "model": model,
            "family": "temporal_sequence_risk_ensemble_v1_5_2_r3",
            "features": SUBMISSION_FEATURE_COLUMNS,
            "horizon_frames": horizon,
            "gamma": gamma,
            "frozen_submission_patch": True,
            "no_amota_model_selection": True,
        }, model_path)
        save_stage(t2cp, t2sig, required, {"family": "temporal_sequence_risk_ensemble_v1_5_2_r3"})
    bundle = joblib.load(model_path)
    model = bundle["model"]
    family = str(bundle["family"])
    features = list(bundle["features"])
    model_report = pd.read_csv(t2 / "T2_validation_metrics.csv")
    print(model_report.to_string(index=False), flush=True)
    if args.stop_after == "T2": return

    # T3: deployable temporal scheduler on fixed development validation sequences.
    val_obs, val_gt = obs[obs.split.astype(str) == "val"].copy(), gt[gt.split.astype(str) == "val"].copy()
    t3 = out / "T3_validation_replay"
    summaries, seq_tables = [], []
    for policy, rate in [("receiver_only", None), ("all_object", None)]:
        s, q, _ = run_policy_checkpoint(policy, rate, val_obs, val_gt, cfg, codec, ecfg, t3, global_sig, args.resume)
        summaries.append(s); seq_tables.append(q)
    for rate in rates:
        for policy in ["temporal_tu", *competitors]:
            use_model = model if policy == "temporal_tu" else None
            use_features = features if policy == "temporal_tu" else None
            s, q, _ = run_policy_checkpoint(
                policy, rate, val_obs, val_gt, cfg, codec, ecfg, t3, global_sig, args.resume,
                model=use_model, features=use_features,
                collect_primary_decisions=bool(math.isclose(rate, primary) and policy == "temporal_tu"),
            )
            summaries.append(s); seq_tables.append(q)
    t3_summary = pd.DataFrame(summaries)
    t3_seq = pd.concat(seq_tables, ignore_index=True)
    write_csv(t3_summary, t3 / "T3_summary_all_rates.csv")
    write_csv(t3_seq, t3 / "T3_sequence_metrics_all_rates.csv")
    if args.stop_after == "T3": return

    # T4: validation paper tables + D4 oracle upper bound at locked reporting rates.
    t4 = out / "T4_validation_analysis"; t4.mkdir(exist_ok=True)
    val_primary = primary_bootstrap(t3_seq, "temporal_tu", competitors, primary, cfg)
    val_frontier, val_support = frontier_bootstrap(t3_seq, "temporal_tu", competitors, cfg)
    write_csv(val_primary, t4 / "T4_primary_paired_CI.csv")
    write_csv(val_frontier, t4 / "T4_frontier_paired_CI.csv")
    write_csv(val_support, t4 / "T4_frontier_support_by_sequence.csv")
    selected = t3_summary[
        ((t3_summary.policy == "temporal_tu") & t3_summary.rate_bps_target.notna() & t3_summary.rate_bps_target.astype(float).isin(report_rates))
        | t3_summary.policy.isin(["receiver_only","all_object"])
    ].copy()
    write_csv(selected, t4 / "T4_selected_operating_points.csv")
    oracle_rows, oracle_seq_rows = [], []
    odir = t4 / "oracle_checkpoints"; odir.mkdir(exist_ok=True)
    for rate in sorted(set(report_rates + [primary])):
        key = str(rate).replace(".", "p")
        sp, qp, cp = odir / f"oracle_{key}.json", odir / f"oracle_seq_{key}.csv", odir / f"oracle_cp_{key}.json"
        osig = hashlib.sha256(f"{global_sig}|oracle|{rate}".encode()).hexdigest()
        if stage_ok(cp, osig, [sp, qp], args.resume):
            s = json.loads(sp.read_text()); q = pd.read_csv(qp)
        else:
            s, tr, de = replay_temporal_oracle(val_obs, val_gt, cfg, codec, rate, weights, horizon, gamma, True)
            s = {**s, **eval_tracks(tr, val_gt, ecfg)}
            q = sequence_metrics("d4_temporal_oracle", rate, tr, de, val_gt, val_obs, ecfg, float(cfg["dataset"]["frame_dt"]), 208)
            atomic_json(sp, s); write_csv(q, qp); save_stage(cp, osig, [sp, qp])
        oracle_rows.append(s); oracle_seq_rows.append(q)
    oracle_summary = pd.DataFrame(oracle_rows); oracle_seq = pd.concat(oracle_seq_rows, ignore_index=True)
    write_csv(oracle_summary, t4 / "T4_D4_oracle_summary.csv")
    write_csv(oracle_seq, t4 / "T4_D4_oracle_sequence_metrics.csv")
    learned_primary = t3_summary[(t3_summary.policy == "temporal_tu") & np.isclose(t3_summary.rate_bps_target.astype(float), primary)].iloc[0]
    oracle_primary = oracle_summary[np.isclose(oracle_summary.rate_bps_target.astype(float), primary)].iloc[0]
    receiver = t3_summary[t3_summary.policy == "receiver_only"].iloc[0]
    denom = float(oracle_primary.AMOTA - receiver.AMOTA)
    recovery = np.nan if abs(denom) < 1e-12 else float((learned_primary.AMOTA - receiver.AMOTA) / denom)
    write_csv(pd.DataFrame([{
        "primary_rate_bps": primary, "receiver_AMOTA": receiver.AMOTA,
        "learned_AMOTA": learned_primary.AMOTA, "oracle_AMOTA": oracle_primary.AMOTA,
        "oracle_headroom_recovery_fraction": recovery,
    }]), t4 / "T4_oracle_headroom_recovery.csv")
    if args.stop_after == "T4": return

    # T5: frozen 5-fold sequence cross-fitting. Architecture and features are fixed before OOF replay.
    t5 = out / "T5_crossfit"; t5.mkdir(exist_ok=True)
    sequences = sorted(seq_manifest.sequence_id.astype(str).tolist())
    n_folds = int(cfg["temporal_lock"]["crossfit_folds"])
    folds = deterministic_folds(sequences, n_folds, int(cfg["seed"]))
    write_csv(folds, t5 / "T5_fold_manifest.csv")
    oof_pred_rows, learned_seq_rows, learned_track_by_rate = [], [], {r: [] for r in rates}
    fold_reports = []
    for fold in range(n_folds):
        fdir = t5 / f"fold_{fold}"; fdir.mkdir(exist_ok=True)
        fold_seq = set(folds[folds.fold == fold].sequence_id.astype(str))
        train_labels = labels[~labels.sequence_id.astype(str).isin(fold_seq)].copy()
        test_labels = labels[labels.sequence_id.astype(str).isin(fold_seq)].copy()
        fmodel_path = fdir / "submission_model.joblib"
        fcp = fdir / "fold_checkpoint.json"
        fsig = hashlib.sha256(f"{global_sig}|submission_v1_5_2_r3|fold|{fold}".encode()).hexdigest()
        model_cp = fdir / "model_checkpoint.json"
        audit_path = fdir / "shrinkage_audit.json"
        if stage_ok(model_cp, fsig, [fmodel_path, audit_path], args.resume):
            fmodel = joblib.load(fmodel_path)["model"]
        else:
            fmodel = fit_submission_predictor(train_labels, cfg, seed=int(cfg["seed"]) + fold)
            atomic_model({"model": fmodel, "family": family, "features": features}, fmodel_path)
            atomic_json(audit_path, fmodel.shrinkage_audit())
            save_stage(model_cp, fsig, [fmodel_path, audit_path], {"fold": fold})
        components = fmodel.predict_components(test_labels[features])
        pred, prob = components.prediction.to_numpy(), components.beneficial_probability.to_numpy()
        vr = evaluate_submission_predictions(test_labels.temporal_utility.to_numpy(float), pred, prob)
        fold_reports.append({
            "fold": fold, "family": family, **vr,
            "n_train_sequences": len(sequences)-len(fold_seq),
            "n_test_sequences": len(fold_seq),
        })
        tmp = test_labels[["sequence_id","frame_id","frame_candidate_index","temporal_utility"]].copy()
        for column in components:
            tmp[column] = components[column].to_numpy()
        tmp["fold"] = fold
        oof_pred_rows.append(tmp)
        fobs = obs[obs.sequence_id.astype(str).isin(fold_seq)].copy()
        fgt = gt[gt.sequence_id.astype(str).isin(fold_seq)].copy()
        for rate in rates:
            _s, q, tr = run_policy_checkpoint(
                "temporal_tu", rate, fobs, fgt, cfg, codec, ecfg, fdir / "replay", fsig,
                args.resume, model=fmodel, features=features,
            )
            learned_seq_rows.append(q); learned_track_by_rate[rate].append(tr)
        save_stage(fcp, fsig, [fmodel_path], {"fold": fold, "replay_rates_completed": rates})
    write_csv(pd.DataFrame(fold_reports), t5 / "T5_fold_model_reports.csv")
    oof_predictions = pd.concat(oof_pred_rows, ignore_index=True)
    write_csv(oof_predictions, t5 / "T5_OOF_label_predictions.csv.gz")
    write_csv(branch_metrics(oof_predictions), t5 / "T5_OOF_branch_metrics.csv")
    oof_validity = evaluate_submission_predictions(
        oof_predictions.temporal_utility.to_numpy(float),
        oof_predictions.prediction.to_numpy(float),
        oof_predictions.beneficial_probability.to_numpy(float),
    )
    atomic_json(t5 / "T5_OOF_predictor_validity.json", oof_validity)
    write_csv(per_sequence_validity(oof_predictions), t5 / "T5_OOF_sequence_predictor_validity.csv")
    write_csv(calibration_table(
        oof_predictions.temporal_utility.to_numpy(float),
        oof_predictions.prediction.to_numpy(float),
        oof_predictions.beneficial_probability.to_numpy(float),
        bins=int(cfg["submission_predictor"]["calibration_bins"]),
    ), t5 / "T5_OOF_calibration.csv")

    # Baselines use the same 208-bit packet, rate grid, receiver, and evaluator.
    baseline_seq_rows = []
    bdir = t5 / "baselines_all_sequences"
    for rate in rates:
        for policy in competitors:
            _s, q, _ = run_policy_checkpoint(policy, rate, obs, gt, cfg, codec, ecfg, bdir, global_sig, args.resume)
            baseline_seq_rows.append(q)
    learned_seq = pd.concat(learned_seq_rows, ignore_index=True)
    baseline_seq = pd.concat(baseline_seq_rows, ignore_index=True)
    oof_seq = pd.concat([learned_seq, baseline_seq], ignore_index=True)
    write_csv(oof_seq, t5 / "T5_OOF_sequence_metrics_all_rates.csv")
    oof_primary = primary_bootstrap(oof_seq, "temporal_tu", competitors, primary, cfg)
    oof_frontier, oof_support = frontier_bootstrap(oof_seq, "temporal_tu", competitors, cfg)
    write_csv(oof_primary, t5 / "T5_OOF_primary_paired_CI.csv")
    write_csv(oof_frontier, t5 / "T5_OOF_frontier_paired_CI.csv")
    write_csv(oof_support, t5 / "T5_OOF_frontier_support_by_sequence.csv")

    oof_tracking_rows = []
    for rate in rates:
        tr = pd.concat(learned_track_by_rate[rate], ignore_index=True) if learned_track_by_rate[rate] else empty_tracks()
        metrics = eval_tracks(tr, gt, ecfg)
        seq_at = learned_seq[np.isclose(learned_seq.rate_bps_target.astype(float), rate)]
        bits = int(seq_at.n_sent.sum()) * 208
        frames = int(seq_at.n_frames.sum())
        oof_tracking_rows.append({
            "policy": "temporal_tu", "rate_bps_target": rate,
            "bitrate_bps": bits / max(frames * float(cfg["dataset"]["frame_dt"]), 1e-12),
            "budget_utilization": (bits / max(frames * float(cfg["dataset"]["frame_dt"]), 1e-12)) / max(rate, 1e-12),
            **metrics,
        })
    write_csv(pd.DataFrame(oof_tracking_rows), t5 / "T5_OOF_tracking_metrics.csv")
    write_csv(pd.DataFrame([{
        "rate_bps_target": float(r),
        "bitrate_bps": float(pd.DataFrame(oof_tracking_rows).loc[lambda d: np.isclose(d.rate_bps_target, r), "bitrate_bps"].iloc[0]),
        "budget_utilization": float(pd.DataFrame(oof_tracking_rows).loc[lambda d: np.isclose(d.rate_bps_target, r), "budget_utilization"].iloc[0]),
    } for r in rates]), t5 / "T5_OOF_budget_utilization.csv")
    if args.stop_after == "T5": return

    # T6: channel stress of the locked validation model; scheduler is unchanged.
    t6 = out / "T6_channel_stress"; t6.mkdir(exist_ok=True)
    channel_rows, channel_seq_rows = [], []
    for delay in cfg["channel"]["delay_sweep_ms"]:
        for loss in cfg["channel"]["packet_loss_sweep"]:
            sobs = val_obs.copy(); sobs["delay_ms"] = float(delay); sobs["p_loss"] = float(loss)
            scenario = f"delay{int(delay)}_loss{str(loss).replace('.', 'p')}"
            ssig = hashlib.sha256(f"{global_sig}|channel|{delay}|{loss}".encode()).hexdigest()
            s, q, _ = run_policy_checkpoint(
                "temporal_tu", primary, sobs, val_gt, cfg, codec, ecfg, t6 / scenario, ssig,
                args.resume, model=model, features=features,
            )
            channel_rows.append({"delay_ms": delay, "p_loss": loss, **s})
            q["delay_ms"] = delay; q["p_loss"] = loss; channel_seq_rows.append(q)
    write_csv(pd.DataFrame(channel_rows), t6 / "T6_channel_robustness.csv")
    write_csv(pd.concat(channel_seq_rows, ignore_index=True), t6 / "T6_channel_sequence_metrics.csv")
    if args.stop_after == "T6": return

    # T7: train final development model, optional external evaluation, gates, paper CSVs.
    t7 = out / "T7_paper_lock"; t7.mkdir(exist_ok=True)
    final_model = fit_submission_predictor(labels, cfg)
    atomic_json(t7 / "T7_final_shrinkage_audit.json", final_model.shrinkage_audit())
    atomic_model({
        "model": final_model, "family": family, "features": features,
        "horizon_frames": horizon, "gamma": gamma,
        "training_sequences": sequences,
        "evidence_note": "Final model trained after sequence-disjoint cross-fitted evaluation.",
    }, t7 / "T7_final_temporal_model.joblib")

    external_primary = external_frontier = None
    external_status = args.external_status
    if (args.external_observations is None) ^ (args.external_ground_truth is None):
        raise ValueError("Provide both external observations and ground truth, or neither.")
    if args.external_observations is not None:
        if external_status is None:
            raise ValueError("--external-status is required with external inputs.")
        eobs = read_table(args.external_observations, string_columns=("split","sequence_id","timestamp","source_object_id"))
        audit_causal_velocities(eobs, float(cfg['dataset']['frame_dt']))
        egt = read_table(args.external_ground_truth, string_columns=("split","sequence_id","timestamp","object_id"))
        validate_tables(eobs, egt)
        if external_status == "fresh":
            existing_ids = set(obs.sequence_id.astype(str)) | set(gt.sequence_id.astype(str))
            if existing_ids & (set(eobs.sequence_id.astype(str)) | set(egt.sequence_id.astype(str))):
                raise ValueError("Fresh external input overlaps development sequence IDs.")
        edir = t7 / "external_evaluation"; esumm, eseq = [], []
        esig = hashlib.sha256(f"{global_sig}|external|{external_status}|{sha256_file(args.external_observations)}|{sha256_file(args.external_ground_truth)}".encode()).hexdigest()
        for rate in rates:
            for policy in ["temporal_tu", *competitors]:
                s, q, _ = run_policy_checkpoint(
                    policy, rate, eobs, egt, cfg, codec, ecfg, edir, esig, args.resume,
                    model=final_model if policy == "temporal_tu" else None,
                    features=features if policy == "temporal_tu" else None,
                )
                esumm.append(s); eseq.append(q)
        eseq = pd.concat(eseq, ignore_index=True)
        write_csv(pd.DataFrame(esumm), edir / "T7_external_summary_all_rates.csv")
        write_csv(eseq, edir / "T7_external_sequence_metrics_all_rates.csv")
        external_primary = primary_bootstrap(eseq, "temporal_tu", competitors, primary, cfg)
        external_frontier, ext_support = frontier_bootstrap(eseq, "temporal_tu", competitors, cfg)
        write_csv(external_primary, edir / "T7_external_primary_paired_CI.csv")
        write_csv(external_frontier, edir / "T7_external_frontier_paired_CI.csv")
        write_csv(ext_support, edir / "T7_external_frontier_support.csv")

    gate_table, decision = gates_from_tables(
        cfg, model_report, val_primary, val_frontier, oof_validity,
        oof_primary, oof_frontier, external_primary, external_frontier, external_status,
    )
    write_csv(gate_table, t7 / "T7_gate_summary.csv")
    atomic_json(t7 / "T7_lock_decision.json", decision)

    paper = t7 / "paper_csv"; paper.mkdir(exist_ok=True)
    # Copy compact, traceable tables used directly by the manuscript.
    exports = {
        "Table_TemporalPredictor_Validation.csv": model_report,
        "Table_TemporalPredictor_OOF.csv": pd.DataFrame([oof_validity]),
        "Table_TemporalPredictor_OOF_bySequence.csv": pd.read_csv(t5 / "T5_OOF_sequence_predictor_validity.csv"),
        "Table_TemporalPredictor_OOF_Calibration.csv": pd.read_csv(t5 / "T5_OOF_calibration.csv"),
        "Table_Budget_Utilization.csv": pd.read_csv(t5 / "T5_OOF_budget_utilization.csv"),
        "Table_Validation_Primary_CI.csv": val_primary,
        "Table_Validation_Frontier_CI.csv": val_frontier,
        "Table_OOF_Primary_CI.csv": oof_primary,
        "Table_OOF_Frontier_CI.csv": oof_frontier,
        "Table_OOF_Tracking_Metrics.csv": pd.read_csv(t5 / "T5_OOF_tracking_metrics.csv"),
        "Table_Oracle_Headroom.csv": pd.read_csv(t4 / "T4_oracle_headroom_recovery.csv"),
        "Table_Channel_Robustness.csv": pd.read_csv(t6 / "T6_channel_robustness.csv"),
        "Table_Gates.csv": gate_table,
    }
    for name, table in exports.items():
        write_csv(table, paper / name)
    complete = {
        "complete": True, "run_signature": global_sig, "packet_bits": 208,
        "horizon_frames": horizon, "gamma": gamma, "selected_family": family,
        "submission_patch_version": "1.5.2-r3", "posthoc_tuning_allowed": False,
        **decision,
    }
    atomic_json(out / "TEMPORAL_LOCK_COMPLETE.json", complete)
    print(json.dumps(complete, indent=2))


if __name__ == "__main__":
    main()
