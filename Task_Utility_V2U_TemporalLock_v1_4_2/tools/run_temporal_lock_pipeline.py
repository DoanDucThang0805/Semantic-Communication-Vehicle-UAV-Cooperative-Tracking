#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

# Must run before numpy/scipy/sklearn are imported below: without this, each
# process (the main one, and every T5/T6 ProcessPoolExecutor worker) lets
# BLAS spawn one thread per visible core on its own, so REPLAY_WORKERS worker
# processes multiply into REPLAY_WORKERS x nproc OS threads fighting for the
# same cores -- oversubscription that makes the "parallel" run slower than
# serial, not faster. Pin every worker to single-threaded BLAS instead; the
# real parallelism comes from the process pool, not from each process's own
# linear-algebra calls (mostly small per-frame Kalman-filter math here, which
# gains little from multithreading anyway).
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.advanced_diagnostics import replay_temporal_oracle
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.schema import assert_no_policy_leakage, validate_tables
from rba_v2u.statistics import paired_bootstrap
from rba_v2u.table_io import read_table
from rba_v2u.task_experiment import replay_budget_policy
from rba_v2u.task_utility import TaskUtilityWeights
from rba_v2u.temporal_learning import (
    TEMPORAL_FEATURE_COLUMNS,
    TemporalLabelConfig,
    build_temporal_labels_for_sequence,
    calibration_table,
    evaluate_temporal_predictions,
    feature_importance_table,
    fit_and_select_temporal_model,
    fit_temporal_family,
)
from rba_v2u.tracking_evaluation import TrackingEvalConfig, evaluate_tracking

# v1.4.1 perf addition: independent (policy, rate) replay checkpoints in T5's
# baseline loop and T6's channel sweep are pure functions of their own
# arguments (each writes to a distinct keyed file set), so they are safe to
# fan out across worker processes. Kept conservative on this shared machine
# -- leaves headroom for other users' jobs -- and overridable via env var
# for a one-off run without editing the file.
REPLAY_WORKERS = int(os.environ.get("TEMPORAL_LOCK_REPLAY_WORKERS", "3"))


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


def stage_ok(path: Path, signature: str, required: list[Path], resume: bool) -> bool:
    if not resume or not path.exists() or not all(p.exists() for p in required):
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    hashes = data.get("output_sha256", {})
    return (bool(data.get("complete")) and data.get("signature") == signature
            and all(hashes.get(str(p)) == sha256_file(p) for p in required))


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


def run_signature(config: Path, observations: Path, ground_truth: Path) -> dict:
    parts = {
        "config_sha256": sha256_file(config),
        "observations_sha256": sha256_file(observations),
        "ground_truth_sha256": sha256_file(ground_truth),
        "code_sha256": code_signature(),
    }
    parts["run_signature"] = hashlib.sha256(
        json.dumps(parts, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return parts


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
        # An evaluator error must stop the run, not silently remove a sequence
        # from the paired evidence by substituting NaN.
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
    fixed_decisions: pd.DataFrame | None = None,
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
        policy_options={"positive_only": True, "fixed_decisions": fixed_decisions}
        if policy == "temporal_tu" else None,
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
    sequences = sorted(set(aa.sequence_id.astype(str)) & set(bb.sequence_id.astype(str)))
    av, bv, support = [], [], []
    for seq in sequences:
        xa, ya = collapse_curve(aa[aa.sequence_id.astype(str) == seq], metric)
        xb, yb = collapse_curve(bb[bb.sequence_id.astype(str) == seq], metric)
        if len(xa) == 0 or len(xb) == 0:
            continue
        lo, hi = max(float(xa.min()), float(xb.min())), min(float(xa.max()), float(xb.max()))
        if hi <= lo + 1e-12:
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
                "n_sequences": int(len(a)), **boot,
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
        float(selected.iloc[0].spearman) >= min_s and float(selected.iloc[0].auroc_beneficial) >= min_a
    )

    def all_ci_positive(table: pd.DataFrame, metric: str) -> bool:
        if table is None or table.empty:
            return False
        t = table[(table.metric == metric) & table.baseline.isin(comps)]
        expected_n = int(cfg["temporal_lock"].get(
            "expected_sequences" if table is oof_primary or table is oof_frontier
            else "expected_val_sequences", 25 if table is oof_primary or table is oof_frontier else 10
        ))
        if table is external_primary or table is external_frontier:
            expected_n = None
        return bool(
            len(t) == len(comps) and set(t.baseline) == set(comps)
            and (t.method == "temporal_tu").all()
            and np.isfinite(t[["ci_low", "ci_high", "mean_difference"]].to_numpy(float)).all()
            and (t.ci_low > 0.0).all() and (t.ci_high >= t.ci_low).all()
            and (t.n_sequences > 0).all()
            and (expected_n is None or (t.n_sequences == expected_n).all())
            and (metric != "AMOTA" or (t.rate_bps_target == 140.0).all())
        )

    rows = [
        {"gate": "T0", "name": "protocol_integrity", "pass": True},
        {"gate": "T1", "name": "temporal_labels_H5_gamma09", "pass": True},
        {"gate": "T2", "name": "validation_predictor_validity", "pass": val_model},
        {"gate": "T3", "name": "validation_primary_AMOTA_CI", "pass": all_ci_positive(val_primary, "AMOTA")},
        {"gate": "T4", "name": "validation_frontier_AMOTA_CI", "pass": all_ci_positive(val_frontier, "normalized_achieved_frontier_AMOTA")},
        {"gate": "T5", "name": "OOF_predictor_validity", "pass": bool(
            oof_validity.get("spearman") is not None and oof_validity.get("auroc_beneficial") is not None
            and oof_validity["spearman"] >= min_s and oof_validity["auroc_beneficial"] >= min_a
        )},
        {"gate": "T6", "name": "OOF_primary_AMOTA_CI", "pass": all_ci_positive(oof_primary, "AMOTA")},
        {"gate": "T7", "name": "OOF_frontier_AMOTA_CI", "pass": all_ci_positive(oof_frontier, "normalized_achieved_frontier_AMOTA")},
    ]
    fresh_confirm = external_status == "fresh" and external_primary is not None and external_frontier is not None
    ext_pass = fresh_confirm and all_ci_positive(external_primary, "AMOTA") and all_ci_positive(external_frontier, "normalized_achieved_frontier_AMOTA")
    rows.append({"gate": "T8", "name": "fresh_external_confirmation", "pass": bool(ext_pass), "applicable": bool(fresh_confirm)})
    table = pd.DataFrame(rows)
    method_locked = bool(table[table.gate.isin(["T0","T1","T2","T5","T6","T7"])]["pass"].all())
    if method_locked and ext_pass:
        status = "PAPER_LOCKED_CONFIRMATORY"
    elif method_locked:
        status = "METHOD_LOCKED_CROSSFIT_SUPPORTED_FINAL_CONFIRMATION_NOT_FRESH"
    else:
        status = "METHOD_NOT_LOCKED"
    payload = {
        "status": status,
        "method_locked": method_locked,
        "fresh_external_confirmation_pass": bool(ext_pass),
        "external_status": external_status,
        "version": cfg["temporal_lock"].get("version", "1.4.2"),
        "development_status": "previously_seen",
        "predecessor_versions": cfg["temporal_lock"].get("predecessor_versions", []),
        "interpretation": (
            "Cross-fitted sequence-disjoint evidence can lock the deployable method. "
            "Only a dataset marked fresh can upgrade the status to confirmatory paper lock."
        ),
    }
    return table, payload


def validate_locked_protocol(cfg: dict) -> None:
    lock, target = cfg["temporal_lock"], cfg["temporal_utility"]
    expected = {"horizon_frames": 5, "gamma": 0.9, "lambda_fn": 1.0,
                "lambda_fp": 1.0, "lambda_localization": 1.0, "lambda_id": 0.0,
                "packet_bits": 208, "label_rollin": "receiver_only",
                "future_uav_updates": "disabled"}
    if any(target.get(k) != v for k, v in expected.items()):
        raise ValueError("Temporal labels must keep the locked v1.4 target and roll-in.")
    if (lock["primary_rate_bps"] != 140 or lock["minimum_spearman"] != 0.20
            or lock["minimum_auroc"] != 0.62 or lock["crossfit_folds"] != 5):
        raise ValueError("Primary rate, predictor gates and five folds are fixed.")
    if (len(lock["primary_competitors"]) != 4
            or set(lock["primary_competitors"]) != {"uncertainty", "innovation", "kld", "ecd"}):
        raise ValueError("All four distinct mandatory baselines are required.")
    if set(lock["report_operating_points_bps"]) != {100, 300, 900}:
        raise ValueError("Reporting rates must remain 100, 300, 900 bit/s.")
    if not {100, 140, 300, 900}.issubset(lock["semantic_rate_sweep_bps"]):
        raise ValueError("The rate sweep is missing a required operating point.")
    if cfg["temporal_predictor"]["selection_rule"] != "validation_spearman_then_auroc_then_rmse":
        raise ValueError("Model selection must retain the validation-only rule.")
    if set(cfg["temporal_predictor"]["candidate_families"]) != {"random_forest", "extra_trees"}:
        raise ValueError("Use the two registered tree families.")


def protect_output(out: Path, signature: dict) -> None:
    previous = out / "T0_run_signature.json"
    if previous.exists():
        if json.loads(previous.read_text()).get("run_signature") != signature["run_signature"]:
            raise ValueError("Code/config/input changed: use a new output directory; old results are preserved.")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Output is nonempty without a run signature; use a new directory.")


def main() -> None:
    p = argparse.ArgumentParser(description="v1.4.2 temporal task-utility development pipeline")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--ground-truth", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", choices=[f"T{i}" for i in range(8)], default="T7")
    p.add_argument("--external-observations", type=Path)
    p.add_argument("--external-ground-truth", type=Path)
    p.add_argument("--external-status", choices=["fresh", "previously_seen"])
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    validate_locked_protocol(cfg)
    if (args.external_observations is None) ^ (args.external_ground_truth is None):
        raise ValueError("Provide both external tables, or neither.")
    if (args.external_observations is not None) != (args.external_status is not None):
        raise ValueError("External status and external tables must be provided together.")
    obs = read_table(args.observations, string_columns=("split","sequence_id","timestamp","source_object_id"))
    gt = read_table(args.ground_truth, string_columns=("split","sequence_id","timestamp","object_id"))
    validate_tables(obs, gt)
    assert_no_policy_leakage(TEMPORAL_FEATURE_COLUMNS)
    codec = ObjectSemanticCodec(CodecConfig(**cfg["codec"]))
    if codec.payload_bits != 208:
        raise ValueError("v1.4 is locked to the 208-bit semantic object packet.")
    if str(cfg.get("tracker", {}).get("external_update_mode")) != "batch_hungarian":
        raise ValueError("v1.4 requires tracker.external_update_mode=batch_hungarian.")
    horizon = int(cfg["temporal_utility"]["horizon_frames"])
    gamma = float(cfg["temporal_utility"]["gamma"])
    if horizon != 5 or not math.isclose(gamma, 0.9):
        raise ValueError("Paper-lock v1.4 fixes H=5 and gamma=0.9; do not tune them in this run.")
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
    out.mkdir(parents=True, exist_ok=True)
    sig = run_signature(args.config, args.observations, args.ground_truth)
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
    counts = seq_manifest.role.value_counts().to_dict()
    if counts != {"train": int(cfg["temporal_lock"].get("expected_train_sequences", 15)),
                  "val": int(cfg["temporal_lock"].get("expected_val_sequences", 10))}:
        raise ValueError(f"Wrong development sequence split: {counts}")
    write_csv(seq_manifest, out / "T0_sequence_manifest.csv")
    atomic_json(out / "T0_input_audit.json", {
        "pass": True, "packet_bits": 208, "horizon_frames": horizon, "gamma": gamma,
        "roles": seq_manifest.role.value_counts().to_dict(), "n_sequences": len(seq_manifest),
        "feature_count": len(TEMPORAL_FEATURE_COLUMNS), "ground_truth_in_online_features": False,
        "run_signature": global_sig,
        "version": "1.4.2", "development_status": "previously_seen",
    })
    if args.stop_after == "T0": return

    print("T0 PASS; generating T1 temporal labels", flush=True)
    # T1: per-sequence temporal labels with power-loss-safe checkpoints.
    t1 = out / "T1_temporal_labels"
    seq_dir, cp_dir = t1 / "sequences", t1 / "checkpoints"
    seq_dir.mkdir(parents=True, exist_ok=True); cp_dir.mkdir(parents=True, exist_ok=True)
    label_cfg = TemporalLabelConfig(horizon_frames=horizon, gamma=gamma)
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
    labels_path = t1 / "T1_temporal_labels.csv.gz"
    write_csv(labels, labels_path)
    write_csv(label_summary(labels), t1 / "T1_label_summary_by_split.csv")
    quant = labels.groupby("split")["temporal_utility"].quantile([0,0.05,0.25,0.5,0.75,0.95,1]).unstack().reset_index()
    quant.columns = ["split","q00","q05","q25","q50","q75","q95","q100"]
    write_csv(quant, t1 / "T1_label_quantiles.csv")
    write_csv(pd.DataFrame({"feature": TEMPORAL_FEATURE_COLUMNS, "online_available": True, "uses_ground_truth": False}), t1 / "T1_feature_audit.csv")
    atomic_json(t1 / "T1_complete.json", {"complete": True, "signature": global_sig, "n_labels": len(labels)})
    if args.stop_after == "T1": return

    print(f"T1 complete: {len(labels)} labels; fitting T2", flush=True)
    # T2: predictor fit and validation-only model-family selection.
    t2 = out / "T2_temporal_predictor"
    t2.mkdir(exist_ok=True)
    t2cp = t2 / "T2_checkpoint.json"
    required = [t2 / "temporal_model_selected.joblib", t2 / "T2_model_selection.csv", t2 / "T2_validation_predictions.csv.gz"]
    if not stage_ok(t2cp, global_sig, required, args.resume):
        model, family, report, pred_table = fit_and_select_temporal_model(labels, cfg, t2)
        report["selected"] = report.family.astype(str) == family
        write_csv(report, t2 / "T2_model_selection.csv")
        write_csv(pred_table, t2 / "T2_validation_predictions.csv.gz")
        pred = pred_table[f"prediction_{family}"].to_numpy(float)
        target = pred_table.temporal_utility.to_numpy(float)
        write_csv(calibration_table(target, pred, bins=int(cfg["temporal_predictor"]["calibration_bins"])), t2 / "T2_validation_calibration.csv")
        write_csv(feature_importance_table(model), t2 / "T2_feature_importance.csv")
        save_stage(t2cp, global_sig, required, {"selected_family": family})
    bundle = joblib.load(t2 / "temporal_model_selected.joblib")
    model = bundle["model"]; family = str(bundle["family"]); features = list(bundle["features"])
    model_report = pd.read_csv(t2 / "T2_model_selection.csv")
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

    # T5: 5-fold sequence cross-fitting over all 25 development sequences.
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
        fmodel_path = fdir / "model.joblib"
        fcp = fdir / "fold_checkpoint.json"
        fsig = hashlib.sha256(f"{global_sig}|fold|{fold}|{family}".encode()).hexdigest()
        # Fit/reuse the fixed family; no model-family selection inside outer folds.
        model_cp = fdir / "model_checkpoint.json"
        if stage_ok(model_cp, fsig, [fmodel_path], args.resume):
            fb = joblib.load(fmodel_path); fmodel = fb["model"]
        else:
            fmodel = fit_temporal_family(train_labels, cfg, family, seed=int(cfg["seed"]) + fold)
            temporary_model = fmodel_path.with_name(".model.joblib.tmp")
            joblib.dump({"model": fmodel, "family": family, "features": features,
                         "signature": fsig, "training_sequences": sorted(set(train_labels.sequence_id))}, temporary_model)
            temporary_model.replace(fmodel_path)
            save_stage(model_cp, fsig, [fmodel_path])
        pred = fmodel.predict(test_labels[features])
        vr = evaluate_temporal_predictions(test_labels.temporal_utility.to_numpy(float), pred)
        fold_reports.append({"fold": fold, "family": family, **vr, "n_train_sequences": n_folds and len(sequences)-len(fold_seq), "n_test_sequences": len(fold_seq)})
        tmp = test_labels[["sequence_id","frame_id","frame_candidate_index","temporal_utility"]].copy()
        tmp["prediction"] = pred; tmp["fold"] = fold
        oof_pred_rows.append(tmp)
        fobs = obs[obs.sequence_id.astype(str).isin(fold_seq)].copy()
        fgt = gt[gt.sequence_id.astype(str).isin(fold_seq)].copy()
        with ProcessPoolExecutor(max_workers=min(REPLAY_WORKERS, len(rates))) as ex:
            futures = {
                ex.submit(
                    run_policy_checkpoint, "temporal_tu", rate, fobs, fgt, cfg, codec, ecfg,
                    fdir / "replay", fsig, args.resume, fmodel, features,
                ): rate
                for rate in rates
            }
            for fut in as_completed(futures):
                rate = futures[fut]
                s, q, tr = fut.result()
                learned_seq_rows.append(q); learned_track_by_rate[rate].append(tr)
        save_stage(fcp, fsig, [fmodel_path], {"fold": fold, "complete": True})
    write_csv(pd.DataFrame(fold_reports), t5 / "T5_fold_model_reports.csv")
    oof_predictions = pd.concat(oof_pred_rows, ignore_index=True)
    write_csv(oof_predictions, t5 / "T5_OOF_label_predictions.csv.gz")
    oof_validity = evaluate_temporal_predictions(oof_predictions.temporal_utility.to_numpy(float), oof_predictions.prediction.to_numpy(float))
    atomic_json(t5 / "T5_OOF_predictor_validity.json", oof_validity)

    # Baselines need no fold-specific model; run once over all development sequences.
    baseline_seq_rows = []
    bdir = t5 / "baselines_all_sequences"
    baseline_tasks = [(rate, policy) for rate in rates for policy in competitors]
    with ProcessPoolExecutor(max_workers=REPLAY_WORKERS) as ex:
        futures = {
            ex.submit(run_policy_checkpoint, policy, rate, obs, gt, cfg, codec, ecfg, bdir, global_sig, args.resume): (rate, policy)
            for rate, policy in baseline_tasks
        }
        for fut in as_completed(futures):
            s, q, _ = fut.result()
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

    # Aggregate OOF trajectories at each rate for standard metrics.
    oof_tracking_rows = []
    all_gt = gt.copy()
    for rate in rates:
        tr = pd.concat(learned_track_by_rate[rate], ignore_index=True) if learned_track_by_rate[rate] else empty_tracks()
        metrics = eval_tracks(tr, all_gt, ecfg)
        seq_at = learned_seq[np.isclose(learned_seq.rate_bps_target.astype(float), rate)]
        bits = int(seq_at.n_sent.sum()) * 208
        frames = int(seq_at.n_frames.sum())
        oof_tracking_rows.append({
            "policy": "temporal_tu", "rate_bps_target": rate,
            "bitrate_bps": bits / max(frames * float(cfg["dataset"]["frame_dt"]), 1e-12),
            **metrics,
        })
    write_csv(pd.DataFrame(oof_tracking_rows), t5 / "T5_OOF_tracking_metrics.csv")
    if args.stop_after == "T5": return

    # T6: exact clean-channel update set, with loss/deadline filtering only.
    t6 = out / "T6_channel_stress"; t6.mkdir(exist_ok=True)
    channel_rows, channel_seq_rows = [], []
    fixed_decisions = pd.read_csv(t3 / "decisions" / f"{replay_key('temporal_tu', primary)}.csv.gz")
    write_csv(fixed_decisions, t6 / "T6_fixed_decisions.csv.gz")
    atomic_json(t6 / "T6_stress_protocol.json", {
        "selection_mode": "fixed_clean_channel_update_set",
        "delay_model": "deadline_filter_same_frame_update",
        "message_deadline_ms": cfg["channel"]["message_deadline_ms"],
        "channel_adaptive": False,
        "note": "Delay below the deadline does not simulate queued or stale updates.",
    })
    channel_scenarios = [
        (delay, loss)
        for delay in cfg["channel"]["delay_sweep_ms"]
        for loss in cfg["channel"]["packet_loss_sweep"]
    ]
    with ProcessPoolExecutor(max_workers=min(REPLAY_WORKERS, len(channel_scenarios))) as ex:
        futures = {}
        for delay, loss in channel_scenarios:
            sobs = val_obs.copy(); sobs["delay_ms"] = float(delay); sobs["p_loss"] = float(loss)
            scenario = f"delay{int(delay)}_loss{str(loss).replace('.', 'p')}"
            ssig = hashlib.sha256(f"{global_sig}|channel|{delay}|{loss}".encode()).hexdigest()
            fut = ex.submit(
                run_policy_checkpoint, "temporal_tu", primary, sobs, val_gt, cfg, codec, ecfg,
                t6 / scenario, ssig, args.resume, model, features, True, fixed_decisions,
            )
            futures[fut] = (delay, loss)
        for fut in as_completed(futures):
            delay, loss = futures[fut]
            s, q, _ = fut.result()
            if int(s["n_sent"]) != int(fixed_decisions.selected.sum()):
                raise ValueError("Channel stress changed the fixed update set.")
            channel_rows.append({"delay_ms": delay, "p_loss": loss, **s})
            q["delay_ms"] = delay; q["p_loss"] = loss; channel_seq_rows.append(q)
    write_csv(pd.DataFrame(channel_rows), t6 / "T6_channel_robustness.csv")
    write_csv(pd.concat(channel_seq_rows, ignore_index=True), t6 / "T6_channel_sequence_metrics.csv")
    if args.stop_after == "T6": return

    # T7: train final development model, optional external evaluation, gates, paper CSVs.
    t7 = out / "T7_paper_lock"; t7.mkdir(exist_ok=True)
    final_model = fit_temporal_family(labels, cfg, family)
    joblib.dump({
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
        egt = read_table(args.external_ground_truth, string_columns=("split","sequence_id","timestamp","object_id"))
        validate_tables(eobs, egt)
        if external_status == "fresh":
            development_ids = set(obs.sequence_id.astype(str)) | set(gt.sequence_id.astype(str))
            external_ids = set(eobs.sequence_id.astype(str)) | set(egt.sequence_id.astype(str))
            if development_ids & external_ids:
                raise ValueError("Fresh external data overlap development sequences.")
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
        **decision,
    }
    atomic_json(out / "TEMPORAL_LOCK_COMPLETE.json", complete)
    print(json.dumps(complete, indent=2))


if __name__ == "__main__":
    main()
