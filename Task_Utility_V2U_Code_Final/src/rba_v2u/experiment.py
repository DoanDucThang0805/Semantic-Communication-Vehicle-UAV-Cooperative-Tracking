from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

from .codec import CodecConfig, ObjectSemanticCodec
from .schema import (
    GT_COLUMNS,
    OBS_COLUMNS,
    POLICY_FEATURE_COLUMNS,
    assert_no_policy_leakage,
    validate_tables,
)
from .statistics import paired_bootstrap
from .table_io import preferred_table_path, read_table, write_table
from .tracker import CVTracker


def _tracker(cfg: dict) -> CVTracker:
    t = cfg["tracker"]
    return CVTracker(
        cfg["dataset"]["frame_dt"],
        t["process_accel_std"],
        t["initial_position_std"],
        t["initial_velocity_std"],
        t["association_center_threshold_m"],
        t["max_missed_frames"],
    )


def _stable_u(*parts, seed: int) -> float:
    digest = hashlib.sha256("|".join(map(str, (seed,) + parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def assign_dev_splits(observations: pd.DataFrame, ground_truth: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    names = sorted(observations["split"].unique())
    if {"train", "val", "test"}.issubset(names):
        # The role names alone do not prove that ``test`` came from the
        # official test release (the fallback protocol maps official-val to
        # test).  Preserve that distinction for evidence reporting.
        return observations, ground_truth, "preassigned_sequence_split"
    sequences = sorted(observations["sequence_id"].unique())
    mapping = {}
    for i, sequence in enumerate(sequences):
        frac = i / max(len(sequences), 1)
        mapping[sequence] = "train" if frac < 0.5 else ("val" if frac < 0.75 else "test")
    if len(sequences) < 3:
        mapping = {s: ["train", "val", "test"][i % 3] for i, s in enumerate(sequences)}
    obs = observations.copy()
    gt = ground_truth.copy()
    obs["split"] = obs["sequence_id"].map(mapping)
    gt["split"] = gt["sequence_id"].map(mapping)
    return obs, gt, "development_sequence_split"


def validate_preassigned_sequence_splits(
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    expected_counts: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Require an already locked, sequence-disjoint paper split."""
    required_roles = {"train", "val", "test"}
    observed_roles = set(observations["split"].astype(str))
    truth_roles = set(ground_truth["split"].astype(str))
    if observed_roles != required_roles or truth_roles != required_roles:
        raise ValueError(
            "Task-utility paper run requires preassigned train/val/test roles; "
            f"observations={sorted(observed_roles)}, ground_truth={sorted(truth_roles)}"
        )

    role_by_sequence: dict[str, set[str]] = {}
    for table in (observations, ground_truth):
        for sequence, group in table.groupby(table["sequence_id"].astype(str)):
            role_by_sequence.setdefault(str(sequence), set()).update(
                group["split"].astype(str).unique()
            )
    inconsistent = {
        sequence: sorted(roles)
        for sequence, roles in role_by_sequence.items()
        if len(roles) != 1
    }
    if inconsistent:
        examples = dict(list(inconsistent.items())[:5])
        raise ValueError(f"Sequence split leakage/inconsistency: {examples}")

    if expected_counts:
        actual = {role: 0 for role in required_roles}
        for roles in role_by_sequence.values():
            actual[next(iter(roles))] += 1
        expected = {role: int(expected_counts[role]) for role in required_roles}
        if actual != expected:
            raise ValueError(
                f"Locked sequence counts do not match: expected={expected}, actual={actual}"
            )
    return observations, ground_truth, "locked_preassigned_sequence_split"


def _gt_lookup(gt: pd.DataFrame) -> dict:
    return {
        (str(r.sequence_id), int(r.frame_id), str(r.object_id)): np.array(
            [r.x, r.y, r.vx, r.vy], dtype=float
        )
        for r in gt.itertuples()
    }


def _inside_evaluation_range(table: pd.DataFrame, bounds) -> pd.Series:
    if bounds is None:
        return pd.Series(True, index=table.index)
    x_min, y_min, x_max, y_max = map(float, bounds)
    return table["x"].between(x_min, x_max) & table["y"].between(y_min, y_max)


def _evaluation_ground_truth(ground_truth: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Select exactly the vehicle GT population used by the main evaluator."""
    tracking_cfg = cfg.get("tracking_evaluation")
    if not tracking_cfg:
        return ground_truth
    selected = ground_truth
    classes = tuple(str(v).lower() for v in tracking_cfg.get("gt_classes", []))
    if classes and "class_name" in selected:
        selected = selected[
            selected["class_name"].astype(str).str.lower().isin(classes)
        ]
    bounds = tracking_cfg.get(
        "evaluation_range_xy", cfg.get("dataset", {}).get("evaluation_range_xy")
    )
    return selected[_inside_evaluation_range(selected, bounds)].copy()


def _evaluation_tracks(tracks: list[dict], cfg: dict) -> list[dict]:
    """Apply the same class/range population to diagnostic predictions."""
    tracking_cfg = cfg.get("tracking_evaluation")
    if not tracking_cfg or not tracks:
        return tracks
    selected = pd.DataFrame(tracks)
    classes = tuple(
        str(v).lower()
        for v in tracking_cfg.get("prediction_classes", [])
    )
    if classes and "class_name" in selected:
        selected = selected[
            selected["class_name"].astype(str).str.lower().isin(classes)
        ]
    bounds = tracking_cfg.get(
        "evaluation_range_xy", cfg.get("dataset", {}).get("evaluation_range_xy")
    )
    selected = selected[_inside_evaluation_range(selected, bounds)]
    return selected.to_dict("records")


def build_candidates(observations: pd.DataFrame, ground_truth: pd.DataFrame, cfg: dict, codec: ObjectSemanticCodec) -> pd.DataFrame:
    assert_no_policy_leakage(POLICY_FEATURE_COLUMNS)
    # The PointPillar export is a generic vehicle class.  Do not supervise it
    # with nearby pedestrian/cyclist IDs or GT outside the locked benchmark
    # range.
    truth = _gt_lookup(_evaluation_ground_truth(ground_truth, cfg))
    rows = []
    sequences = sorted(
        set(observations["sequence_id"].astype(str))
        | set(ground_truth["sequence_id"].astype(str))
    )
    for sequence in sequences:
        seq_obs = observations[observations.sequence_id.astype(str) == sequence]
        seq_gt = ground_truth[ground_truth.sequence_id.astype(str) == sequence]
        tracker = _tracker(cfg)
        frame_ids = sorted(
            set(seq_obs["frame_id"].astype(int))
            | set(seq_gt["frame_id"].astype(int))
        )
        for frame_id in frame_ids:
            frame = seq_obs[seq_obs.frame_id == frame_id]
            tracker.predict()
            ego = [r._asdict() for r in frame[frame.agent_id == 1].itertuples(index=False)]
            tracker.update_batch(ego, external=False)
            for helper in frame[frame.agent_id == 2].itertuples(index=False):
                row = helper._asdict()
                features = tracker.feature_for(row, codec.payload_bits / 1200.0)
                track, _ = tracker.nearest_track(row)
                key = (str(sequence), int(frame_id), str(row["source_object_id"]))
                target = truth.get(key)
                if target is None:
                    gain = 0.0
                else:
                    before = 10.0 if track is None else float(np.linalg.norm(track.x[:2] - target[:2]))
                    hypothetical = copy.deepcopy(tracker)
                    updated = hypothetical.update_one(row, external=True, allow_spawn=True)
                    after = float(np.linalg.norm(updated.x[:2] - target[:2])) if updated else before
                    gain = before - after
                rows.append(
                    {
                        "split": row["split"],
                        "sequence_id": sequence,
                        "frame_id": int(frame_id),
                        "candidate_index": len(rows),
                        **features,
                        "utility_target": gain,
                        "beneficial": int(gain > 0.02),
                    }
                )
    return pd.DataFrame(rows)


def train_utility(
    candidates: pd.DataFrame,
    cfg: dict,
    output: Path,
    feature_columns: list[str] | None = None,
) -> tuple[RandomForestRegressor, dict]:
    feature_columns = list(feature_columns or POLICY_FEATURE_COLUMNS)
    assert_no_policy_leakage(feature_columns)
    train = candidates[candidates.split == "train"]
    val = candidates[candidates.split == "val"]
    if train.empty:
        raise ValueError("Utility fitting requires a non-empty train split.")
    if val.empty:
        raise ValueError("Threshold selection requires a non-empty validation split.")
    u = cfg["utility_model"]
    model = RandomForestRegressor(
        n_estimators=u["n_estimators"],
        max_depth=u["max_depth"],
        min_samples_leaf=min(u["min_samples_leaf"], max(1, len(train) // 4)),
        random_state=cfg["seed"],
        n_jobs=int(u.get("n_jobs", -1)),
    )
    model.fit(train[feature_columns], train["utility_target"])
    pred = model.predict(val[feature_columns])
    labels = val["beneficial"].to_numpy()
    auroc = float(roc_auc_score(labels, pred)) if len(np.unique(labels)) == 2 else None
    rho = float(spearmanr(val["utility_target"], pred).statistic) if len(val) > 2 else None
    threshold = float(np.quantile(pred, 0.7)) if len(pred) else 0.0
    report = {"validation_auroc": auroc, "validation_spearman": rho, "learned_threshold": threshold}
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_columns, "report": report}, output)
    return model, report


def _match_metrics(tracks: list[dict], gt_rows: pd.DataFrame, threshold: float = 5.0) -> tuple[float, int, int, int]:
    if gt_rows.empty:
        return 0.0, 0, len(tracks), 0
    if not tracks:
        return 0.0, 0, 0, len(gt_rows)
    a = np.array([[t["x"], t["y"]] for t in tracks])
    b = gt_rows[["x", "y"]].to_numpy()
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    invalid_cost = 1e9
    gated_cost = np.where(cost <= threshold, cost, invalid_cost)
    ti, gi = linear_sum_assignment(gated_cost)
    distances = [
        cost[i, j]
        for i, j in zip(ti, gi)
        if gated_cost[i, j] < invalid_cost
    ]
    matched = len(distances)
    return float(sum(d * d for d in distances)), matched, len(tracks) - matched, len(gt_rows) - matched


def replay_policy(
    policy: str,
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
    model,
    learned_threshold: float,
    collect_tracks: bool = False,
    feature_columns: list[str] | None = None,
    policy_options: dict | None = None,
    message_bits_for_feature: int | None = None,
) -> dict | tuple[dict, pd.DataFrame]:
    feature_columns = list(feature_columns or POLICY_FEATURE_COLUMNS)
    assert_no_policy_leakage(feature_columns)
    policy_options = dict(policy_options or {})
    feature_payload_bits = (
        int(message_bits_for_feature)
        if message_bits_for_feature is not None
        else int(codec.payload_bits)
    )
    ground_truth = _evaluation_ground_truth(ground_truth, cfg)
    total_bits = sent = delivered = total_candidates = 0
    sq = 0.0
    matched = fp = fn = frames = 0
    seed = cfg["seed"]
    track_rows: list[dict] = []
    helper_observations = observations[observations.agent_id == 2]
    defer_late_learned = (
        policy == "learned"
        and not helper_observations.empty
        and bool(
            (
                helper_observations["delay_ms"].astype(float)
                > float(cfg["channel"]["message_deadline_ms"])
            ).all()
        )
    )
    deferred_features: list[dict] = []
    sequences = sorted(
        set(observations["sequence_id"].astype(str))
        | set(ground_truth["sequence_id"].astype(str))
    )
    for sequence in sequences:
        seq_obs = observations[observations.sequence_id.astype(str) == sequence]
        seq_gt = ground_truth[ground_truth.sequence_id.astype(str) == sequence]
        tracker = _tracker(cfg)
        frame_ids = sorted(
            set(seq_obs["frame_id"].astype(int))
            | set(seq_gt["frame_id"].astype(int))
        )
        for frame_id in frame_ids:
            frame = seq_obs[seq_obs.frame_id == frame_id]
            frames += 1
            tracker.predict()
            ego = [r._asdict() for r in frame[frame.agent_id == 1].itertuples(index=False)]
            tracker.update_batch(ego, external=False)
            helpers = [r._asdict() for r in frame[frame.agent_id == 2].itertuples(index=False)]
            for local_idx, row in enumerate(helpers):
                total_candidates += 1
                feat = tracker.feature_for(row, feature_payload_bits / 1200.0)
                # Tree inference is only required by the learned policy. The
                # rule-based baselines otherwise wasted one model call for
                # every candidate in every replay.
                score = (
                    float(
                        model.predict(
                            pd.DataFrame([feat])[feature_columns]
                        )[0]
                    )
                    if policy == "learned" and not defer_late_learned
                    else 0.0
                )
                if policy == "no_coop":
                    choose = False
                elif policy == "all":
                    choose = True
                elif policy == "random_30":
                    choose = _stable_u(sequence, frame_id, local_idx, "random", seed=seed) < float(
                        policy_options.get("random_rate", 0.30)
                    )
                elif policy == "periodic_3":
                    period = int(policy_options.get("period", 3))
                    if period < 1:
                        raise ValueError("period must be at least one")
                    choose = int(frame_id) % period == 0
                elif policy == "uncertainty":
                    choose = feat["receiver_pos_std"] >= float(
                        policy_options.get("uncertainty_threshold", 2.0)
                    )
                elif policy == "innovation":
                    choose = feat["innovation_norm"] >= float(
                        policy_options.get("innovation_threshold", 2.0)
                    )
                elif policy == "learned":
                    if defer_late_learned:
                        # No message can arrive before the deadline, so send
                        # choices cannot alter receiver state.  Defer the
                        # independent scores and evaluate them in one batch.
                        deferred_features.append(feat)
                        choose = False
                    else:
                        choose = score >= learned_threshold
                else:
                    raise ValueError(policy)
                if choose:
                    sent += 1
                    payload = codec.encode(row)
                    total_bits += len(payload) * 8
                    arrives = row["delivery_u"] > row["p_loss"] and row["delay_ms"] <= cfg["channel"]["message_deadline_ms"]
                    if arrives:
                        decoded = codec.decode(payload)
                        decoded.update(
                            {
                                "snr_db": row["snr_db"],
                                "p_loss": row["p_loss"],
                                "delay_ms": row["delay_ms"],
                                "agent_distance_m": row["agent_distance_m"],
                            }
                        )
                        tracker.update_one(decoded, external=True, allow_spawn=True)
                        delivered += 1
            gt_frame = seq_gt[seq_gt.frame_id == frame_id]
            snapshot = tracker.snapshot()
            if collect_tracks:
                if not gt_frame.empty:
                    timestamp = str(gt_frame.iloc[0]["timestamp"])
                elif not frame.empty:
                    timestamp = str(frame.iloc[0]["timestamp"])
                else:
                    timestamp = str(frame_id)
                for track in snapshot:
                    track_rows.append(
                        {
                            "policy": policy,
                            "sequence_id": str(sequence),
                            "frame_id": int(frame_id),
                            "timestamp": timestamp,
                            **track,
                        }
                    )
            diagnostic_snapshot = _evaluation_tracks(snapshot, cfg)
            f_sq, f_m, f_fp, f_fn = _match_metrics(
                diagnostic_snapshot, gt_frame
            )
            sq += f_sq
            matched += f_m
            fp += f_fp
            fn += f_fn
    if defer_late_learned and deferred_features:
        deferred_scores = model.predict(
            pd.DataFrame(deferred_features)[feature_columns]
        )
        sent = int(np.count_nonzero(deferred_scores >= learned_threshold))
        total_bits = sent * int(codec.payload_bits)
    duration = frames * cfg["dataset"]["frame_dt"]
    result = {
        "policy": policy,
        "rmse_position_m": float(np.sqrt(sq / max(matched, 1))),
        "recall": matched / max(matched + fn, 1),
        "precision": matched / max(matched + fp, 1),
        "bits_total": total_bits,
        "bitrate_bps": total_bits / max(duration, 1e-9),
        "send_rate": sent / max(total_candidates, 1),
        "delivery_rate": delivered / max(sent, 1),
        "n_frames": frames,
        "n_candidates": total_candidates,
        "n_matched": matched,
        "quality_score": matched / max(matched + fn, 1)
        - 0.05 * float(np.sqrt(sq / max(matched, 1))),
    }
    if collect_tracks:
        return result, pd.DataFrame(track_rows)
    return result


def _run_signature(
    observations: pd.DataFrame, ground_truth: pd.DataFrame, cfg: dict
) -> str:
    digest = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    )
    digest.update(b"rba-v2u-run-signature-v2")
    for table, columns in (
        (observations, OBS_COLUMNS),
        (ground_truth, GT_COLUMNS),
    ):
        hashed = pd.util.hash_pandas_object(
            table[columns], index=True
        ).to_numpy(dtype=np.uint64)
        digest.update(hashed.tobytes())
    return digest.hexdigest()


def run_experiment(
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    output: Path,
    resume: bool = False,
) -> dict:
    validate_tables(observations, ground_truth)
    observations, ground_truth, split_protocol = assign_dev_splits(observations, ground_truth)
    codec = ObjectSemanticCodec(CodecConfig(**cfg["codec"]))
    output.mkdir(parents=True, exist_ok=True)
    signature = _run_signature(observations, ground_truth, cfg)
    signature_path = output / "CP3_run_signature.json"
    prior_signature = None
    if signature_path.exists():
        prior_signature = json.loads(
            signature_path.read_text(encoding="utf-8")
        ).get("sha256")
    cache_valid = resume and prior_signature == signature
    candidate_path = preferred_table_path(output, "CP4_candidates")
    model_path = output / "CP5_utility_model.joblib"
    if cache_valid and candidate_path.exists() and model_path.exists():
        candidates = read_table(candidate_path)
        bundle = joblib.load(model_path)
        model = bundle["model"]
        model_report = bundle["report"]
    else:
        candidates = build_candidates(observations, ground_truth, cfg, codec)
        write_table(candidates, candidate_path)
        model, model_report = train_utility(candidates, cfg, model_path)
    signature_path.write_text(
        json.dumps(
            {
                "checkpoint": "CP3_RUN_SIGNATURE",
                "sha256": signature,
                "resume_cache_used": bool(cache_valid),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    test_obs = observations[observations.split == "test"]
    test_gt = ground_truth[ground_truth.split == "test"]
    if test_obs.empty:
        if cfg.get("data_mode") == "detector_export":
            raise ValueError(
                "Detector-export evaluation requires a non-empty held-out test split."
            )
        test_obs, test_gt = observations, ground_truth
    policies = ["no_coop", "all", "periodic_3", "random_30", "uncertainty", "innovation", "learned"]
    policy_dir = output / "CP6_policies"
    policy_dir.mkdir(exist_ok=True)
    summaries = []
    for policy in policies:
        checkpoint = policy_dir / f"{policy}.json"
        if cache_valid and checkpoint.exists():
            result = json.loads(checkpoint.read_text(encoding="utf-8"))
        else:
            result = replay_policy(
                policy, test_obs, test_gt, cfg, codec, model,
                model_report["learned_threshold"],
            )
            checkpoint.write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )
        summaries.append(result)
    pd.DataFrame(summaries).to_csv(output / "CP6_policy_summary.csv", index=False)
    sequence_rows = []
    test_sequences = sorted(
        set(test_obs["sequence_id"].astype(str))
        | set(test_gt["sequence_id"].astype(str))
    )
    for sequence in test_sequences:
        seq_obs = test_obs[test_obs.sequence_id == sequence]
        seq_gt = test_gt[test_gt.sequence_id == sequence]
        for policy in ("no_coop", "all", "learned"):
            result = replay_policy(
                policy, seq_obs, seq_gt, cfg, codec, model,
                model_report["learned_threshold"],
            )
            sequence_rows.append({"sequence_id": sequence, **result})
    sequence_table = pd.DataFrame(sequence_rows)
    sequence_table.to_csv(output / "CP7_sequence_metrics.csv", index=False)

    sweep_rows = []
    if cfg.get("runtime", {}).get("run_channel_sweep", True):
        for delay in cfg["channel"].get(
            "delay_sweep_ms", [cfg["channel"]["default_delay_ms"]]
        ):
            for p_loss in cfg["channel"].get(
                "packet_loss_sweep", [cfg["channel"]["default_packet_loss"]]
            ):
                scenario_obs = test_obs.copy()
                scenario_obs["delay_ms"] = float(delay)
                scenario_obs["p_loss"] = float(p_loss)
                result = replay_policy(
                    "learned", scenario_obs, test_gt, cfg, codec, model,
                    model_report["learned_threshold"],
                )
                sweep_rows.append({"delay_ms": delay, "p_loss": p_loss, **result})
    pd.DataFrame(sweep_rows).to_csv(output / "CP6_channel_sweep.csv", index=False)
    no = next(r for r in summaries if r["policy"] == "no_coop")
    learned = next(r for r in summaries if r["policy"] == "learned")
    all_policy = next(r for r in summaries if r["policy"] == "all")
    learned_seq = sequence_table[sequence_table.policy == "learned"].sort_values("sequence_id")
    no_seq = sequence_table[sequence_table.policy == "no_coop"].sort_values("sequence_id")
    bootstrap = paired_bootstrap(
        learned_seq["quality_score"].to_numpy(),
        no_seq["quality_score"].to_numpy(),
        cfg["statistics"]["bootstrap_samples"],
        cfg["statistics"]["confidence_level"],
        cfg["seed"],
    )
    minimum_spearman = float(
        cfg.get("selection", {}).get("minimum_spearman", 0.20)
    )
    minimum_auroc = float(
        cfg.get("selection", {}).get("minimum_auroc", 0.62)
    )
    g4_pass = (
        model_report["validation_spearman"] is not None
        and model_report["validation_auroc"] is not None
        and float(model_report["validation_spearman"]) >= minimum_spearman
        and float(model_report["validation_auroc"]) >= minimum_auroc
    )
    g5_pass = (
        learned["bits_total"] < all_policy["bits_total"]
        and float(bootstrap["ci_low"]) > 0.0
    )
    gates = {
        "split_protocol": split_protocol,
        "evidence_mode": cfg.get("data_mode", "unknown"),
        "publishable_main_table": (
            cfg.get("data_mode") == "detector_export"
            and split_protocol == "preassigned_sequence_split"
            and cfg.get("evidence_profile") == "full-val-test"
            and cfg.get("split_strategy", "official") == "official"
        ),
        "evidence_profile": cfg.get("evidence_profile", "unspecified"),
        "data_split_strategy": cfg.get("split_strategy", "official"),
        "G0_no_policy_leakage": True,
        "G1_cooperation_improves_quality": all_policy["quality_score"] > no["quality_score"],
        "G2_learned_saves_bits_vs_all": learned["bits_total"] < all_policy["bits_total"],
        "G3_learned_not_worse_than_no_coop": learned["quality_score"] >= no["quality_score"] - 0.02,
        "G4_validation_utility_predictable": g4_pass,
        "G4_thresholds": {
            "minimum_spearman": minimum_spearman,
            "minimum_auroc": minimum_auroc,
        },
        "G5_test_quality_bit_ci_positive": g5_pass,
        **model_report,
        "paired_bootstrap_quality_learned_minus_no_coop": bootstrap,
    }
    (output / "CP7_gates.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
    return gates
