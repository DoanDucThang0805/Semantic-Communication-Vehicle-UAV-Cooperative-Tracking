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

from .codec import ObjectSemanticCodec
from .experiment import _evaluation_ground_truth, _evaluation_tracks
from .schema import assert_no_policy_leakage
from .task_utility import (
    TASK_UTILITY_FEATURE_COLUMNS,
    TaskUtilityWeights,
    TokenBucket,
    frame_tracking_components,
    gaussian_kld_ecd,
    stable_score,
    utility_from_gain_components,
)
from .tracker import CVTracker


def make_tracker(cfg: dict) -> CVTracker:
    t = cfg["tracker"]
    return CVTracker(
        cfg["dataset"]["frame_dt"],
        t["process_accel_std"],
        t["initial_position_std"],
        t["initial_velocity_std"],
        t["association_center_threshold_m"],
        t["max_missed_frames"],
    )


def _gt_state_lookup(ground_truth: pd.DataFrame, cfg: dict) -> dict:
    gt = _evaluation_ground_truth(ground_truth, cfg)
    return {
        (str(r.sequence_id), int(r.frame_id), str(r.object_id)): np.array(
            [r.x, r.y, r.vx, r.vy], dtype=float
        )
        for r in gt.itertuples()
    }


def build_task_candidates(
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
) -> pd.DataFrame:
    """Build reusable counterfactual components for both legacy and TU labels."""
    assert_no_policy_leakage(TASK_UTILITY_FEATURE_COLUMNS)
    reference_rollout = str(
        cfg.get("task_utility", {}).get(
            "counterfactual_reference_rollout", "all_object"
        )
    )
    if reference_rollout != "all_object":
        raise ValueError(
            "The locked counterfactual protocol requires "
            "task_utility.counterfactual_reference_rollout=all_object."
        )
    truth_lookup = _gt_state_lookup(ground_truth, cfg)
    eval_gt = _evaluation_ground_truth(ground_truth, cfg)
    rows: list[dict] = []
    sequences = sorted(
        set(observations["sequence_id"].astype(str))
        | set(ground_truth["sequence_id"].astype(str))
    )
    for sequence in sequences:
        seq_obs = observations[observations.sequence_id.astype(str) == sequence]
        seq_gt = eval_gt[eval_gt.sequence_id.astype(str) == sequence]
        tracker = make_tracker(cfg)
        previous_gt_to_track: dict[str, int] = {}
        receiver_ever_matched: set[str] = set()
        receiver_unmatched_streak: dict[str, int] = {}
        frame_ids = sorted(
            set(seq_obs["frame_id"].astype(int)) | set(seq_gt["frame_id"].astype(int))
        )
        for frame_id in frame_ids:
            frame = seq_obs[seq_obs.frame_id == frame_id]
            gt_frame = seq_gt[seq_gt.frame_id == frame_id]
            tracker.predict()
            ego = [r._asdict() for r in frame[frame.agent_id == 1].itertuples(index=False)]
            tracker.update_batch(ego, external=False)
            base_snapshot = _evaluation_tracks(tracker.snapshot(), cfg)
            before, current_mapping = frame_tracking_components(
                base_snapshot, gt_frame, previous_gt_to_track, cfg
            )
            gt_ids = set(gt_frame["object_id"].astype(str))
            base_unmatched_streak = {
                gt_id: (
                    0
                    if gt_id in current_mapping
                    else receiver_unmatched_streak.get(gt_id, 0) + 1
                    if gt_id in receiver_ever_matched
                    else 0
                )
                for gt_id in gt_ids
            }

            helpers = [r._asdict() for r in frame[frame.agent_id == 2].itertuples(index=False)]
            reference_messages: list[dict] = []
            for local_idx, row in enumerate(helpers):
                features = tracker.feature_for(row, codec.payload_bits / 1200.0)
                kld, ecd = gaussian_kld_ecd(tracker, row)
                payload = codec.encode(row)
                if len(payload) * 8 != codec.payload_bits:
                    raise AssertionError("Counterfactual packet is not the locked codec size.")
                message = codec.decode(payload)
                reference_messages.append(message)

                # Legacy position-utility label retained for a controlled target ablation.
                track, _ = tracker.nearest_track(message)
                key = (str(sequence), int(frame_id), str(row["source_object_id"]))
                target = truth_lookup.get(key)
                if target is None:
                    utility_position = 0.0
                else:
                    before_pos = (
                        10.0
                        if track is None
                        else float(np.linalg.norm(track.x[:2] - target[:2]))
                    )
                    hypothetical_pos = copy.deepcopy(tracker)
                    updated = hypothetical_pos.update_one(
                        message, external=True, allow_spawn=True
                    )
                    after_pos = (
                        float(np.linalg.norm(updated.x[:2] - target[:2]))
                        if updated is not None
                        else before_pos
                    )
                    utility_position = before_pos - after_pos

                hypothetical = copy.deepcopy(tracker)
                hypothetical.update_one(message, external=True, allow_spawn=True)
                after_snapshot = _evaluation_tracks(hypothetical.snapshot(), cfg)
                after, after_mapping = frame_tracking_components(
                    after_snapshot, gt_frame, previous_gt_to_track, cfg
                )
                source_object_id = str(row["source_object_id"])
                source_in_gt = source_object_id in gt_ids
                before_track_id = current_mapping.get(source_object_id)
                after_track_id = after_mapping.get(source_object_id)
                candidate_recovers_gt = bool(
                    source_in_gt
                    and before_track_id is None
                    and after_track_id is not None
                )
                candidate_is_occlusion_exit = bool(
                    candidate_recovers_gt
                    and source_object_id in receiver_ever_matched
                    and base_unmatched_streak.get(source_object_id, 0) > 0
                )
                rows.append(
                    {
                        "split": str(row["split"]),
                        "sequence_id": str(sequence),
                        "frame_id": int(frame_id),
                        "timestamp": str(row["timestamp"]),
                        "candidate_index": len(rows),
                        "frame_candidate_index": int(local_idx),
                        "source_object_id": source_object_id,
                        "sender_track_id": int(row["sender_track_id"]),
                        **features,
                        "kld_score": float(kld),
                        "ecd_score": float(ecd),
                        "n_gt": int(before["n_gt"]),
                        "gain_fn": float(before["fn"] - after["fn"]),
                        "gain_fp": float(before["fp"] - after["fp"]),
                        "gain_ids": float(before["ids"] - after["ids"]),
                        "gain_localization": float(
                            before["localization"] - after["localization"]
                        ),
                        "before_fn": int(before["fn"]),
                        "after_fn": int(after["fn"]),
                        "before_fp": int(before["fp"]),
                        "after_fp": int(after["fp"]),
                        "before_ids": int(before["ids"]),
                        "after_ids": int(after["ids"]),
                        "before_localization": float(before["localization"]),
                        "after_localization": float(after["localization"]),
                        "gt_object_present": int(source_in_gt),
                        "gt_matched_before": int(before_track_id is not None),
                        "gt_matched_after": int(after_track_id is not None),
                        "previous_track_id": previous_gt_to_track.get(
                            source_object_id
                        ),
                        "before_track_id": before_track_id,
                        "after_track_id": after_track_id,
                        "receiver_missed_streak_before": int(
                            base_unmatched_streak.get(source_object_id, 0)
                        ),
                        "candidate_recovers_gt": int(candidate_recovers_gt),
                        "candidate_is_occlusion_exit": int(
                            candidate_is_occlusion_exit
                        ),
                        "utility_position": float(utility_position),
                    }
                )
            # Candidate labels are independent one-step counterfactuals from the
            # same pre-decision receiver state.  Between frames, a fixed all-object
            # reference rollout supplies external-update history so the offline
            # feature distribution includes the receiver states used online.
            for message in reference_messages:
                tracker.update_one(message, external=True, allow_spawn=True)
            if reference_messages:
                reference_snapshot = _evaluation_tracks(tracker.snapshot(), cfg)
                _, reference_mapping = frame_tracking_components(
                    reference_snapshot, gt_frame, previous_gt_to_track, cfg
                )
                previous_gt_to_track = reference_mapping
            else:
                previous_gt_to_track = current_mapping
            known_gt_ids = receiver_ever_matched | gt_ids
            for gt_id in known_gt_ids:
                if gt_id in previous_gt_to_track:
                    receiver_ever_matched.add(gt_id)
                    receiver_unmatched_streak[gt_id] = 0
                elif gt_id in receiver_ever_matched:
                    receiver_unmatched_streak[gt_id] = (
                        receiver_unmatched_streak.get(gt_id, 0) + 1
                    )
    return pd.DataFrame(rows)


def counterfactual_event_tables(
    candidates: pd.DataFrame,
    max_examples_per_category: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build traceable, non-fabricated RQ1 event examples and coverage.

    Event categories are evaluated independently, so a recovery that also
    corrects identity is eligible for both categories instead of being hidden
    by first-match classification priority.
    """
    required = {
        "sequence_id",
        "frame_id",
        "frame_candidate_index",
        "utility_task",
        "gain_fn",
        "gain_fp",
        "gain_ids",
        "gain_localization",
        "candidate_recovers_gt",
        "candidate_is_occlusion_exit",
    }
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(
            f"Counterfactual event extraction is missing columns: {sorted(missing)}"
        )

    masks = {
        "track_recovery": candidates["candidate_recovers_gt"].astype(bool),
        "occlusion_exit": candidates["candidate_is_occlusion_exit"].astype(bool),
        "identity_risk_correction": candidates["gain_ids"].to_numpy(dtype=float) > 0.0,
        "localization_correction": candidates["gain_localization"].to_numpy(dtype=float) > 0.0,
        "harmful_update": candidates["utility_task"].to_numpy(dtype=float) < 0.0,
        "redundant_update": np.isclose(
            candidates["utility_task"].to_numpy(dtype=float), 0.0
        ),
    }
    coverage_rows = []
    example_tables = []
    for category, mask in masks.items():
        eligible = candidates.loc[mask].copy()
        coverage_rows.append(
            {
                "event_category": category,
                "n_eligible_candidates": int(len(eligible)),
                "has_representative_example": bool(len(eligible) > 0),
            }
        )
        if eligible.empty:
            continue
        eligible["event_category"] = category
        eligible["absolute_utility"] = eligible["utility_task"].abs()
        example_tables.append(
            eligible.sort_values("absolute_utility", ascending=False)
            .head(int(max_examples_per_category))
            .drop(columns="absolute_utility")
        )
    examples = (
        pd.concat(example_tables, ignore_index=True)
        if example_tables
        else pd.DataFrame(columns=[*candidates.columns, "event_category"])
    )
    coverage = pd.DataFrame(coverage_rows)
    return examples, coverage


def add_task_target(
    candidates: pd.DataFrame,
    weights: TaskUtilityWeights,
    beneficial_threshold: float = 0.0,
) -> pd.DataFrame:
    out = candidates.copy()
    out["utility_task"] = utility_from_gain_components(out, weights)
    out["beneficial_task"] = (
        out["utility_task"].to_numpy(dtype=float) > float(beneficial_threshold)
    ).astype(int)
    out["beneficial_position"] = (
        out["utility_position"].to_numpy(dtype=float) > 0.02
    ).astype(int)
    return out


def _safe_spearman(y: np.ndarray, score: np.ndarray) -> float | None:
    if len(y) < 3 or np.allclose(score, score[0]) or np.allclose(y, y[0]):
        return None
    value = spearmanr(y, score).statistic
    return None if value is None or not np.isfinite(value) else float(value)


def _safe_auroc(y_binary: np.ndarray, score: np.ndarray) -> float | None:
    if len(np.unique(y_binary)) != 2:
        return None
    return float(roc_auc_score(y_binary, score))


def fit_regressor(
    candidates: pd.DataFrame,
    cfg: dict,
    target_column: str,
    output: Path | None = None,
    feature_columns: list[str] | None = None,
    validation_target_column: str | None = None,
    beneficial_column: str | None = None,
) -> tuple[RandomForestRegressor, dict, pd.DataFrame]:
    features = list(feature_columns or TASK_UTILITY_FEATURE_COLUMNS)
    assert_no_policy_leakage(features)
    train = candidates[candidates.split == "train"]
    val = candidates[candidates.split == "val"]
    if train.empty or val.empty:
        raise ValueError("Task-utility training requires non-empty train and validation splits.")
    u = cfg["utility_model"]
    model = RandomForestRegressor(
        n_estimators=int(u["n_estimators"]),
        max_depth=int(u["max_depth"]),
        min_samples_leaf=min(int(u["min_samples_leaf"]), max(1, len(train) // 4)),
        random_state=int(cfg["seed"]),
        n_jobs=int(u.get("n_jobs", -1)),
    )
    model.fit(train[features], train[target_column])
    pred = model.predict(val[features])
    evaluation_target = validation_target_column or target_column
    y = val[evaluation_target].to_numpy(dtype=float)
    if beneficial_column is not None:
        labels = val[beneficial_column].to_numpy(dtype=int)
    else:
        labels = (y > 0.0).astype(int)
    report = {
        "target_column": target_column,
        "validation_target_column": evaluation_target,
        "validation_spearman": _safe_spearman(y, pred),
        "validation_auroc": _safe_auroc(labels, pred),
        "n_train": int(len(train)),
        "n_validation": int(len(val)),
        "features": features,
    }
    score_table = val[["sequence_id", "frame_id", "candidate_index"]].copy()
    score_table["target"] = y
    score_table["prediction"] = pred
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "features": features, "report": report}, output)
    return model, report, score_table


def validation_proxy_table(
    candidates: pd.DataFrame,
    task_model,
    legacy_model,
    weights: TaskUtilityWeights,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = add_task_target(candidates, weights)
    val = table[table.split == "val"].copy()
    if val.empty:
        raise ValueError("Validation proxy table requires a validation split.")
    y = val["utility_task"].to_numpy(dtype=float)
    beneficial = val["beneficial_task"].to_numpy(dtype=int)
    scores: dict[str, np.ndarray] = {
        "tu_predictor": task_model.predict(val[TASK_UTILITY_FEATURE_COLUMNS]),
        "legacy_position_predictor": legacy_model.predict(
            val[TASK_UTILITY_FEATURE_COLUMNS]
        ),
        "uncertainty": val["receiver_pos_std"].to_numpy(dtype=float),
        "innovation": val["innovation_norm"].to_numpy(dtype=float),
        "sender_confidence": val["candidate_confidence"].to_numpy(dtype=float),
        "kld": val["kld_score"].to_numpy(dtype=float),
        "ecd": val["ecd_score"].to_numpy(dtype=float),
    }
    rows = []
    score_rows = val[
        ["sequence_id", "frame_id", "candidate_index", "utility_task"]
    ].copy()
    for name, score in scores.items():
        rows.append(
            {
                "value_function": name,
                "spearman_vs_task_utility": _safe_spearman(y, score),
                "auroc_beneficial_task": _safe_auroc(beneficial, score),
                "n_candidates": int(len(val)),
            }
        )
        score_rows[name] = score
    return pd.DataFrame(rows), score_rows


def _diagnostic_match(
    tracks: list[dict], gt_rows: pd.DataFrame, threshold: float = 5.0
) -> tuple[float, int, int, int]:
    if gt_rows.empty:
        return 0.0, 0, len(tracks), 0
    if not tracks:
        return 0.0, 0, 0, len(gt_rows)
    a = np.array([[t["x"], t["y"]] for t in tracks])
    b = gt_rows[["x", "y"]].to_numpy()
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    invalid = 1e9
    gated = np.where(cost <= threshold, cost, invalid)
    ti, gi = linear_sum_assignment(gated)
    distances = [cost[i, j] for i, j in zip(ti, gi) if gated[i, j] < invalid]
    matched = len(distances)
    return (
        float(sum(d * d for d in distances)),
        matched,
        len(tracks) - matched,
        len(gt_rows) - matched,
    )


def _rank_score(
    policy: str,
    tracker: CVTracker,
    row: dict,
    features: dict,
    model,
    feature_columns: list[str],
    sequence: str,
    frame_id: int,
    local_idx: int,
    seed: int,
) -> float:
    if policy in {"tu_update", "legacy_position"}:
        return float(model.predict(pd.DataFrame([features])[feature_columns])[0])
    if policy == "uncertainty":
        return float(features["receiver_pos_std"])
    if policy == "innovation":
        return float(features["innovation_norm"])
    if policy == "confidence":
        return float(features["candidate_confidence"])
    if policy == "kld":
        return float(gaussian_kld_ecd(tracker, row)[0])
    if policy == "ecd":
        return float(gaussian_kld_ecd(tracker, row)[1])
    if policy == "random":
        return float(stable_score(sequence, frame_id, local_idx, "budget-random", seed=seed))
    if policy == "periodic":
        return float(1.0 - local_idx * 1e-12)
    raise ValueError(f"Unknown rank policy: {policy}")


def replay_budget_policy(
    policy: str,
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
    rate_bps: float | None,
    model=None,
    feature_columns: list[str] | None = None,
    collect_tracks: bool = True,
    collect_decisions: bool = False,
    policy_options: dict | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Sequential replay with a shared 208-bit token-bucket budget."""
    options = dict(policy_options or {})
    features_used = list(feature_columns or TASK_UTILITY_FEATURE_COLUMNS)
    assert_no_policy_leakage(features_used)
    packet_bits = int(codec.payload_bits)
    if packet_bits != 208:
        raise ValueError(f"Task-utility paper is locked to 208-bit packets, got {packet_bits}.")
    eval_gt = _evaluation_ground_truth(ground_truth, cfg)
    seed = int(cfg["seed"])
    frame_dt = float(cfg["dataset"]["frame_dt"])
    budget_cfg = cfg.get("task_utility", {}).get("token_bucket", {})
    capacity_packets = int(budget_cfg.get("capacity_packets", 4))
    initial_fraction = float(budget_cfg.get("initial_fraction", 0.0))
    positive_only = bool(options.get("positive_only", policy in {"tu_update", "legacy_position"}))

    total_bits = sent = delivered = total_candidates = frames = 0
    sq = 0.0
    matched = fp = fn = 0
    selected_score_sum = delivered_score_sum = 0.0
    track_rows: list[dict] = []
    decision_rows: list[dict] = []
    sequences = sorted(
        set(observations["sequence_id"].astype(str))
        | set(eval_gt["sequence_id"].astype(str))
    )
    for sequence in sequences:
        seq_obs = observations[observations.sequence_id.astype(str) == sequence]
        seq_gt = eval_gt[eval_gt.sequence_id.astype(str) == sequence]
        tracker = make_tracker(cfg)
        bucket = None
        if policy not in {"receiver_only", "all_object"}:
            if rate_bps is None:
                raise ValueError(f"Policy {policy} requires rate_bps")
            bucket = TokenBucket(
                rate_bps=float(rate_bps),
                frame_dt=frame_dt,
                capacity_bits=capacity_packets * packet_bits,
                packet_bits=packet_bits,
                initial_fraction=initial_fraction,
            )
        frame_ids = sorted(
            set(seq_obs["frame_id"].astype(int)) | set(seq_gt["frame_id"].astype(int))
        )
        for frame_id in frame_ids:
            frames += 1
            frame = seq_obs[seq_obs.frame_id == frame_id]
            tracker.predict()
            ego = [r._asdict() for r in frame[frame.agent_id == 1].itertuples(index=False)]
            tracker.update_batch(ego, external=False)
            helpers = [r._asdict() for r in frame[frame.agent_id == 2].itertuples(index=False)]
            total_candidates += len(helpers)

            selected: list[tuple[int, dict, float]] = []
            if policy == "all_object":
                selected = [(idx, row, 1.0) for idx, row in enumerate(helpers)]
            elif policy == "receiver_only":
                selected = []
            else:
                assert bucket is not None
                bucket.replenish()
                k = min(bucket.available_packets(), len(helpers))
                scored = []
                for local_idx, row in enumerate(helpers):
                    feat = tracker.feature_for(row, packet_bits / 1200.0)
                    score = _rank_score(
                        policy,
                        tracker,
                        row,
                        feat,
                        model,
                        features_used,
                        str(sequence),
                        int(frame_id),
                        int(local_idx),
                        seed,
                    )
                    if (not positive_only) or score > 0.0:
                        scored.append((local_idx, row, score))
                scored.sort(key=lambda item: (-item[2], item[0]))
                selected = scored[:k]
                bucket.consume(len(selected))

            selected_indices = {item[0] for item in selected}
            selected_details: dict[int, tuple[float, int]] = {}
            for local_idx, row, score in selected:
                payload = codec.encode(row)
                if len(payload) * 8 != packet_bits:
                    raise AssertionError("Serialized object packet is not 208 bits.")
                sent += 1
                total_bits += packet_bits
                selected_score_sum += float(score)
                arrives = (
                    float(row["delivery_u"]) > float(row["p_loss"])
                    and float(row["delay_ms"]) <= float(cfg["channel"]["message_deadline_ms"])
                )
                selected_details[int(local_idx)] = (float(score), int(arrives))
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
                    delivered_score_sum += float(score)
            if collect_decisions:
                for local_idx, row in enumerate(helpers):
                    decision_rows.append(
                        {
                            "policy": policy,
                            "rate_bps_target": rate_bps,
                            "sequence_id": str(sequence),
                            "frame_id": int(frame_id),
                            "frame_candidate_index": int(local_idx),
                            "selected": int(local_idx in selected_indices),
                            "delivered": int(selected_details.get(int(local_idx), (0.0, 0))[1]),
                            "selection_score": float(selected_details.get(int(local_idx), (float("nan"), 0))[0]),
                        }
                    )

            gt_frame = seq_gt[seq_gt.frame_id == frame_id]
            snapshot = tracker.snapshot()
            if collect_tracks:
                timestamp = (
                    str(gt_frame.iloc[0]["timestamp"])
                    if not gt_frame.empty
                    else (str(frame.iloc[0]["timestamp"]) if not frame.empty else str(frame_id))
                )
                for track in snapshot:
                    track_rows.append(
                        {
                            "policy": policy,
                            "rate_bps_target": rate_bps,
                            "sequence_id": str(sequence),
                            "frame_id": int(frame_id),
                            "timestamp": timestamp,
                            **track,
                        }
                    )
            diagnostic = _evaluation_tracks(snapshot, cfg)
            f_sq, f_m, f_fp, f_fn = _diagnostic_match(diagnostic, gt_frame)
            sq += f_sq
            matched += f_m
            fp += f_fp
            fn += f_fn

    duration = frames * frame_dt
    rmse = float(np.sqrt(sq / max(matched, 1)))
    result = {
        "policy": policy,
        "rate_bps_target": rate_bps,
        "rmse_position_m": rmse,
        "recall": matched / max(matched + fn, 1),
        "precision": matched / max(matched + fp, 1),
        "quality_score": matched / max(matched + fn, 1) - 0.05 * rmse,
        "bits_total": int(total_bits),
        "bitrate_bps": total_bits / max(duration, 1e-12),
        "send_rate": sent / max(total_candidates, 1),
        "delivery_rate": delivered / max(sent, 1),
        "n_frames": int(frames),
        "n_candidates": int(total_candidates),
        "n_sent": int(sent),
        "n_delivered": int(delivered),
        "selected_score_sum": float(selected_score_sum),
        "delivered_score_sum": float(delivered_score_sum),
        "packet_bits": int(packet_bits),
    }
    return result, pd.DataFrame(track_rows), pd.DataFrame(decision_rows)


def dataframe_signature(*tables: pd.DataFrame, cfg: dict) -> str:
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8"))
    digest.update(b"task-utility-v2u-v1")
    for table in tables:
        hashed = pd.util.hash_pandas_object(table, index=True).to_numpy(dtype=np.uint64)
        digest.update(hashed.tobytes())
    return digest.hexdigest()
