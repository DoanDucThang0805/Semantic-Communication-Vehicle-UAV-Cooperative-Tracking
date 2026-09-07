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
    task_loss,
    utility_from_gain_components,
)
from .tracker import CVTracker, frame_context_features
from .temporal_features import temporal_features




def codec_roundtrip_candidate(codec: ObjectSemanticCodec, row: dict) -> dict:
    """Return the exact 208-bit-decoded state used by the receiver.

    Offline counterfactual labels must evaluate the same state that would be
    reconstructed after serialization.  Metadata that is not part of the
    payload is copied only for channel replay/offline bookkeeping and never
    changes the decoded kinematic state.
    """
    payload = codec.encode(row)
    if len(payload) * 8 != int(codec.payload_bits):
        raise AssertionError("Semantic packet bit accounting mismatch.")
    decoded = codec.decode(payload)
    for key in (
        "snr_db", "p_loss", "delay_ms", "agent_distance_m", "delivery_u",
        "source_object_id", "split", "sequence_id", "frame_id", "timestamp",
    ):
        if key in row:
            decoded[key] = row[key]
    return decoded


def apply_external_updates(tracker: CVTracker, rows: list[dict], cfg: dict) -> None:
    """Apply same-timestamp remote objects with a locked receiver association rule."""
    if not rows:
        return
    mode = str(cfg.get("tracker", {}).get("external_update_mode", "batch_hungarian"))
    if mode == "batch_hungarian":
        tracker.update_batch(rows, external=True)
        return
    if mode == "sequential_nearest":
        for row in rows:
            tracker.update_one(row, external=True, allow_spawn=True)
        return
    raise ValueError(f"Unknown tracker.external_update_mode: {mode}")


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

            helpers = [r._asdict() for r in frame[frame.agent_id == 2].itertuples(index=False)]
            for local_idx, row in enumerate(helpers):
                features = tracker.feature_for(row, codec.payload_bits / 1200.0)
                kld, ecd = gaussian_kld_ecd(tracker, row)
                decoded_row = codec_roundtrip_candidate(codec, row)

                # Legacy position-utility label retained for a controlled target ablation.
                track, _ = tracker.nearest_track(row)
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
                    updated = hypothetical_pos.update_one(decoded_row, external=True, allow_spawn=True)
                    after_pos = (
                        float(np.linalg.norm(updated.x[:2] - target[:2]))
                        if updated is not None
                        else before_pos
                    )
                    utility_position = before_pos - after_pos

                hypothetical = copy.deepcopy(tracker)
                hypothetical.update_one(decoded_row, external=True, allow_spawn=True)
                after_snapshot = _evaluation_tracks(hypothetical.snapshot(), cfg)
                after, _ = frame_tracking_components(
                    after_snapshot, gt_frame, previous_gt_to_track, cfg
                )
                rows.append(
                    {
                        "split": str(row["split"]),
                        "sequence_id": str(sequence),
                        "frame_id": int(frame_id),
                        "timestamp": str(row["timestamp"]),
                        "candidate_index": len(rows),
                        "frame_candidate_index": int(local_idx),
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
                        "utility_position": float(utility_position),
                    }
                )
            # Candidate labels are independent one-step counterfactuals.  The
            # historical receiver state remains vehicle-only while labels are built.
            previous_gt_to_track = current_mapping
    return pd.DataFrame(rows)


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
    if policy in {"tu_update", "legacy_position", "temporal_tu"}:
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
    positive_only = bool(options.get("positive_only", policy in {"tu_update", "legacy_position", "temporal_tu"}))
    frozen = options.get("fixed_decisions")
    frozen_by_frame = {}
    if frozen is not None:
        keys = ["sequence_id", "frame_id", "frame_candidate_index"]
        if frozen.duplicated(keys).any():
            raise ValueError("Duplicate candidate keys in fixed channel decisions.")
        chosen = frozen[frozen.selected == 1]
        if not np.isfinite(chosen.selection_score.to_numpy(float)).all():
            raise ValueError("Fixed selection scores must be finite.")
        for (seq, fid), group in chosen.groupby(["sequence_id", "frame_id"]):
            frozen_by_frame[(str(seq), int(fid))] = [
                (int(r.frame_candidate_index), float(r.selection_score))
                for r in group.itertuples(index=False)
            ]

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
            elif frozen is not None:
                # T6 reuses the exact clean-channel update set. Loss changes
                # receiver states but must not cause policy reselection here.
                bucket.replenish()
                chosen_frame = frozen_by_frame.pop((str(sequence), int(frame_id)), [])
                if len(chosen_frame) > bucket.available_packets():
                    raise ValueError("Fixed decisions violate the token bucket.")
                for idx, score in chosen_frame:
                    if idx < 0 or idx >= len(helpers):
                        raise ValueError("Fixed decision references a missing candidate.")
                    selected.append((idx, helpers[idx], score))
                bucket.consume(len(selected))
            else:
                assert bucket is not None
                bucket.replenish()
                k = min(bucket.available_packets(), len(helpers))
                scored = []
                temporal_scores = None
                if policy == "temporal_tu" and helpers:
                    # No receiver update occurs while scoring this batch.
                    # One prediction call preserves scores and avoids spawning
                    # a sklearn/joblib task pool for every object separately.
                    batch = [temporal_features(
                        tracker, codec_roundtrip_candidate(codec, r), helpers, packet_bits
                    ) for r in helpers]
                    temporal_scores = model.predict(pd.DataFrame(batch)[features_used])
                for local_idx, row in enumerate(helpers):
                    if temporal_scores is not None:
                        score = float(temporal_scores[local_idx])
                        if (not positive_only) or score > 0.0:
                            scored.append((local_idx, row, score))
                        continue
                    feat = tracker.feature_for(row, packet_bits / 1200.0)
                    feat.update(frame_context_features(row, helpers))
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
            delivered_rows: list[dict] = []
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
                    decoded = codec_roundtrip_candidate(codec, row)
                    delivered_rows.append(decoded)
                    delivered += 1
                    delivered_score_sum += float(score)
            apply_external_updates(tracker, delivered_rows, cfg)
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
    if frozen_by_frame:
        raise ValueError("Fixed decisions reference frames absent from the replay.")
    return result, pd.DataFrame(track_rows), pd.DataFrame(decision_rows)


def dataframe_signature(*tables: pd.DataFrame, cfg: dict) -> str:
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8"))
    digest.update(b"task-utility-v2u-v1")
    for table in tables:
        hashed = pd.util.hash_pandas_object(table, index=True).to_numpy(dtype=np.uint64)
        digest.update(hashed.tobytes())
    return digest.hexdigest()



def replay_oracle_task_policy(
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
    rate_bps: float,
    weights: TaskUtilityWeights,
    collect_tracks: bool = True,
    collect_decisions: bool = True,
    positive_only: bool = True,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Diagnostic upper bound using ground-truth counterfactual task utility.

    This policy is intentionally *not deployable*.  At each frame it evaluates
    each UAV candidate against the current receiver tracker state using the
    same tracking surrogate used by the paper.  The score is therefore an
    oracle of the *target definition*, not an online feature-based predictor.

    The function exists only to separate two failure modes:
      1) the task-utility target itself is not useful for downstream tracking;
      2) the target is useful, but the learned predictor/scheduler cannot rank it.

    Ground truth never enters a transmitted payload.  Results from this
    function must be labelled diagnostic/oracle and must not be reported as a
    deployable communication policy.
    """
    packet_bits = int(codec.payload_bits)
    if packet_bits != 208:
        raise ValueError(
            f"D1 diagnostic is locked to the 208-bit object packet, got {packet_bits}."
        )
    eval_gt = _evaluation_ground_truth(ground_truth, cfg)
    frame_dt = float(cfg["dataset"]["frame_dt"])
    budget_cfg = cfg.get("task_utility", {}).get("token_bucket", {})
    capacity_packets = int(budget_cfg.get("capacity_packets", 4))
    initial_fraction = float(budget_cfg.get("initial_fraction", 0.0))

    total_bits = sent = delivered = total_candidates = frames = 0
    oracle_positive = oracle_nonpositive = 0
    selected_score_sum = delivered_score_sum = 0.0
    sq = 0.0
    matched = fp = fn = 0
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
        bucket = TokenBucket(
            rate_bps=float(rate_bps),
            frame_dt=frame_dt,
            capacity_bits=capacity_packets * packet_bits,
            packet_bits=packet_bits,
            initial_fraction=initial_fraction,
        )
        previous_gt_to_track: dict[str, int] = {}
        frame_ids = sorted(
            set(seq_obs["frame_id"].astype(int)) | set(seq_gt["frame_id"].astype(int))
        )
        for frame_id in frame_ids:
            frames += 1
            frame = seq_obs[seq_obs.frame_id == frame_id]
            gt_frame = seq_gt[seq_gt.frame_id == frame_id]
            tracker.predict()
            ego = [r._asdict() for r in frame[frame.agent_id == 1].itertuples(index=False)]
            tracker.update_batch(ego, external=False)
            helpers = [r._asdict() for r in frame[frame.agent_id == 2].itertuples(index=False)]
            total_candidates += len(helpers)

            base_snapshot = _evaluation_tracks(tracker.snapshot(), cfg)
            before_components, _ = frame_tracking_components(
                base_snapshot, gt_frame, previous_gt_to_track, cfg
            )
            before_loss = task_loss(before_components, weights)

            scored: list[tuple[int, dict, float]] = []
            all_scores: dict[int, float] = {}
            for local_idx, row in enumerate(helpers):
                decoded_row = codec_roundtrip_candidate(codec, row)
                hypothetical = copy.deepcopy(tracker)
                hypothetical.update_one(decoded_row, external=True, allow_spawn=True)
                after_snapshot = _evaluation_tracks(hypothetical.snapshot(), cfg)
                after_components, _ = frame_tracking_components(
                    after_snapshot, gt_frame, previous_gt_to_track, cfg
                )
                score = float(before_loss - task_loss(after_components, weights))
                all_scores[int(local_idx)] = score
                if score > 0.0:
                    oracle_positive += 1
                else:
                    oracle_nonpositive += 1
                if (not positive_only) or score > 0.0:
                    scored.append((local_idx, row, score))

            bucket.replenish()
            k = min(bucket.available_packets(), len(helpers))
            scored.sort(key=lambda item: (-item[2], item[0]))
            selected = scored[:k]
            bucket.consume(len(selected))

            selected_indices = {int(item[0]) for item in selected}
            selected_details: dict[int, tuple[float, int]] = {}
            delivered_rows: list[dict] = []
            for local_idx, row, score in selected:
                payload = codec.encode(row)
                if len(payload) * 8 != packet_bits:
                    raise AssertionError("Serialized object packet is not 208 bits.")
                sent += 1
                total_bits += packet_bits
                selected_score_sum += float(score)
                arrives = (
                    float(row["delivery_u"]) > float(row["p_loss"])
                    and float(row["delay_ms"])
                    <= float(cfg["channel"]["message_deadline_ms"])
                )
                selected_details[int(local_idx)] = (float(score), int(arrives))
                if arrives:
                    delivered_rows.append(codec_roundtrip_candidate(codec, row))
                    delivered += 1
                    delivered_score_sum += float(score)
            apply_external_updates(tracker, delivered_rows, cfg)

            if collect_decisions:
                for local_idx, _row in enumerate(helpers):
                    decision_rows.append(
                        {
                            "policy": "d1_oracle_task",
                            "diagnostic_only": True,
                            "uses_ground_truth_online": True,
                            "rate_bps_target": float(rate_bps),
                            "sequence_id": str(sequence),
                            "frame_id": int(frame_id),
                            "frame_candidate_index": int(local_idx),
                            "selected": int(local_idx in selected_indices),
                            "delivered": int(
                                selected_details.get(int(local_idx), (0.0, 0))[1]
                            ),
                            "selection_score": float(all_scores.get(int(local_idx), np.nan)),
                            "oracle_utility": float(all_scores.get(int(local_idx), np.nan)),
                            "oracle_positive": int(all_scores.get(int(local_idx), 0.0) > 0.0),
                        }
                    )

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
                            "policy": "d1_oracle_task",
                            "diagnostic_only": True,
                            "rate_bps_target": float(rate_bps),
                            "sequence_id": str(sequence),
                            "frame_id": int(frame_id),
                            "timestamp": timestamp,
                            **track,
                        }
                    )

            # The next-frame identity state follows the *actual* oracle replay,
            # not the receiver-only state used in the original CP2 label builder.
            diagnostic = _evaluation_tracks(snapshot, cfg)
            _final_components, final_mapping = frame_tracking_components(
                diagnostic, gt_frame, previous_gt_to_track, cfg
            )
            previous_gt_to_track = final_mapping
            f_sq, f_m, f_fp, f_fn = _diagnostic_match(diagnostic, gt_frame)
            sq += f_sq
            matched += f_m
            fp += f_fp
            fn += f_fn

    duration = frames * frame_dt
    rmse = float(np.sqrt(sq / max(matched, 1)))
    result = {
        "policy": "d1_oracle_task",
        "diagnostic_only": True,
        "uses_ground_truth_online": True,
        "positive_only": bool(positive_only),
        "rate_bps_target": float(rate_bps),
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
        "n_oracle_positive": int(oracle_positive),
        "n_oracle_nonpositive": int(oracle_nonpositive),
        "oracle_positive_fraction": oracle_positive / max(total_candidates, 1),
        "selected_score_sum": float(selected_score_sum),
        "delivered_score_sum": float(delivered_score_sum),
        "packet_bits": int(packet_bits),
    }
    return result, pd.DataFrame(track_rows), pd.DataFrame(decision_rows)
