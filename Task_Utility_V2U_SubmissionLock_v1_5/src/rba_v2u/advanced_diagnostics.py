from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .codec import ObjectSemanticCodec
from .experiment import _evaluation_ground_truth, _evaluation_tracks
from .task_experiment import (
    _diagnostic_match,
    apply_external_updates,
    codec_roundtrip_candidate,
    make_tracker,
)
from .task_utility import (
    TaskUtilityWeights,
    TokenBucket,
    frame_tracking_components,
    task_loss,
)


def _arrives(row: dict, cfg: dict) -> bool:
    return (
        float(row["delivery_u"]) > float(row["p_loss"])
        and float(row["delay_ms"]) <= float(cfg["channel"]["message_deadline_ms"])
    )


def _summary(
    policy: str,
    rate_bps: float,
    frame_dt: float,
    packet_bits: int,
    total_bits: int,
    sent: int,
    delivered: int,
    total_candidates: int,
    frames: int,
    sq: float,
    matched: int,
    fp: int,
    fn: int,
    extra: dict | None = None,
) -> dict:
    duration = max(frames * frame_dt, 1e-12)
    rmse = float(np.sqrt(sq / max(matched, 1)))
    return {
        "policy": policy,
        "diagnostic_only": True,
        "uses_ground_truth_online": True,
        "rate_bps_target": float(rate_bps),
        "rmse_position_m": rmse,
        "recall": matched / max(matched + fn, 1),
        "precision": matched / max(matched + fp, 1),
        "quality_score": matched / max(matched + fn, 1) - 0.05 * rmse,
        "bits_total": int(total_bits),
        "bitrate_bps": total_bits / duration,
        "send_rate": sent / max(total_candidates, 1),
        "delivery_rate": delivered / max(sent, 1),
        "n_frames": int(frames),
        "n_candidates": int(total_candidates),
        "n_sent": int(sent),
        "n_delivered": int(delivered),
        "packet_bits": int(packet_bits),
        **(extra or {}),
    }


def replay_sequential_set_oracle(
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
    rate_bps: float,
    weights: TaskUtilityWeights,
    positive_only: bool = True,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """D3: greedy set-aware oracle under the exact 208-bit receiver pipeline.

    The marginal score of every remaining candidate is recomputed after each
    selected candidate.  Each candidate set is applied with the same receiver
    batch-Hungarian association rule used by the replay.  Ground truth is used
    only to evaluate the offline frame loss, so D3 is diagnostic and not deployable.
    """
    packet_bits = int(codec.payload_bits)
    if packet_bits != 208:
        raise ValueError("D3 is locked to the 208-bit object packet.")
    eval_gt = _evaluation_ground_truth(ground_truth, cfg)
    frame_dt = float(cfg["dataset"]["frame_dt"])
    budget_cfg = cfg.get("task_utility", {}).get("token_bucket", {})
    capacity_packets = int(budget_cfg.get("capacity_packets", 4))
    initial_fraction = float(budget_cfg.get("initial_fraction", 0.0))

    total_bits = sent = delivered = total_candidates = frames = 0
    sq = 0.0
    matched = fp = fn = 0
    set_interaction_events = 0
    track_rows: list[dict] = []
    decision_rows: list[dict] = []

    sequences = sorted(set(observations.sequence_id.astype(str)) | set(eval_gt.sequence_id.astype(str)))
    for sequence in sequences:
        seq_obs = observations[observations.sequence_id.astype(str) == sequence]
        seq_gt = eval_gt[eval_gt.sequence_id.astype(str) == sequence]
        tracker = make_tracker(cfg)
        bucket = TokenBucket(
            rate_bps=float(rate_bps), frame_dt=frame_dt,
            capacity_bits=capacity_packets * packet_bits,
            packet_bits=packet_bits, initial_fraction=initial_fraction,
        )
        previous_gt_to_track: dict[str, int] = {}
        frame_ids = sorted(set(seq_obs.frame_id.astype(int)) | set(seq_gt.frame_id.astype(int)))
        for frame_id in frame_ids:
            frames += 1
            frame = seq_obs[seq_obs.frame_id == frame_id]
            gt_frame = seq_gt[seq_gt.frame_id == frame_id]
            tracker.predict()
            ego = [r._asdict() for r in frame[frame.agent_id == 1].itertuples(index=False)]
            tracker.update_batch(ego, external=False)
            helpers = [r._asdict() for r in frame[frame.agent_id == 2].itertuples(index=False)]
            total_candidates += len(helpers)

            bucket.replenish()
            k = min(bucket.available_packets(), len(helpers))
            base_snapshot = _evaluation_tracks(tracker.snapshot(), cfg)
            base_components, _ = frame_tracking_components(
                base_snapshot, gt_frame, previous_gt_to_track, cfg
            )
            current_loss = task_loss(base_components, weights)
            selected_indices: list[int] = []
            selected_decoded: list[dict] = []
            marginal_at_selection: dict[int, float] = {}
            initial_marginal: dict[int, float] = {}
            remaining = set(range(len(helpers)))

            while len(selected_indices) < k and remaining:
                candidates = []
                for local_idx in sorted(remaining):
                    trial_rows = selected_decoded + [codec_roundtrip_candidate(codec, helpers[local_idx])]
                    hypothetical = copy.deepcopy(tracker)
                    apply_external_updates(hypothetical, trial_rows, cfg)
                    trial_snapshot = _evaluation_tracks(hypothetical.snapshot(), cfg)
                    trial_components, _ = frame_tracking_components(
                        trial_snapshot, gt_frame, previous_gt_to_track, cfg
                    )
                    trial_loss = task_loss(trial_components, weights)
                    marginal = float(current_loss - trial_loss)
                    candidates.append((marginal, local_idx, trial_loss))
                    if not selected_indices:
                        initial_marginal[int(local_idx)] = marginal
                candidates.sort(key=lambda x: (-x[0], x[1]))
                best_marginal, best_idx, best_loss = candidates[0]
                if positive_only and best_marginal <= 0.0:
                    break
                if selected_indices:
                    set_interaction_events += 1
                selected_indices.append(int(best_idx))
                selected_decoded.append(codec_roundtrip_candidate(codec, helpers[best_idx]))
                marginal_at_selection[int(best_idx)] = float(best_marginal)
                current_loss = float(best_loss)
                remaining.remove(best_idx)

            bucket.consume(len(selected_indices))
            delivered_rows = []
            for rank, local_idx in enumerate(selected_indices):
                row = helpers[local_idx]
                sent += 1
                total_bits += packet_bits
                arrives = _arrives(row, cfg)
                if arrives:
                    delivered += 1
                    delivered_rows.append(codec_roundtrip_candidate(codec, row))
                decision_rows.append(
                    {
                        "policy": "d3_sequential_set_oracle",
                        "diagnostic_only": True,
                        "uses_ground_truth_online": True,
                        "sequence_id": str(sequence),
                        "frame_id": int(frame_id),
                        "frame_candidate_index": int(local_idx),
                        "selection_rank": int(rank),
                        "selected": 1,
                        "delivered": int(arrives),
                        "initial_marginal_utility": float(initial_marginal.get(local_idx, np.nan)),
                        "marginal_utility_at_selection": float(marginal_at_selection[local_idx]),
                        "marginal_change_from_initial": float(
                            marginal_at_selection[local_idx] - initial_marginal.get(local_idx, marginal_at_selection[local_idx])
                        ),
                        "rate_bps_target": float(rate_bps),
                    }
                )
            apply_external_updates(tracker, delivered_rows, cfg)

            selected_set = set(selected_indices)
            for local_idx in sorted(remaining):
                decision_rows.append(
                    {
                        "policy": "d3_sequential_set_oracle",
                        "diagnostic_only": True,
                        "uses_ground_truth_online": True,
                        "sequence_id": str(sequence),
                        "frame_id": int(frame_id),
                        "frame_candidate_index": int(local_idx),
                        "selection_rank": -1,
                        "selected": int(local_idx in selected_set),
                        "delivered": 0,
                        "initial_marginal_utility": float(initial_marginal.get(local_idx, np.nan)),
                        "marginal_utility_at_selection": np.nan,
                        "marginal_change_from_initial": np.nan,
                        "rate_bps_target": float(rate_bps),
                    }
                )

            snapshot = tracker.snapshot()
            timestamp = (
                str(gt_frame.iloc[0]["timestamp"])
                if not gt_frame.empty else (str(frame.iloc[0]["timestamp"]) if not frame.empty else str(frame_id))
            )
            for track in snapshot:
                track_rows.append(
                    {
                        "policy": "d3_sequential_set_oracle",
                        "diagnostic_only": True,
                        "rate_bps_target": float(rate_bps),
                        "sequence_id": str(sequence),
                        "frame_id": int(frame_id),
                        "timestamp": timestamp,
                        **track,
                    }
                )
            diagnostic = _evaluation_tracks(snapshot, cfg)
            _components, final_mapping = frame_tracking_components(
                diagnostic, gt_frame, previous_gt_to_track, cfg
            )
            previous_gt_to_track = final_mapping
            f_sq, f_m, f_fp, f_fn = _diagnostic_match(diagnostic, gt_frame)
            sq += f_sq; matched += f_m; fp += f_fp; fn += f_fn

    result = _summary(
        "d3_sequential_set_oracle", rate_bps, frame_dt, packet_bits,
        total_bits, sent, delivered, total_candidates, frames, sq, matched, fp, fn,
        {"positive_only": bool(positive_only), "set_interaction_steps": int(set_interaction_events)},
    )
    return result, pd.DataFrame(track_rows), pd.DataFrame(decision_rows)


def _temporal_candidate_utility(
    tracker,
    row: dict,
    sequence_obs: pd.DataFrame,
    sequence_gt: pd.DataFrame,
    frame_ids: list[int],
    frame_pos: int,
    previous_mapping: dict[str, int],
    cfg: dict,
    codec: ObjectSemanticCodec,
    weights: TaskUtilityWeights,
    horizon_frames: int,
    gamma: float,
) -> float:
    base = copy.deepcopy(tracker)
    with_update = copy.deepcopy(tracker)
    apply_external_updates(with_update, [codec_roundtrip_candidate(codec, row)], cfg)
    map_base = dict(previous_mapping)
    map_update = dict(previous_mapping)
    total = 0.0

    max_pos = min(len(frame_ids), frame_pos + max(1, int(horizon_frames)))
    for pos in range(frame_pos, max_pos):
        fid = frame_ids[pos]
        if pos > frame_pos:
            base.predict(); with_update.predict()
            future = sequence_obs[sequence_obs.frame_id == fid]
            ego = [r._asdict() for r in future[future.agent_id == 1].itertuples(index=False)]
            base.update_batch(ego, external=False)
            with_update.update_batch(ego, external=False)
        gt_frame = sequence_gt[sequence_gt.frame_id == fid]
        base_snapshot = _evaluation_tracks(base.snapshot(), cfg)
        update_snapshot = _evaluation_tracks(with_update.snapshot(), cfg)
        base_comp, next_base = frame_tracking_components(base_snapshot, gt_frame, map_base, cfg)
        update_comp, next_update = frame_tracking_components(update_snapshot, gt_frame, map_update, cfg)
        step = task_loss(base_comp, weights) - task_loss(update_comp, weights)
        total += (float(gamma) ** (pos - frame_pos)) * float(step)
        map_base = next_base
        map_update = next_update
    return float(total)


def replay_temporal_oracle(
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
    rate_bps: float,
    weights: TaskUtilityWeights,
    horizon_frames: int = 5,
    gamma: float = 0.9,
    positive_only: bool = True,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """D4: individual candidate oracle using discounted future tracking loss.

    Future branches receive the same ego observations and no future UAV updates;
    thus D4 isolates the downstream consequence of the current semantic packet.
    Ground truth is used online only for this diagnostic target audit.
    """
    packet_bits = int(codec.payload_bits)
    if packet_bits != 208:
        raise ValueError("D4 is locked to the 208-bit object packet.")
    if horizon_frames < 1 or not 0.0 < gamma <= 1.0:
        raise ValueError("Invalid temporal diagnostic parameters.")
    eval_gt = _evaluation_ground_truth(ground_truth, cfg)
    frame_dt = float(cfg["dataset"]["frame_dt"])
    budget_cfg = cfg.get("task_utility", {}).get("token_bucket", {})
    capacity_packets = int(budget_cfg.get("capacity_packets", 4))
    initial_fraction = float(budget_cfg.get("initial_fraction", 0.0))

    total_bits = sent = delivered = total_candidates = frames = 0
    sq = 0.0
    matched = fp = fn = 0
    track_rows: list[dict] = []
    decision_rows: list[dict] = []

    sequences = sorted(set(observations.sequence_id.astype(str)) | set(eval_gt.sequence_id.astype(str)))
    for sequence in sequences:
        seq_obs = observations[observations.sequence_id.astype(str) == sequence]
        seq_gt = eval_gt[eval_gt.sequence_id.astype(str) == sequence]
        tracker = make_tracker(cfg)
        bucket = TokenBucket(
            rate_bps=float(rate_bps), frame_dt=frame_dt,
            capacity_bits=capacity_packets * packet_bits,
            packet_bits=packet_bits, initial_fraction=initial_fraction,
        )
        previous_gt_to_track: dict[str, int] = {}
        frame_ids = sorted(set(seq_obs.frame_id.astype(int)) | set(seq_gt.frame_id.astype(int)))
        for frame_pos, frame_id in enumerate(frame_ids):
            frames += 1
            frame = seq_obs[seq_obs.frame_id == frame_id]
            gt_frame = seq_gt[seq_gt.frame_id == frame_id]
            tracker.predict()
            ego = [r._asdict() for r in frame[frame.agent_id == 1].itertuples(index=False)]
            tracker.update_batch(ego, external=False)
            helpers = [r._asdict() for r in frame[frame.agent_id == 2].itertuples(index=False)]
            total_candidates += len(helpers)

            scored = []
            all_scores: dict[int, float] = {}
            for local_idx, row in enumerate(helpers):
                score = _temporal_candidate_utility(
                    tracker, row, seq_obs, seq_gt, frame_ids, frame_pos,
                    previous_gt_to_track, cfg, codec, weights,
                    horizon_frames=horizon_frames, gamma=gamma,
                )
                all_scores[int(local_idx)] = float(score)
                if (not positive_only) or score > 0.0:
                    scored.append((local_idx, row, score))

            bucket.replenish()
            k = min(bucket.available_packets(), len(helpers))
            scored.sort(key=lambda x: (-x[2], x[0]))
            selected = scored[:k]
            bucket.consume(len(selected))
            selected_indices = {int(x[0]) for x in selected}
            delivered_rows = []
            selected_details = {}
            for rank, (local_idx, row, score) in enumerate(selected):
                sent += 1; total_bits += packet_bits
                arrives = _arrives(row, cfg)
                selected_details[int(local_idx)] = (float(score), int(arrives), int(rank))
                if arrives:
                    delivered += 1
                    delivered_rows.append(codec_roundtrip_candidate(codec, row))
            apply_external_updates(tracker, delivered_rows, cfg)

            for local_idx, row in enumerate(helpers):
                detail = selected_details.get(local_idx)
                decision_rows.append(
                    {
                        "policy": "d4_temporal_oracle",
                        "diagnostic_only": True,
                        "uses_ground_truth_online": True,
                        "sequence_id": str(sequence),
                        "frame_id": int(frame_id),
                        "frame_candidate_index": int(local_idx),
                        "selected": int(local_idx in selected_indices),
                        "delivered": 0 if detail is None else int(detail[1]),
                        "selection_rank": -1 if detail is None else int(detail[2]),
                        "temporal_utility": float(all_scores.get(local_idx, np.nan)),
                        "horizon_frames": int(horizon_frames),
                        "gamma": float(gamma),
                        "rate_bps_target": float(rate_bps),
                    }
                )

            snapshot = tracker.snapshot()
            timestamp = (
                str(gt_frame.iloc[0]["timestamp"])
                if not gt_frame.empty else (str(frame.iloc[0]["timestamp"]) if not frame.empty else str(frame_id))
            )
            for track in snapshot:
                track_rows.append(
                    {
                        "policy": "d4_temporal_oracle",
                        "diagnostic_only": True,
                        "rate_bps_target": float(rate_bps),
                        "sequence_id": str(sequence),
                        "frame_id": int(frame_id),
                        "timestamp": timestamp,
                        **track,
                    }
                )
            diagnostic = _evaluation_tracks(snapshot, cfg)
            _components, final_mapping = frame_tracking_components(
                diagnostic, gt_frame, previous_gt_to_track, cfg
            )
            previous_gt_to_track = final_mapping
            f_sq, f_m, f_fp, f_fn = _diagnostic_match(diagnostic, gt_frame)
            sq += f_sq; matched += f_m; fp += f_fp; fn += f_fn

    result = _summary(
        "d4_temporal_oracle", rate_bps, frame_dt, packet_bits,
        total_bits, sent, delivered, total_candidates, frames, sq, matched, fp, fn,
        {
            "positive_only": bool(positive_only),
            "temporal_horizon_frames": int(horizon_frames),
            "temporal_gamma": float(gamma),
        },
    )
    return result, pd.DataFrame(track_rows), pd.DataFrame(decision_rows)
