#!/usr/bin/env python3
"""So sánh các chính sách gửi tin: chất lượng theo dõi đổi lấy băng thông.

Mọi chính sách chạy lại **cùng một sequence, cùng dữ liệu, cùng điều kiện kênh**,
chỉ khác ở quyết định gửi hay không. Nhờ vậy chênh lệch quan sát được là do
chính sách chứ không phải may rủi.

Mỗi chính sách được đo bằng 2 nhóm chỉ số:

* **chất lượng** -- MOTA, recall, MOTP (qua ``motmetrics``, chuẩn ngành);
* **chi phí** -- số tin đã gửi và tổng số bit truyền đi.

Ba cổng quyết định (bản thảo mục 5.6):

* **G1** -- gửi tất cả có tốt hơn không gửi gì không? Nếu không thì lỗi nằm ở
  dữ liệu/hiệu chỉnh, chưa phải lúc bàn tới chính sách thông minh.
* **G2** -- chính sách học được có tốn ít bit hơn gửi tất cả không?
* **G3** -- chính sách học được có giữ được chất lượng không (không tệ hơn
  mốc dưới quá 0,02)?

Một baseline đáng chú ý là ``innovation``: nó chỉ nhìn độ lệch giữa tin và dự
đoán. Nếu chính sách học được không vượt được nó thì việc đưa thêm niềm tin
của phía nhận vào chưa chứng minh được giá trị.

Ví dụ::

    python src/thangcode/scripts/compare_policies.py
    python src/thangcode/scripts/compare_policies.py --packet-loss 0.3 --delay-ms 300
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import motmetrics as mm
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thangcode.core import (  # noqa: E402
    PACKET_BITS,
    ChannelState,
    KalmanTracker,
    LearnedPolicy,
    Policy,
    SendContext,
    candidate_features,
    is_delivered,
    pose_to_pose,
    rule_based_policies,
    transform_points,
)
from thangcode.dataset import (  # noqa: E402
    OUTPUT_ROOT,
    FramePair,
    load_yaml,
    merge_ground_truth,
    object_centers,
    paired_frames,
    parse_objects,
    sequences,
)

OUT = OUTPUT_ROOT / "policy"

EGO_SIGMA_POS_M = 1.5
UAV_SIGMA_POS_M = 1.0
UAV_SIGMA_VEL_M = 0.8
MATCH_GATE_M = 5.0

# Ngưỡng của gate G3: chính sách học được không được kém mốc dưới quá mức này.
G3_TOLERANCE = 0.02


def frame_inputs(frame: FramePair) -> tuple[list[dict], list[dict], list[dict], float]:
    """Quan sát của xe, ứng viên UAV (đã transform), sự thật, khoảng cách 2 agent."""
    ego_content = load_yaml(frame.ego_yaml)
    uav_content = load_yaml(frame.uav_yaml)
    ego_objects = parse_objects(ego_content)
    uav_objects = parse_objects(uav_content)

    ego_observations = [
        {"x": obj.center[0], "y": obj.center[1], "sigma_pos": EGO_SIGMA_POS_M,
         "class_name": obj.class_name}
        for obj in ego_objects
    ]
    uav_candidates: list[dict] = []
    uav_centers = np.zeros((0, 3))
    agent_distance_m = 0.0
    if uav_objects:
        transform = pose_to_pose(uav_content["lidar_pose"], ego_content["lidar_pose"])
        agent_distance_m = float(np.linalg.norm(transform[:2, 3]))
        uav_centers = transform_points(object_centers(uav_objects), transform)
        for obj, center in zip(uav_objects, uav_centers):
            uav_candidates.append(
                {
                    "x": float(center[0]), "y": float(center[1]),
                    "sigma_pos": UAV_SIGMA_POS_M, "sigma_vel": UAV_SIGMA_VEL_M,
                    "confidence": 1.0, "class_name": obj.class_name,
                }
            )

    # Gộp theo hình học, KHÔNG theo object_id: ID không nhất quán giữa 2 agent
    # ở nhiều sequence (xem thangcode.dataset.groundtruth).
    truth_rows = [
        {"object_id": obj.truth_id, "x": obj.x, "y": obj.y}
        for obj in merge_ground_truth(ego_objects, uav_objects, uav_centers)
    ]
    return ego_observations, uav_candidates, truth_rows, agent_distance_m


def frame_distance_matrix(truth_rows: list[dict], snapshot: list[dict]) -> np.ndarray:
    """Ma trận khoảng cách sự-thật x track (m); ô quá xa đặt ``nan``."""
    truth_xy = np.array([[row["x"], row["y"]] for row in truth_rows])
    track_xy = np.array([[t["x"], t["y"]] for t in snapshot])
    distances = np.linalg.norm(truth_xy[:, None, :] - track_xy[None, :, :], axis=2)
    distances[distances > MATCH_GATE_M] = np.nan
    return distances


def replay(
    frames: list[FramePair], policy: Policy, channel: ChannelState, seed: int
) -> dict:
    """Chạy lại toàn bộ sequence với một chính sách, trả về chất lượng và chi phí."""
    tracker = KalmanTracker(dt=0.1)
    accumulator = mm.MOTAccumulator(auto_id=True)
    n_candidates = n_sent = n_delivered = 0

    for frame_index, frame in enumerate(frames):
        ego_observations, uav_candidates, truth_rows, agent_distance_m = frame_inputs(frame)
        frame_channel = ChannelState(
            snr_db=channel.snr_db, p_loss=channel.p_loss,
            delay_ms=channel.delay_ms, agent_distance_m=agent_distance_m,
        )

        tracker.predict()
        tracker.update(ego_observations, external=False)

        accepted: list[dict] = []
        for candidate_index, candidate in enumerate(uav_candidates):
            n_candidates += 1
            context = SendContext(frame.sequence, frame_index, candidate_index)
            track, _ = tracker.nearest_track(candidate)
            features = candidate_features(track, candidate, frame_channel, tracker)

            if not policy.should_send(features, context):
                continue
            n_sent += 1
            if is_delivered(context, frame_channel.p_loss, frame_channel.delay_ms, seed):
                n_delivered += 1
                accepted.append(candidate)

        if accepted:
            tracker.update(accepted, external=True)

        snapshot = tracker.belief_snapshot()
        accumulator.update(
            [row["object_id"] for row in truth_rows],
            [track["track_id"] for track in snapshot],
            frame_distance_matrix(truth_rows, snapshot)
            if truth_rows and snapshot
            else np.empty((len(truth_rows), len(snapshot))),
        )

    metrics = mm.metrics.create().compute(
        accumulator,
        metrics=["mota", "motp", "recall", "precision", "num_switches", "num_misses"],
        name="policy",
    ).iloc[0]

    duration_s = len(frames) * 0.1
    total_bits = n_sent * PACKET_BITS
    return {
        "policy": policy.name,
        "mota": float(metrics["mota"]),
        "motp_m": float(metrics["motp"]),
        "recall": float(metrics["recall"]),
        "precision": float(metrics["precision"]),
        "num_switches": int(metrics["num_switches"]),
        "num_misses": int(metrics["num_misses"]),
        "n_candidates": n_candidates,
        "n_sent": n_sent,
        "n_delivered": n_delivered,
        "send_rate": n_sent / n_candidates if n_candidates else 0.0,
        "total_bits": total_bits,
        "bitrate_bps": total_bits / duration_s if duration_s else 0.0,
    }


def evaluate_gates(results: dict[str, dict]) -> dict:
    """Chấm 3 cổng quyết định G1/G2/G3 trên MOTA và số bit."""
    no_coop, send_all = results["no_coop"], results["all"]
    learned = results.get("learned")

    gates = {
        "G1_cooperation_helps": bool(send_all["mota"] > no_coop["mota"]),
        "G1_detail": {
            "mota_no_coop": round(no_coop["mota"], 4),
            "mota_all": round(send_all["mota"], 4),
        },
    }
    if learned is None:
        gates["note"] = "Chưa có mô hình học được nên không chấm G2/G3."
        return gates

    gates.update(
        {
            "G2_learned_saves_bits": bool(learned["total_bits"] < send_all["total_bits"]),
            "G2_detail": {
                "bits_learned": learned["total_bits"],
                "bits_all": send_all["total_bits"],
                "bit_saving_ratio": round(
                    1 - learned["total_bits"] / send_all["total_bits"], 4
                ) if send_all["total_bits"] else None,
            },
            "G3_learned_keeps_quality": bool(
                learned["mota"] >= no_coop["mota"] - G3_TOLERANCE
            ),
            "G3_detail": {
                "mota_learned": round(learned["mota"], 4),
                "mota_no_coop": round(no_coop["mota"], 4),
                "tolerance": G3_TOLERANCE,
            },
        }
    )
    return gates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--belief-source", choices=("ego_uav", "ego_only"), default="ego_uav")
    parser.add_argument("--max-frames-per-sequence", type=int, default=300)
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--packet-loss", type=float, default=0.0)
    parser.add_argument("--delay-ms", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=20260728)
    args = parser.parse_args()

    channel = ChannelState(
        snr_db=args.snr_db, p_loss=args.packet_loss, delay_ms=args.delay_ms
    )

    policies: list[Policy] = rule_based_policies(seed=args.seed)
    model_path = OUT / f"utility_model_{args.belief_source}.joblib"
    if model_path.is_file():
        bundle = joblib.load(model_path)
        policies.append(
            LearnedPolicy(
                model=bundle["model"],
                threshold=bundle["threshold"],
                feature_columns=bundle["feature_columns"],
            )
        )
        print(f"Đã nạp mô hình học được (ngưỡng {bundle['threshold']:.4f} m)")
    else:
        print(f"Chưa có {model_path} -- chỉ so sánh các baseline luật.")

    # Chỉ đánh giá trên sequence validation, để không chấm điểm trên chính dữ
    # liệu đã dùng để huấn luyện và chọn ngưỡng.
    candidates_path = OUTPUT_ROOT / "utility" / f"candidates_{args.split}_{args.belief_source}.csv"
    if candidates_path.is_file():
        roles = pd.read_csv(candidates_path)[["sequence_id", "role"]].drop_duplicates()
        eval_sequences = sorted(roles.loc[roles.role == "val", "sequence_id"])
    else:
        eval_sequences = sequences(args.split)
    print(f"Đánh giá trên {len(eval_sequences)} sequence: {eval_sequences}\n")

    rows = []
    for policy in policies:
        per_sequence = []
        for sequence in eval_sequences:
            frames = paired_frames(args.split, sequence, limit=args.max_frames_per_sequence)
            if frames:
                per_sequence.append(replay(frames, policy, channel, args.seed))
        if not per_sequence:
            continue
        table = pd.DataFrame(per_sequence)
        rows.append(
            {
                "policy": policy.name,
                **{
                    key: float(table[key].mean())
                    for key in ("mota", "motp_m", "recall", "precision", "send_rate")
                },
                **{
                    key: int(table[key].sum())
                    for key in ("num_switches", "num_misses", "n_candidates",
                                "n_sent", "n_delivered", "total_bits")
                },
                "bitrate_bps": float(table["bitrate_bps"].mean()),
            }
        )

    summary = pd.DataFrame(rows).set_index("policy")
    print("=== Chất lượng đổi lấy băng thông ===")
    display = summary[["mota", "recall", "motp_m", "send_rate", "total_bits", "bitrate_bps"]]
    print(display.to_string(float_format=lambda v: f"{v:.4f}"))

    gates = evaluate_gates(summary.to_dict("index"))
    print("\n=== Cổng quyết định ===")
    for key, value in gates.items():
        if not key.endswith("_detail"):
            print(f"{key}: {value}")
    for key, value in gates.items():
        if key.endswith("_detail"):
            print(f"  {key}: {value}")

    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / f"policy_comparison_{args.belief_source}.csv")
    (OUT / f"gates_{args.belief_source}.json").write_text(
        json.dumps(
            {
                "split": args.split,
                "belief_source": args.belief_source,
                "channel": {
                    "snr_db": args.snr_db, "p_loss": args.packet_loss,
                    "delay_ms": args.delay_ms,
                },
                "eval_sequences": eval_sequences,
                "gates": gates,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nĐã lưu: {OUT}")


if __name__ == "__main__":
    main()
