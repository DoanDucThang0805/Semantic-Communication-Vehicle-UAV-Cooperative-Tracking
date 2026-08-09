#!/usr/bin/env python3
"""Sinh bảng dữ liệu huấn luyện cho mô hình quyết định gửi tin.

Với mỗi tin mà UAV **có thể** gửi, script ghi lại 2 nhóm thông tin:

* **đặc trưng** -- những gì xe biết tại thời điểm đó (độ bất định của track,
  độ lệch so với dự đoán, độ tin cậy phía gửi, điều kiện kênh);
* **utility** -- giá trị thật của tin đó, tính bằng cách nhân bản track, áp
  thử cập nhật rồi đo sai số giảm được bao nhiêu mét.

Đây là dữ liệu để bước sau học ánh xạ *đặc trưng -> utility*, nhờ đó lúc chạy
thật xe dự đoán được giá trị của tin mà không cần biết đáp án.

Trình tự mỗi frame, theo đúng thứ tự của bản thảo:

1. ``predict`` -- đẩy mọi track tiến một bước;
2. cập nhật bằng quan sát của **xe** (thứ xe luôn có sẵn, không tốn băng thông);
3. với mỗi ứng viên từ **UAV**: ghi đặc trưng + utility, rồi mới nhận tin.

Thứ tự này quan trọng: đặc trưng phải phản ánh niềm tin của xe **trước khi**
nhận tin, đúng như lúc chạy thật phải quyết định trước rồi mới biết kết quả.

Một lựa chọn thiết kế quan trọng (cờ ``--belief-source``): sau khi đã ghi nhãn
cho một frame, xe có thực sự **nhận** tin UAV hay không?

* ``ego_uav`` (mặc định) -- có nhận. Niềm tin của xe giống lúc triển khai thật
  với chính sách "gửi tất cả", nhưng vì thế xe hầu như luôn đã có sẵn track,
  làm utility trung bình nhỏ đi.
* ``ego_only`` -- không nhận, xe chỉ dựa vào cảm biến của mình (cách
  ``rba_v2u`` sinh nhãn). Nhiều vật thể sẽ chưa có track, nên utility lớn hơn
  hẳn, nhưng niềm tin đó lệch so với hệ thống đã triển khai.

Cả hai đều có độ lệch phân phối riêng; bản thảo cũng thừa nhận điều này ở phần
Limitations. Chạy cả hai rồi so sánh sẽ thấy rõ ảnh hưởng.

Chia tập theo **sequence**, không theo frame: các frame liền kề chia sẻ vật
thể và trạng thái tracker, trộn lẫn sẽ khiến mô hình học lỏm.

Ví dụ::

    python src/thangcode/scripts/build_utility_dataset.py
    python src/thangcode/scripts/build_utility_dataset.py --split val --max-frames-per-sequence 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thangcode.core import (  # noqa: E402
    FEATURE_COLUMNS,
    ChannelState,
    KalmanTracker,
    candidate_features,
    counterfactual_utility,
    is_beneficial,
    pose_to_pose,
    transform_points,
)
from thangcode.dataset import (  # noqa: E402
    OUTPUT_ROOT,
    FramePair,
    load_yaml,
    merge_ground_truth,
    nearest_truth,
    object_centers,
    paired_frames,
    parse_objects,
    sequences,
)

OUT = OUTPUT_ROOT / "utility"

# Độ bất định giả định của phép đo, thống nhất với run_tracking.py.
EGO_SIGMA_POS_M = 1.5
UAV_SIGMA_POS_M = 1.0
UAV_SIGMA_VEL_M = 0.8

# Tỷ lệ sequence dùng để huấn luyện; phần còn lại để kiểm định.
TRAIN_FRACTION = 0.7


def frame_inputs(frame: FramePair) -> tuple[list[dict], list[dict], dict]:
    """Chuẩn bị quan sát của xe, ứng viên từ UAV, và bảng tra vị trí thật.

    Ứng viên UAV được transform sẵn về hệ tọa độ xe. Bảng vị trí thật chỉ dùng
    cho việc tính utility ngoại tuyến, không đi vào đặc trưng.
    """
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
                    "x": float(center[0]),
                    "y": float(center[1]),
                    "sigma_pos": UAV_SIGMA_POS_M,
                    "sigma_vel": UAV_SIGMA_VEL_M,
                    "confidence": 1.0,
                    "class_name": obj.class_name,
                }
            )

    # Sự thật gộp theo hình học, KHÔNG theo object_id: ID không nhất quán giữa
    # 2 agent ở nhiều sequence (xem thangcode.dataset.groundtruth).
    truth = merge_ground_truth(ego_objects, uav_objects, uav_centers)
    return ego_observations, uav_candidates, {
        "truth": truth,
        "agent_distance_m": agent_distance_m,
    }


def build_sequence_rows(
    split: str,
    sequence: str,
    max_frames: int | None,
    channel: ChannelState,
    accept_uav: bool,
) -> list[dict]:
    """Chạy hết một sequence, trả về một dòng cho mỗi tin ứng viên.

    Args:
        accept_uav: Xe có thực sự nhận tin UAV sau khi đã ghi nhãn hay không.
            Đây là lựa chọn ảnh hưởng mạnh tới nhãn, xem giải thích ở
            ``--belief-source`` trong phần mô tả script.
    """
    frames = paired_frames(split, sequence, limit=max_frames)
    if not frames:
        return []

    tracker = KalmanTracker(dt=0.1)
    rows: list[dict] = []

    for frame_index, frame in enumerate(frames):
        ego_observations, uav_candidates, context = frame_inputs(frame)
        truth = context["truth"]
        frame_channel = ChannelState(
            snr_db=channel.snr_db,
            p_loss=channel.p_loss,
            delay_ms=channel.delay_ms,
            agent_distance_m=context["agent_distance_m"],
        )

        tracker.predict()
        tracker.update(ego_observations, external=False)

        for candidate in uav_candidates:
            # Xem trước tin sẽ khớp vào track nào -- chưa thay đổi tracker.
            track, _ = tracker.nearest_track(candidate)
            features = candidate_features(track, candidate, frame_channel, tracker)

            # Tra vật thể thật gần nhất theo hình học thay vì theo ID.
            truth_object = nearest_truth(
                truth, np.array([candidate["x"], candidate["y"]])
            )
            if truth_object is None:
                # Không tra được vị trí thật thì không tạo được nhãn đáng tin.
                continue
            utility = counterfactual_utility(
                track, candidate, truth_object.position, tracker
            )

            rows.append(
                {
                    "split": split,
                    "sequence_id": sequence,
                    "frame_index": frame_index,
                    "timestamp": frame.timestamp,
                    **features,
                    "utility": utility,
                    "beneficial": int(is_beneficial(utility)),
                    "has_track": int(track is not None),
                    "truth_source": truth_object.source,
                }
            )

        # Chỉ nhận tin SAU khi đã ghi nhãn, để đặc trưng luôn phản ánh niềm tin
        # của xe *trước* khi biết nội dung tin -- đúng như lúc chạy thật.
        if accept_uav:
            tracker.update(uav_candidates, external=True)

    return rows


def assign_roles(sequence_names: list[str]) -> dict[str, str]:
    """Chia sequence thành train/val theo thứ tự tên, không trộn frame.

    Chia theo tên đã sắp xếp (không ngẫu nhiên) để kết quả tái lập được mà
    không cần lưu seed.
    """
    if len(sequence_names) < 2:
        return {name: "train" for name in sequence_names}
    n_train = max(1, round(len(sequence_names) * TRAIN_FRACTION))
    return {
        name: ("train" if index < n_train else "val")
        for index, name in enumerate(sorted(sequence_names))
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--max-frames-per-sequence", type=int, default=300)
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--packet-loss", type=float, default=0.0)
    parser.add_argument("--delay-ms", type=float, default=20.0)
    parser.add_argument(
        "--belief-source",
        choices=("ego_uav", "ego_only"),
        default="ego_uav",
        help=(
            "Niềm tin của xe được xây từ nguồn nào. 'ego_uav' (mặc định): xe "
            "nhận mọi tin UAV, giống lúc triển khai thật. 'ego_only': xe chỉ "
            "dùng cảm biến của mình, giống cách rba_v2u sinh nhãn."
        ),
    )
    args = parser.parse_args()

    channel = ChannelState(
        snr_db=args.snr_db, p_loss=args.packet_loss, delay_ms=args.delay_ms
    )
    sequence_names = sequences(args.split)
    if not sequence_names:
        raise SystemExit(f"Split {args.split} không có sequence nào.")
    roles = assign_roles(sequence_names)

    all_rows: list[dict] = []
    for sequence in sequence_names:
        rows = build_sequence_rows(
            args.split, sequence, args.max_frames_per_sequence, channel,
            accept_uav=args.belief_source == "ego_uav",
        )
        for row in rows:
            row["role"] = roles[sequence]
        all_rows.extend(rows)
        print(f"  {sequence:<24} role={roles[sequence]:<6} candidates={len(rows)}")

    if not all_rows:
        raise SystemExit("Không sinh được ứng viên nào.")

    table = pd.DataFrame(all_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    output_path = OUT / f"candidates_{args.split}_{args.belief_source}.csv"
    table.to_csv(output_path, index=False)

    beneficial_ratio = float(table.beneficial.mean())
    summary = {
        "split": args.split,
        "belief_source": args.belief_source,
        "n_candidates": int(len(table)),
        "n_sequences": int(table.sequence_id.nunique()),
        "sequences_train": sorted({k for k, v in roles.items() if v == "train"}),
        "sequences_val": sorted({k for k, v in roles.items() if v == "val"}),
        "n_train_candidates": int((table.role == "train").sum()),
        "n_val_candidates": int((table.role == "val").sum()),
        "beneficial_ratio": round(beneficial_ratio, 4),
        "utility_mean_m": round(float(table.utility.mean()), 4),
        "utility_median_m": round(float(table.utility.median()), 4),
        "utility_p90_m": round(float(table.utility.quantile(0.9)), 4),
        "share_without_existing_track": round(float(1 - table.has_track.mean()), 4),
        "feature_columns": FEATURE_COLUMNS,
    }
    (OUT / f"summary_{args.split}_{args.belief_source}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== Tóm tắt ===")
    for key, value in summary.items():
        if key != "feature_columns":
            print(f"{key}: {value}")
    print(
        f"\nĐã lưu {len(table):,} ứng viên vào {output_path}"
        "\n\nDiễn giải: beneficial_ratio là tỷ lệ tin thực sự có ích. Nếu tỷ lệ này"
        "\nthấp hơn nhiều so với 1 thì việc gửi tất cả là lãng phí -- đúng tiền đề"
        "\ncủa đề tài, và là dư địa để chính sách học được tiết kiệm băng thông."
    )


if __name__ == "__main__":
    main()
