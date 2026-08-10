#!/usr/bin/env python3
"""Chạy PointPillar một lần cho mọi frame và lưu kết quả phát hiện ra đĩa.

Vì sao phải cache (bản thảo mục 5.2): chạy detector là phần tốn tài nguyên
nhất của cả pipeline. Các bước sau -- ghép cặp, tracking, thử nhiều ngưỡng
chính sách, nhiều kịch bản kênh -- đều dùng lại **cùng một** tập phát hiện.
Không cache thì mỗi thí nghiệm lại tốn hàng chục phút, và tệ hơn là các thí
nghiệm sẽ không so sánh được với nhau.

Luồng xử lý mỗi frame (đúng mục 3.1, xem docs/01_chuyen_he_toa_do.md)::

    point cloud xe   ─────────────────────────→ PointPillar ─→ hộp xe
    point cloud UAV  ─→ chuyển về hệ xe ──────→ PointPillar ─→ hộp UAV

Bước chuyển hệ **bắt buộc làm trước** khi vào detector: UAV bay cao nên trong
hệ toạ độ riêng của nó, gần như không điểm nào lọt vào miền detector chấp nhận.
Bỏ quên thì nhánh UAV trả rỗng mà không báo lỗi.

Detector dùng thẳng checkpoint đã tải sẵn, **không huấn luyện lại**. Trọng số
nạp với ``strict=True`` nên lệch một tham số là báo lỗi ngay.

Cấu trúc cache::

    data_exploration/detections/<split>/<sequence>/<timestamp>.npz
    data_exploration/detections/index_<split>.csv
    data_exploration/detections/report_<split>.json

Mỗi ``.npz`` chứa 4 mảng: ``ego_corners``, ``ego_scores``, ``uav_corners``,
``uav_scores``. Mảng **rỗng** nghĩa là "đã chạy, không phát hiện được gì" --
khác hẳn với **thiếu file**, nghĩa là "chưa chạy hoặc bị ngắt giữa chừng".
Phân biệt này là thứ giúp chạy tiếp được sau khi ngắt.

Ví dụ::

    python src/thangcode/scripts/build_detection_cache.py --split val
    python src/thangcode/scripts/build_detection_cache.py --split val --limit 50
    python src/thangcode/scripts/build_detection_cache.py --split val --overwrite
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thangcode.dataset import OUTPUT_ROOT, PROJECT_ROOT, FramePair, paired_frames, sequences  # noqa: E402
from thangcode.detector import PointPillarDetector, detect_frame  # noqa: E402

OUT = OUTPUT_ROOT / "detections"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "pointpillar/late_fusion-20260806T075520Z-1-001/late_fusion"

# Ghi chỉ mục sau mỗi bấy nhiêu frame, để mất điện chỉ mất phần dở dang.
CHECKPOINT_EVERY = 100


def cache_path(split: str, frame: FramePair) -> Path:
    """Đường dẫn file cache của một frame."""
    return OUT / split / frame.sequence / f"{frame.timestamp}.npz"


def save_frame(path: Path, result) -> None:
    """Ghi kết quả một frame, ghi nguyên tử để không tạo file hỏng.

    Ghi ra file tạm rồi đổi tên: nếu bị ngắt giữa chừng thì chỉ còn file ``.tmp``
    rác, còn file chính hoặc chưa tồn tại hoặc đã hoàn chỉnh -- không bao giờ
    có file nửa vời làm hỏng lần chạy sau.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    # Truyền file handle chứ không truyền đường dẫn: np.savez tự nối thêm đuôi
    # ".npz" vào tên nào chưa có, làm file tạm bị đặt sai tên.
    with temporary.open("wb") as stream:
        np.savez(
            stream,
            ego_corners=result.ego.corners,
            ego_scores=result.ego.scores,
            uav_corners=result.uav.corners,
            uav_scores=result.uav.scores,
        )
    temporary.replace(path)


def load_index(path: Path) -> dict[tuple[str, str], dict]:
    """Đọc chỉ mục đã có, khoá theo ``(sequence, timestamp)``."""
    if not path.is_file():
        return {}
    table = pd.read_csv(path, dtype={"sequence": str, "timestamp": str})
    return {
        (row["sequence"], row["timestamp"]): row.to_dict()
        for _, row in table.iterrows()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--limit", type=int, help="Số frame tối đa (để chạy thử).")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Chạy lại từ đầu thay vì tiếp tục phần còn dở.",
    )
    args = parser.parse_args()

    if not args.model_dir.is_dir():
        raise SystemExit(f"Không thấy thư mục checkpoint: {args.model_dir}")

    frames: list[FramePair] = []
    for sequence in sequences(args.split):
        frames.extend(paired_frames(args.split, sequence))
        if args.limit and len(frames) >= args.limit:
            frames = frames[: args.limit]
            break
    if not frames:
        raise SystemExit(f"Split {args.split} không có frame ghép cặp nào.")

    OUT.mkdir(parents=True, exist_ok=True)
    index_path = OUT / f"index_{args.split}.csv"
    index = {} if args.overwrite else load_index(index_path)

    # Chỉ coi là xong khi CÓ CẢ dòng chỉ mục lẫn file trên đĩa. Thiếu một trong
    # hai nghĩa là lần trước bị ngắt giữa chừng -> làm lại frame đó.
    todo = [
        frame
        for frame in frames
        if args.overwrite
        or (frame.sequence, frame.timestamp) not in index
        or not cache_path(args.split, frame).is_file()
    ]
    done_already = len(frames) - len(todo)

    print(f"Split {args.split}: {len(frames):,} frame ghép cặp")
    if done_already:
        print(f"Đã có sẵn: {done_already:,} frame -> chỉ chạy {len(todo):,} frame còn lại")
    if not todo:
        print("Không còn gì để chạy.")
        return

    print(f"Checkpoint: {args.model_dir}")
    # Phải truyền mode theo split. Bỏ trống thì mặc định "test" -> dải hẹp
    # [-15, 100] theo trục x, cắt mất phần phía sau xe. Với val/train, quy ước
    # chính thức là dải đầy đủ [-100.8, 100.8].
    #
    # Với một CACHE thì càng phải cẩn thận: dải rộng luôn lọc hẹp lại được sau,
    # nhưng đã cắt rồi thì muốn lấy lại phải chạy detector 23 phút lần nữa.
    detector = PointPillarDetector(
        model_dir=args.model_dir, device=args.device, mode=args.split
    )
    print(f"Thiết bị: {detector.device} | GT_RANGE ({args.split}): {detector.gt_range}")
    print(f"Trọng số: {detector.checkpoint_path.name} (nạp strict=True, không train lại)\n")

    started = time.perf_counter()
    n_empty_uav = 0
    for position, frame in enumerate(todo, start=1):
        result = detect_frame(detector, frame)
        save_frame(cache_path(args.split, frame), result)

        index[(frame.sequence, frame.timestamp)] = {
            "sequence": frame.sequence,
            "timestamp": frame.timestamp,
            "n_ego": len(result.ego),
            "n_uav": len(result.uav),
            # Đặc trưng kênh cho bước chính sách; tính từ ma trận transform nên
            # cache lại để sau này không phải mở YAML nữa.
            "agent_distance_m": round(result.agent_distance_m, 4),
            # Bằng 0 là dấu hiệu transform/pose có vấn đề (xem đầu việc 1).
            "n_uav_points_used": result.n_uav_points_used,
        }
        if result.n_uav_points_used == 0:
            n_empty_uav += 1

        if position % CHECKPOINT_EVERY == 0 or position == len(todo):
            pd.DataFrame(list(index.values())).sort_values(
                ["sequence", "timestamp"]
            ).to_csv(index_path, index=False)
            elapsed = time.perf_counter() - started
            rate = position / elapsed
            remaining = (len(todo) - position) / rate if rate else 0
            print(
                f"  {position:>6,}/{len(todo):,}  "
                f"({position / len(todo) * 100:5.1f}%)  "
                f"{rate:.2f} frame/s  còn ~{remaining / 60:.0f} phút"
            )

    table = pd.DataFrame(list(index.values()))
    elapsed = time.perf_counter() - started
    report = {
        "split": args.split,
        "model_dir": str(args.model_dir),
        "checkpoint": detector.checkpoint_path.name,
        "device": str(detector.device),
        "gt_range": detector.gt_range,
        "n_frames_cached": int(len(table)),
        "n_frames_run_now": len(todo),
        "elapsed_seconds": round(elapsed, 1),
        "total_ego_detections": int(table.n_ego.sum()),
        "total_uav_detections": int(table.n_uav.sum()),
        "mean_ego_per_frame": round(float(table.n_ego.mean()), 2),
        "mean_uav_per_frame": round(float(table.n_uav.mean()), 2),
        "frames_with_zero_uav_points": int((table.n_uav_points_used == 0).sum()),
        "coordinate_frame": "agent-1 (xe); point cloud UAV đã transform TRƯỚC khi vào detector",
        "detector_scope": "per_agent_shared_weights_pre_fusion",
    }
    (OUT / f"report_{args.split}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n=== Xong sau {elapsed / 60:.1f} phút ===")
    for key, value in report.items():
        print(f"{key}: {value}")
    if report["frames_with_zero_uav_points"]:
        print(
            f"\nCẢNH BÁO: {report['frames_with_zero_uav_points']} frame có 0 điểm UAV"
            "\nlọt vào miền detector -> kiểm tra lại pose của các frame đó."
        )
    print(f"\nCache: {OUT / args.split}\nChỉ mục: {index_path}")


if __name__ == "__main__":
    main()
